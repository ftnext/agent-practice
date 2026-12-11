from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import DuoConfig
from .errors import DuoError, PipelineCancelled, StartupError
from .prompts import implement_prompt, plan_prompt, review_json_retry_prompt, review_prompt, revise_prompt
from .recorder import RunRecorder
from .verdict import ReviewVerdict, invalid_json_verdict, parse_review_verdict
from .worker import PromptResult, WorkerHandle

ProgressCallback = Callable[[str], Awaitable[None]]

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


@dataclass(slots=True)
class PipelineResult:
    status: str
    exit_code: int
    rounds: int
    verdict: ReviewVerdict | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    summary_path: str | None = None
    error: str | None = None


async def _git(cwd: Path, *args: str) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        "git",
        "-C",
        str(cwd),
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    return (
        process.returncode or 0,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


async def _git_show_prefix(cwd: Path) -> str:
    code, out, _err = await _git(cwd, "rev-parse", "--show-prefix")
    return out.strip() if code == 0 else ""


def _status_path(line: str) -> str:
    path = line[3:] if len(line) > 3 else ""
    if " -> " in path:
        path = path.split(" -> ", 1)[1]
    return path.strip().strip('"')


def _is_duo_internal_path(path: str) -> bool:
    return path == ".duo" or path.startswith(".duo/")


def _strip_git_prefix(path: str, prefix: str) -> str:
    if prefix and path.startswith(prefix):
        return path[len(prefix) :]
    return path


def _filter_status(text: str, prefix: str = "") -> list[str]:
    return [
        line
        for line in text.splitlines()
        if line and not _is_duo_internal_path(_strip_git_prefix(_status_path(line), prefix))
    ]


async def preflight_git(cwd: Path, *, allow_dirty: bool) -> str:
    code, out, err = await _git(cwd, "rev-parse", "--is-inside-work-tree")
    if code != 0 or out.strip() != "true":
        raise StartupError(f"working directory is not inside a git work tree: {err.strip() or out.strip()}")
    prefix = await _git_show_prefix(cwd)
    code, status, err = await _git(cwd, "status", "--porcelain", "-uall", "--", ".")
    if code != 0:
        raise StartupError(f"git status failed: {err.strip()}")
    dirty = _filter_status(status, prefix)
    if dirty and not allow_dirty:
        preview = "\n".join(dirty[:20])
        raise StartupError("working tree has uncommitted changes; commit/stash them or pass --allow-dirty.\n" + preview)
    code, head, _err = await _git(cwd, "rev-parse", "HEAD")
    if code == 0 and head.strip():
        return head.strip()
    return EMPTY_TREE


async def collect_diff(cwd: Path, base_head: str) -> tuple[str, str]:
    code, diff, err = await _git(cwd, "diff", "--binary", base_head, "--", ".")
    if code != 0:
        raise StartupError(f"git diff failed: {err.strip()}")
    _code, stat, _stat_err = await _git(cwd, "diff", "--stat", base_head, "--", ".")
    prefix = await _git_show_prefix(cwd)
    _code, status, _status_err = await _git(cwd, "status", "--porcelain", "-uall", "--", ".")
    untracked = [line for line in _filter_status(status, prefix) if line.startswith("??")]
    untracked_parts: list[str] = []
    for line in untracked:
        rel = _strip_git_prefix(_status_path(line), prefix)
        path = cwd / rel
        if not path.is_file() or _is_duo_internal_path(rel):
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if len(data) > 100_000:
            data = data[:100_000] + b"\n[untracked file content truncated]\n"
        text = data.decode("utf-8", errors="replace")
        plus_lines = "\n".join("+" + line for line in text.splitlines())
        untracked_parts.append(
            f"diff --git a/{rel} b/{rel}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel}\n@@\n{plus_lines}\n"
        )
    if untracked_parts:
        diff = diff + "\n" + "\n".join(untracked_parts)
        stat = (
            stat + "\n" + "\n".join(f"untracked: {_strip_git_prefix(_status_path(line), prefix)}" for line in untracked)
        )
    return diff, stat.strip()


def truncate_diff(diff: str, max_bytes: int) -> tuple[str, bool]:
    data = diff.encode("utf-8", errors="replace")
    if len(data) <= max_bytes:
        return diff, False
    truncated = data[:max_bytes].decode("utf-8", errors="replace")
    return truncated + f"\n\n[diff truncated: original size was {len(data)} bytes]\n", True


class Pipeline:
    def __init__(
        self,
        *,
        config: DuoConfig,
        lead: WorkerHandle,
        sidekick: WorkerHandle,
        recorder: RunRecorder,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.config = config
        self.lead = lead
        self.sidekick = sidekick
        self.recorder = recorder
        self.progress = progress
        self._cancel_requested = False
        self._current_worker: WorkerHandle | None = None
        self._current_stage_task: asyncio.Task[PromptResult] | None = None

    async def _emit(self, message: str) -> None:
        if self.progress is not None:
            await self.progress(message)

    async def cancel(self) -> None:
        self._cancel_requested = True
        if self._current_worker is not None:
            await self._current_worker.cancel()
        if self._current_stage_task is not None and not self._current_stage_task.done():
            self._current_stage_task.cancel()

    async def _stage(self, worker: WorkerHandle, stage: str, prompt: str, round_number: int) -> PromptResult:
        if self._cancel_requested:
            raise PipelineCancelled("pipeline cancelled")
        await self._emit(f"[pipeline] {stage} round {round_number} via {worker.role}")
        self._current_worker = worker
        task = asyncio.create_task(
            worker.prompt(
                prompt,
                stage_timeout_sec=self.config.stage_timeout_sec,
                inactivity_timeout_sec=self.config.inactivity_timeout_sec,
            ),
            name=f"{worker.role}-{stage}-{round_number}",
        )
        self._current_stage_task = task
        try:
            result = await task
        except asyncio.CancelledError:
            if self._cancel_requested:
                raise PipelineCancelled("pipeline cancelled") from None
            raise
        finally:
            self._current_worker = None
            self._current_stage_task = None
        self.recorder.stage_output(stage, round_number, result.text, result.stop_reason)
        await self._emit(f"[pipeline] {stage} round {round_number} finished ({result.stop_reason})")
        return result

    async def run(self, task: str, cwd: str | Path) -> PipelineResult:
        cwd_path = Path(cwd).resolve()
        started = time.monotonic()
        rounds = 0
        verdict: ReviewVerdict | None = None
        status = "failed"
        exit_code = 2
        error: str | None = None
        diff_stat = ""
        try:
            base_head = await preflight_git(cwd_path, allow_dirty=self.config.allow_dirty)
            await self._emit(f"[pipeline] starting run {self.recorder.run_id}")
            start_tasks = [
                asyncio.create_task(self.lead.start(cwd_path), name="lead-start"),
                asyncio.create_task(self.sidekick.start(cwd_path), name="sidekick-start"),
            ]
            try:
                await asyncio.gather(*start_tasks)
            except BaseException:
                for start_task in start_tasks:
                    start_task.cancel()
                await asyncio.gather(*start_tasks, return_exceptions=True)
                raise

            plan = await self._stage(self.lead, "plan", plan_prompt(task), 0)
            final_verdict: ReviewVerdict | None = None
            revision_feedback: ReviewVerdict | None = None
            for round_number in range(1, self.config.max_rounds + 1):
                rounds = round_number
                if revision_feedback is None:
                    prompt = implement_prompt(task, plan.text, round_number)
                else:
                    prompt = revise_prompt(task, plan.text, revision_feedback, round_number)
                implementation = await self._stage(self.sidekick, "implement", prompt, round_number)

                diff, diff_stat = await collect_diff(cwd_path, base_head)
                self.recorder.write_text(f"round-{round_number}-diff.patch", diff)
                self.recorder.write_diff(diff)
                review_diff, truncated = truncate_diff(diff, self.config.diff_max_bytes)
                review = await self._stage(
                    self.lead,
                    "review",
                    review_prompt(task, plan.text, review_diff, truncated, diff_stat, implementation.text),
                    round_number,
                )
                verdict = parse_review_verdict(review.text)
                if verdict.parse_error:
                    await self._emit("[pipeline] review JSON parse failed; requesting one JSON-only retry")
                    retry = await self._stage(self.lead, "review-json-retry", review_json_retry_prompt(), round_number)
                    retried = parse_review_verdict(retry.text)
                    if retried.parse_error:
                        verdict = invalid_json_verdict(
                            "reviewer output was not valid JSON after one retry; treating as revise"
                        )
                    else:
                        verdict = retried

                if verdict.approved:
                    status = "approved"
                    exit_code = 0
                    final_verdict = verdict
                    break
                if round_number >= self.config.max_rounds:
                    status = "max_rounds"
                    exit_code = 1
                    final_verdict = verdict
                    break
                revision_feedback = verdict

            if final_verdict is not None:
                verdict = final_verdict
        except PipelineCancelled as exc:
            status = "cancelled"
            exit_code = 130
            error = str(exc)
        except asyncio.CancelledError:
            status = "cancelled"
            exit_code = 130
            error = "pipeline task cancelled"
        except DuoError as exc:
            status = "auth_failed" if exc.exit_code == 3 else "failed"
            exit_code = exc.exit_code
            error = str(exc)
        except BaseException as exc:
            status = "failed"
            exit_code = 2
            error = f"{type(exc).__name__}: {exc}"
        finally:
            await asyncio.gather(self.lead.close(), self.sidekick.close(), return_exceptions=True)

        elapsed = time.monotonic() - started
        summary = {
            "run_id": self.recorder.run_id,
            "task": task,
            "status": status,
            "exit_code": exit_code,
            "rounds": rounds,
            "elapsed_sec": round(elapsed, 3),
            "error": error,
            "verdict": verdict.raw if verdict and verdict.raw else (verdict.verdict if verdict else None),
            "issues": [{"file": issue.file, "detail": issue.detail} for issue in verdict.issues] if verdict else [],
            "diff_stat": diff_stat,
        }
        summary_path = self.recorder.write_summary(summary)
        await self._emit(f"[pipeline] run finished: {status} (exit {exit_code}); summary: {summary_path}")
        return PipelineResult(
            status=status,
            exit_code=exit_code,
            rounds=rounds,
            verdict=verdict,
            summary=summary,
            summary_path=str(summary_path),
            error=error,
        )
