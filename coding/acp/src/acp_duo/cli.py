from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from acp.exceptions import RequestError

from .agent import serve_agent
from .config import DuoConfig, apply_overrides, load_config
from .errors import AuthRequiredError, ConfigError, DuoError, StartupError
from .models import describe_model_options
from .permissions import PermissionPolicy
from .pipeline import Pipeline
from .recorder import RunRecorder, list_runs
from .worker import WorkerHandle


def _print_err(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _load(args: argparse.Namespace, cwd: str | None = None) -> DuoConfig:
    return load_config(getattr(args, "config", None), cwd=cwd)


async def run_headless(args: argparse.Namespace) -> int:
    cwd = Path(args.cwd).resolve()
    cfg = apply_overrides(
        _load(args, cwd=str(cwd)),
        max_rounds=args.max_rounds,
        lead_model=args.lead_model,
        sidekick_model=args.sidekick_model,
        permission=args.permission,
        stage_timeout=args.timeout_stage,
        allow_dirty=args.allow_dirty,
    )
    runs_root = Path(cfg.runs_dir)
    if not runs_root.is_absolute():
        runs_root = cwd / runs_root
    recorder = RunRecorder(runs_root)

    async def progress(message: str) -> None:
        _print_err(message)

    policy = PermissionPolicy(cfg.permission)  # type: ignore[arg-type]
    lead = WorkerHandle(
        "lead",
        cfg.lead,
        recorder=recorder,
        permission_policy=policy,
        permission_timeout_sec=cfg.permission_timeout_sec,
    )
    sidekick = WorkerHandle(
        "sidekick",
        cfg.sidekick,
        recorder=recorder,
        permission_policy=policy,
        permission_timeout_sec=cfg.permission_timeout_sec,
    )
    pipeline = Pipeline(config=cfg, lead=lead, sidekick=sidekick, recorder=recorder, progress=progress)
    result = await pipeline.run(args.task, cwd)
    if args.json:
        print(json.dumps(result.summary, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"status: {result.status}")
        print(f"rounds: {result.rounds}")
        print(f"summary: {result.summary_path}")
        if result.error:
            print(f"error: {result.error}")
        if result.verdict and result.verdict.issues:
            print("issues:")
            for issue in result.verdict.issues:
                print(f"- {issue.file + ': ' if issue.file else ''}{issue.detail}")
    return result.exit_code


def _command_status(command: list[str]) -> tuple[bool, str]:
    executable = command[0]
    if os.path.isabs(executable) or os.sep in executable:
        path = Path(executable)
        return path.exists(), str(path)
    resolved = shutil.which(executable)
    return resolved is not None, resolved or executable


async def _doctor_worker(role: str, worker_cfg: Any, cwd: Path) -> dict[str, Any]:
    exists, resolved = _command_status(worker_cfg.command)
    report: dict[str, Any] = {
        "role": role,
        "command": worker_cfg.command,
        "executable": resolved,
        "executable_found": exists,
        "ok": False,
        "auth_methods": [],
        "model_options": [],
        "error": None,
    }
    if not exists:
        report["error"] = "executable not found on PATH (use an absolute path if launching from a desktop app)"
        return report
    worker = WorkerHandle(role, worker_cfg)
    try:
        started = await worker.start(cwd, apply_model=False)
        report["ok"] = True
        report["agent_info"] = (
            started.initialize.agent_info.model_dump(mode="json", by_alias=True)
            if started.initialize.agent_info
            else None
        )
        report["auth_methods"] = [
            method.model_dump(mode="json", by_alias=True) for method in started.initialize.auth_methods or []
        ]
        report["model_options"] = [
            {
                "config_id": item.config_id,
                "name": item.name,
                "current_value": item.current_value,
                "values": item.values,
            }
            for item in describe_model_options(started.session)
        ]
        report["requested_model"] = worker_cfg.model
        report["auth_statuses"] = worker.client.auth_statuses
        report["requested_model_available"] = (
            any(
                worker_cfg.model in item.values or worker_cfg.model == item.current_value
                for item in describe_model_options(started.session)
            )
            if worker_cfg.model
            else None
        )
        if worker_cfg.model and report["requested_model_available"] is False:
            report["ok"] = False
            report["error"] = f"requested model {worker_cfg.model!r} is not exposed by this agent"
    except AuthRequiredError as exc:
        report["error"] = str(exc)
        report["auth_required"] = True
    except RequestError as exc:
        report["error"] = f"ACP error {exc.code}: {exc}"
        if exc.code == -32000:
            report["auth_required"] = True
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        await worker.close()
    return report


async def doctor(args: argparse.Namespace) -> int:
    cwd = Path(args.cwd).resolve()
    cfg = _load(args, cwd=str(cwd))
    reports = await asyncio.gather(
        _doctor_worker("lead", cfg.lead, cwd),
        _doctor_worker("sidekick", cfg.sidekick, cwd),
    )
    exit_code = 0
    if any(report.get("auth_required") for report in reports):
        exit_code = 3
    elif any(not report["ok"] for report in reports):
        exit_code = 2

    if args.json:
        print(json.dumps({"ok": exit_code == 0, "workers": reports}, ensure_ascii=False, indent=2, sort_keys=True))
        return exit_code

    for report in reports:
        print(f"[{report['role']}] {'ok' if report['ok'] else 'failed'}")
        print(f"  command: {' '.join(report['command'])}")
        print(f"  executable: {report['executable']} ({'found' if report['executable_found'] else 'not found'})")
        if report.get("agent_info"):
            info = report["agent_info"]
            print(f"  agent: {info.get('name')} {info.get('version')}")
        if report["auth_methods"]:
            print(f"  auth methods: {len(report['auth_methods'])} exposed")
        if report.get("auth_statuses"):
            print(f"  auth status: {report['auth_statuses'][-1]['state']}")
        if report.get("model_options"):
            for option in report["model_options"]:
                print(f"  model option {option['config_id']}: current={option['current_value']}")
                values = option["values"]
                shown = values[:30]
                suffix = f" ... ({len(values) - len(shown)} more)" if len(values) > len(shown) else ""
                print(f"    values: {', '.join(shown) or '(none)'}{suffix}")
        else:
            print("  model options: none exposed")
        if report.get("requested_model"):
            available = report.get("requested_model_available")
            print(f"  requested model: {report['requested_model']} (available={available})")
        if report["error"]:
            print(f"  error: {report['error']}")
    return exit_code


def runs_list(args: argparse.Namespace) -> int:
    cwd = Path(args.cwd).resolve()
    root = Path(args.runs_dir) if args.runs_dir else cwd / ".duo" / "runs"
    rows: list[dict[str, Any]] = []
    for run_dir in list_runs(root):
        summary_path = run_dir / "summary.json"
        row: dict[str, Any] = {"run_id": run_dir.name, "path": str(run_dir)}
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                row.update(
                    {"status": summary.get("status"), "rounds": summary.get("rounds"), "task": summary.get("task")}
                )
            except json.JSONDecodeError:
                row["status"] = "invalid-summary"
        rows.append(row)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            print(
                f"{row['run_id']}  {row.get('status', 'unknown')}  "
                f"rounds={row.get('rounds', '?')}  {row.get('task', '')}"
            )
        if not rows:
            print(f"no runs under {root}")
    return 0


def runs_show(args: argparse.Namespace) -> int:
    cwd = Path(args.cwd).resolve()
    root = Path(args.runs_dir) if args.runs_dir else cwd / ".duo" / "runs"
    if Path(args.run_id).name != args.run_id:
        _print_err("run_id must not contain path separators")
        return 2
    run_dir = root / args.run_id
    if not run_dir.is_dir():
        _print_err(f"run not found: {run_dir}")
        return 2
    if args.events:
        path = run_dir / "events.jsonl"
    else:
        path = run_dir / "summary.json"
    if not path.exists():
        _print_err(f"file not found: {path}")
        return 2
    print(path.read_text(encoding="utf-8", errors="replace"), end="")
    return 0


async def acp_main(args: argparse.Namespace) -> int:
    cfg = _load(args, cwd=os.getcwd())
    await serve_agent(cfg)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="duo", description="Orchestrate lead/reviewer and implementation ACP agents")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_config(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", help="Path to duo.toml")

    acp_parser = sub.add_parser("acp", help="Run as an ACP agent over stdio")
    add_config(acp_parser)
    acp_parser.set_defaults(async_func=acp_main)

    run_parser = sub.add_parser("run", help="Run one orchestration task without an editor")
    add_config(run_parser)
    run_parser.add_argument("task")
    run_parser.add_argument("--cwd", default=os.getcwd())
    run_parser.add_argument("--max-rounds", type=int)
    run_parser.add_argument("--lead-model")
    run_parser.add_argument("--sidekick-model")
    run_parser.add_argument("--permission", choices=["ask", "allow-edits", "deny"])
    run_parser.add_argument("--timeout-stage", type=float)
    run_parser.add_argument("--allow-dirty", action="store_true", default=None)
    run_parser.add_argument("--json", action="store_true")
    run_parser.set_defaults(async_func=run_headless)

    doctor_parser = sub.add_parser("doctor", help="Check downstream agents without sending prompts")
    add_config(doctor_parser)
    doctor_parser.add_argument("--cwd", default=os.getcwd())
    doctor_parser.add_argument("--json", action="store_true")
    doctor_parser.set_defaults(async_func=doctor)

    runs_parser = sub.add_parser("runs", help="Inspect recorded runs")
    runs_sub = runs_parser.add_subparsers(dest="runs_command", required=True)
    list_parser = runs_sub.add_parser("list")
    list_parser.add_argument("--cwd", default=os.getcwd())
    list_parser.add_argument("--runs-dir")
    list_parser.add_argument("--json", action="store_true")
    list_parser.set_defaults(func=runs_list)
    show_parser = runs_sub.add_parser("show")
    show_parser.add_argument("run_id")
    show_parser.add_argument("--cwd", default=os.getcwd())
    show_parser.add_argument("--runs-dir")
    show_parser.add_argument("--events", action="store_true")
    show_parser.set_defaults(func=runs_show)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if hasattr(args, "async_func"):
            return asyncio.run(args.async_func(args))
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except ConfigError as exc:
        _print_err(f"configuration error: {exc}")
        return exc.exit_code
    except StartupError as exc:
        _print_err(f"startup error: {exc}")
        return exc.exit_code
    except DuoError as exc:
        _print_err(f"error: {exc}")
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
