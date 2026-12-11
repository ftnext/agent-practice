from pathlib import Path

from acp_duo.config import DuoConfig, WorkerConfig
from acp_duo.pipeline import Pipeline, collect_diff, preflight_git, truncate_diff
from acp_duo.recorder import RunRecorder
from acp_duo.worker import WorkerHandle
from tests.helpers import commit_paths, fake_command, init_git_repo


def make_pipeline(
    tmp_path: Path, lead_scenario: str = "approve", max_rounds: int = 2, sidekick_scenario: str = "approve"
) -> Pipeline:
    init_git_repo(tmp_path)
    lead_command, lead_env = fake_command(lead_scenario)
    sidekick_command, sidekick_env = fake_command(sidekick_scenario)
    sidekick_env["FAKE_WRITE_FILE"] = "implemented.txt"
    cfg = DuoConfig(
        lead=WorkerConfig(lead_command, "gpt-6.2", lead_env),
        sidekick=WorkerConfig(sidekick_command, "swe-2.1", sidekick_env),
        max_rounds=max_rounds,
        stage_timeout_sec=10,
        inactivity_timeout_sec=3,
    )
    recorder = RunRecorder(tmp_path / ".duo" / "runs")
    lead = WorkerHandle("lead", cfg.lead, recorder=recorder)
    sidekick = WorkerHandle("sidekick", cfg.sidekick, recorder=recorder)
    messages: list[str] = []

    async def progress(message: str) -> None:
        messages.append(message)

    pipeline = Pipeline(config=cfg, lead=lead, sidekick=sidekick, recorder=recorder, progress=progress)
    pipeline.test_messages = messages  # type: ignore[attr-defined]
    return pipeline


async def test_pipeline_approves_with_fake_agents(tmp_path):
    pipeline = make_pipeline(tmp_path, "approve", max_rounds=1)
    result = await pipeline.run("add a tiny feature", tmp_path)
    assert result.status == "approved"
    assert result.exit_code == 0
    assert result.rounds == 1
    assert result.summary_path is not None
    assert Path(result.summary_path).exists()
    assert (tmp_path / "implemented.txt").exists()
    run_dir = Path(result.summary_path).parent
    diff_text = (run_dir / "round-1-diff.patch").read_text(encoding="utf-8")
    assert "implemented.txt" in diff_text
    assert "+implemented line" in diff_text
    events = (run_dir / "events.jsonl").read_text(encoding="utf-8")
    assert '"role": "lead"' in events
    assert '"role": "sidekick"' in events


async def test_pipeline_revise_then_approve_uses_second_round(tmp_path):
    pipeline = make_pipeline(tmp_path, "revise_then_approve", max_rounds=2)
    result = await pipeline.run("add a tiny feature", tmp_path)
    assert result.status == "approved"
    assert result.exit_code == 0
    assert result.rounds == 2
    run_dir = Path(result.summary_path).parent
    assert (run_dir / "round-1-implement.md").exists()
    assert (run_dir / "round-2-implement.md").exists()


async def test_pipeline_invalid_review_json_retries_once(tmp_path):
    pipeline = make_pipeline(tmp_path, "invalid_json", max_rounds=1)
    result = await pipeline.run("add a tiny feature", tmp_path)
    assert result.status == "approved"
    assert result.exit_code == 0
    run_dir = Path(result.summary_path).parent
    assert (run_dir / "round-1-review-json-retry.md").exists()


async def test_pipeline_max_rounds_returns_exit_one(tmp_path):
    pipeline = make_pipeline(tmp_path, "always_revise", max_rounds=2)
    result = await pipeline.run("add a tiny feature", tmp_path)
    assert result.status == "max_rounds"
    assert result.exit_code == 1
    assert result.rounds == 2
    assert result.verdict is not None
    assert result.verdict.issues


async def test_pipeline_fails_when_worker_crashes(tmp_path):
    pipeline = make_pipeline(tmp_path, "approve", max_rounds=1, sidekick_scenario="crash")
    result = await pipeline.run("add a tiny feature", tmp_path)
    assert result.status == "failed"
    assert result.exit_code == 2
    assert result.error


async def test_pipeline_stops_on_dirty_tree(tmp_path):
    init_git_repo(tmp_path)
    (tmp_path / "dirty.txt").write_text("dirty\n", encoding="utf-8")
    lead_command, lead_env = fake_command("approve")
    sidekick_command, sidekick_env = fake_command("approve")
    cfg = DuoConfig(
        lead=WorkerConfig(lead_command, "gpt-6.2", lead_env),
        sidekick=WorkerConfig(sidekick_command, "swe-2.1", sidekick_env),
    )
    recorder = RunRecorder(tmp_path / ".duo" / "runs")
    pipeline = Pipeline(
        config=cfg,
        lead=WorkerHandle("lead", cfg.lead, recorder=recorder),
        sidekick=WorkerHandle("sidekick", cfg.sidekick, recorder=recorder),
        recorder=recorder,
    )
    result = await pipeline.run("add a tiny feature", tmp_path)
    assert result.status == "failed"
    assert result.exit_code == 2
    assert "uncommitted changes" in (result.error or "")


async def test_git_diff_includes_untracked_files(tmp_path):
    init_git_repo(tmp_path)
    base = await preflight_git(tmp_path, allow_dirty=True)
    (tmp_path / "new.txt").write_text("hello\n", encoding="utf-8")
    diff, stat = await collect_diff(tmp_path, base)
    assert "new file mode" in diff
    assert "+hello" in diff
    assert "untracked: new.txt" in stat


def test_truncate_diff():
    diff, truncated = truncate_diff("x" * 20, 10)
    assert truncated
    assert "diff truncated" in diff
    assert len(diff.encode()) > 10


async def test_preflight_ignores_dirty_files_outside_cwd(tmp_path):
    init_git_repo(tmp_path)
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (subdir / "README.md").write_text("sub\n", encoding="utf-8")
    commit_paths(tmp_path, ["subdir/README.md"], "add subdir")
    (tmp_path / "outside.txt").write_text("unrelated\n", encoding="utf-8")
    # The outside file is dirty relative to the repository, but outside the scoped cwd.
    await preflight_git(subdir, allow_dirty=False)


async def test_duo_artifacts_are_ignored_in_git_subdir(tmp_path):
    init_git_repo(tmp_path)
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (subdir / "tracked.txt").write_text("tracked\n", encoding="utf-8")
    commit_paths(tmp_path, ["subdir/tracked.txt"], "add subdir")
    recorder = RunRecorder(subdir / ".duo" / "runs")
    recorder.event("test", "test", {"ok": True})
    base = await preflight_git(subdir, allow_dirty=False)
    diff, _stat = await collect_diff(subdir, base)
    assert ".duo" not in diff
