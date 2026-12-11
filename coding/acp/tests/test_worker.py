from pathlib import Path

import pytest

from acp_duo.config import WorkerConfig
from acp_duo.errors import AuthRequiredError, ModelSelectionError, StageTimeoutError
from acp_duo.recorder import RunRecorder
from acp_duo.worker import WorkerHandle
from tests.helpers import fake_command


def make_worker(tmp_path: Path, scenario: str = "approve", model: str = "swe-2.1") -> WorkerHandle:
    command, env = fake_command(scenario)
    return WorkerHandle(
        "sidekick",
        WorkerConfig(command=command, model=model, env=env),
        recorder=RunRecorder(tmp_path / "runs"),
    )


async def test_worker_start_prompt_and_close(tmp_path):
    worker = make_worker(tmp_path)
    started = await worker.start(tmp_path)
    assert started.session.session_id.startswith("fake-")
    result = await worker.prompt("hello", stage_timeout_sec=5, inactivity_timeout_sec=2)
    assert "FAKE RESPONSE: hello" in result.text
    assert result.stop_reason == "end_turn"
    await worker.close()
    assert worker.process is not None
    assert worker.process.returncode is not None


async def test_worker_auth_required(tmp_path):
    worker = make_worker(tmp_path, scenario="auth")
    with pytest.raises(AuthRequiredError):
        await worker.start(tmp_path)


async def test_worker_rejects_unavailable_exact_model(tmp_path):
    worker = make_worker(tmp_path, model="gpt-6")
    with pytest.raises(ModelSelectionError, match="gpt-6"):
        await worker.start(tmp_path)


async def test_worker_inactivity_timeout(tmp_path):
    command, env = fake_command("delayed")
    env["FAKE_DELAY"] = "3"
    worker = WorkerHandle(
        "sidekick",
        WorkerConfig(command=command, model="swe-2.1", env=env),
        recorder=RunRecorder(tmp_path / "runs"),
    )
    await worker.start(tmp_path)
    with pytest.raises(StageTimeoutError):
        await worker.prompt("hello", stage_timeout_sec=10, inactivity_timeout_sec=0.2)
    await worker.close()


async def test_worker_permission_scenario_is_denied_by_policy(tmp_path):
    command, env = fake_command("permission")
    worker = WorkerHandle(
        "sidekick",
        WorkerConfig(command=command, model="swe-2.1", env=env),
        recorder=RunRecorder(tmp_path / "runs"),
    )
    await worker.start(tmp_path)
    result = await worker.prompt("hello", stage_timeout_sec=5, inactivity_timeout_sec=2)
    assert "permission outcome" in result.text
    assert "cancelled" in result.text
    await worker.close()


async def test_worker_tool_call_updates_are_recorded(tmp_path):
    command, env = fake_command("toolcall")
    recorder = RunRecorder(tmp_path / "runs")
    worker = WorkerHandle(
        "sidekick",
        WorkerConfig(command=command, model="swe-2.1", env=env),
        recorder=recorder,
    )
    await worker.start(tmp_path)
    await worker.prompt("hello", stage_timeout_sec=5, inactivity_timeout_sec=2)
    await worker.close()
    events = recorder.events_path.read_text(encoding="utf-8")
    assert '"type": "tool_call"' in events
    assert '"type": "tool_call_update"' in events


async def test_worker_auth_status_unauthenticated(tmp_path):
    worker = make_worker(tmp_path, scenario="auth_status_unauthenticated")
    with pytest.raises(AuthRequiredError):
        await worker.start(tmp_path)
