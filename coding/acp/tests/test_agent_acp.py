from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import acp
from acp.schema import AgentMessageChunk, AllowedOutcome, RequestPermissionResponse, TextContentBlock

from tests.helpers import FAKE_AGENT, init_git_repo


def write_fake_duo_config(path: Path, *, sidekick_scenario: str = "approve") -> Path:
    python = json.dumps(sys.executable)
    fake = json.dumps(str(FAKE_AGENT))
    config = path / "duo.toml"
    config.write_text(
        f"""
max_rounds = 1
stage_timeout_sec = 5
inactivity_timeout_sec = 2
permission = "deny"
allow_dirty = false

[lead]
command = [{python}, {fake}]
model = "gpt-6.2"

[lead.env]
FAKE_SCENARIO = "approve"
FAKE_MODELS = "gpt-6.2,swe-2.1"

[sidekick]
command = [{python}, {fake}]
model = "swe-2.1"

[sidekick.env]
FAKE_SCENARIO = "{sidekick_scenario}"
FAKE_MODELS = "gpt-6.2,swe-2.1"
FAKE_DELAY = "4"
FAKE_WRITE_FILE = "implemented.txt"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "duo.toml"], cwd=path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "-m", "add duo config"],
        cwd=path,
        check=True,
        capture_output=True,
    )
    return config


class OuterClient:
    def __init__(self) -> None:
        self.updates: list[Any] = []

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.updates.append((session_id, update))

    async def request_permission(self, session_id: str, tool_call: Any, options: list[Any], **kwargs: Any) -> Any:
        raise AssertionError("no permission expected in this test")

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError(method)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        return None


class PermissionAllowingClient(OuterClient):
    def __init__(self) -> None:
        super().__init__()
        self.permission_calls: list[tuple[str, Any]] = []

    async def request_permission(self, session_id: str, tool_call: Any, options: list[Any], **kwargs: Any) -> Any:
        self.permission_calls.append((session_id, tool_call))
        return RequestPermissionResponse(outcome=AllowedOutcome(optionId=options[0].option_id))


def spawn_duo_acp(cwd: Path, client: OuterClient):
    return acp.spawn_agent_process(
        client,
        sys.executable,
        "-m",
        "acp_duo.cli",
        "acp",
        "--config",
        str(cwd / "duo.toml"),
        cwd=cwd,
    )


async def test_duo_agent_acp_prompt_contract(tmp_path):
    init_git_repo(tmp_path)
    write_fake_duo_config(tmp_path)
    client = OuterClient()
    async with spawn_duo_acp(tmp_path, client) as (conn, _process):
        init = await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
        assert init.agent_info is not None
        assert init.agent_info.name == "acp-duo"
        session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
        response = await asyncio.wait_for(
            conn.prompt(session_id=session.session_id, prompt=[TextContentBlock(text="add a tiny feature")]),
            timeout=15,
        )
        assert response.stop_reason == "end_turn"
        text = "".join(
            update.content.text
            for _sid, update in client.updates
            if isinstance(update, AgentMessageChunk) and isinstance(update.content, TextContentBlock)
        )
        assert "[lead] PLAN:" in text
        assert "[sidekick] IMPLEMENTATION DONE" in text
        assert "[pipeline] final result" in text
        assert "status: approved" in text
        assert (tmp_path / ".duo" / "runs").exists()
        await conn.close_session(session_id=session.session_id)


async def test_duo_agent_acp_cancel_contract(tmp_path):
    init_git_repo(tmp_path)
    write_fake_duo_config(tmp_path, sidekick_scenario="delayed")
    client = OuterClient()
    async with spawn_duo_acp(tmp_path, client) as (conn, _process):
        await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
        session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
        prompt_task = asyncio.create_task(
            conn.prompt(session_id=session.session_id, prompt=[TextContentBlock(text="add a tiny feature")])
        )
        await asyncio.sleep(0.5)
        await conn.cancel(session_id=session.session_id)
        response = await asyncio.wait_for(prompt_task, timeout=10)
        assert response.stop_reason == "cancelled"
        await conn.close_session(session_id=session.session_id)


async def test_duo_agent_rejects_concurrent_prompts(tmp_path):
    init_git_repo(tmp_path)
    write_fake_duo_config(tmp_path, sidekick_scenario="delayed")
    client = OuterClient()
    async with spawn_duo_acp(tmp_path, client) as (conn, _process):
        await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
        session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
        first = asyncio.create_task(conn.prompt(session_id=session.session_id, prompt=[TextContentBlock(text="first")]))
        await asyncio.sleep(0.3)
        try:
            try:
                await conn.prompt(session_id=session.session_id, prompt=[TextContentBlock(text="second")])
                raise AssertionError("second prompt should have been rejected")
            except Exception as exc:
                detail = getattr(exc, "data", {}) or {}
                assert "already has a prompt in flight" in str(detail)
        finally:
            await conn.cancel(session_id=session.session_id)
        response = await asyncio.wait_for(first, timeout=10)
        assert response.stop_reason == "cancelled"
        await conn.close_session(session_id=session.session_id)


async def test_duo_agent_forwards_permission_with_role_prefix(tmp_path):
    init_git_repo(tmp_path)
    write_fake_duo_config(tmp_path, sidekick_scenario="permission")
    client = PermissionAllowingClient()
    async with spawn_duo_acp(tmp_path, client) as (conn, _process):
        await conn.initialize(protocol_version=acp.PROTOCOL_VERSION)
        session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
        response = await asyncio.wait_for(
            conn.prompt(session_id=session.session_id, prompt=[TextContentBlock(text="add a tiny feature")]),
            timeout=15,
        )
        assert response.stop_reason == "end_turn"
        assert client.permission_calls
        permission_session, tool_call = client.permission_calls[0]
        assert permission_session == session.session_id
        assert tool_call.tool_call_id.startswith("sidekick:")
        assert tool_call.title.startswith("[sidekick]")
        await conn.close_session(session_id=session.session_id)
