from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import acp
from acp import PROTOCOL_VERSION
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    AuthMethodAgent,
    AuthStatusResponse,
    CloseSessionResponse,
    Implementation,
    InitializeResponse,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SetSessionConfigOptionResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)


def _texts(prompt: list[Any]) -> str:
    return "".join(block.text for block in prompt if isinstance(block, TextContentBlock))


class FakeAgent:
    def __init__(self) -> None:
        self.conn: Any = None
        self.scenario = os.environ.get("FAKE_SCENARIO", "approve")
        self.models = os.environ.get("FAKE_MODELS", "gpt-6.2,swe-2.1").split(",")
        self.selected_model = self.models[0] if self.models else ""
        self.session_id = f"fake-{uuid.uuid4().hex}"
        self.review_count = 0
        self.permission_requested = False
        self.cancelled = False
        self.cwd = Path.cwd()

    def on_connect(self, conn: Any) -> None:
        self.conn = conn

    def _model_options(self) -> list[Any]:
        if self.scenario == "no_models":
            return []
        return [
            SessionConfigOptionSelect(
                id="model",
                name="Model",
                category="model",
                currentValue=self.selected_model,
                options=[SessionConfigSelectOption(value=value, name=value) for value in self.models],
            )
        ]

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        auth_methods = []
        if self.scenario == "auth":
            auth_methods = [AuthMethodAgent(id="fake-login", name="Fake login")]
        return InitializeResponse(
            protocolVersion=PROTOCOL_VERSION,
            agentInfo=Implementation(name="fake-agent", title="Fake ACP Agent", version="1.0"),
            authMethods=auth_methods,
        )

    async def auth_status(self, **kwargs: Any) -> AuthStatusResponse:
        state = "unauthenticated" if self.scenario in {"auth", "auth_status_unauthenticated"} else "authenticated"
        return AuthStatusResponse(state=state)

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        if self.scenario == "auth":
            raise RequestError.auth_required({"detail": "fake authentication required"})
        self.cwd = Path(cwd).resolve()
        return NewSessionResponse(sessionId=self.session_id, configOptions=self._model_options())

    async def set_config_option(
        self, config_id: str, session_id: str, value: str | bool, **kwargs: Any
    ) -> SetSessionConfigOptionResponse:
        if config_id == "model" and isinstance(value, str):
            self.selected_model = value
        return SetSessionConfigOptionResponse(configOptions=self._model_options())

    async def close_session(self, session_id: str, **kwargs: Any) -> CloseSessionResponse:
        return CloseSessionResponse()

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        self.cancelled = True

    async def _send_text(self, text: str) -> None:
        await self.conn.session_update(
            session_id=self.session_id,
            update=AgentMessageChunk(content=TextContentBlock(text=text), messageId=str(uuid.uuid4())),
        )

    async def _maybe_permission(self) -> None:
        if self.scenario != "permission" or self.permission_requested:
            return
        self.permission_requested = True
        tool_call = ToolCallUpdate(toolCallId="fake-permission", title="Edit file", kind="edit")
        options = [
            PermissionOption(optionId="allow", name="Allow once", kind="allow_once"),
            PermissionOption(optionId="reject", name="Reject once", kind="reject_once"),
        ]
        response = await self.conn.request_permission(session_id=self.session_id, tool_call=tool_call, options=options)
        await self._send_text(f"permission outcome={response.outcome.model_dump(mode='json', by_alias=True)}\n")

    async def _maybe_tool_call(self) -> None:
        if self.scenario != "toolcall":
            return
        await self.conn.session_update(
            session_id=self.session_id,
            update=ToolCallStart(toolCallId="tool-1", title="Read file", kind="read", status="in_progress"),
        )
        await self.conn.session_update(
            session_id=self.session_id,
            update=ToolCallProgress(toolCallId="tool-1", title="Read file", kind="read", status="completed"),
        )

    def _review_text(self) -> str:
        self.review_count += 1
        if self.scenario == "revise_then_approve" and self.review_count == 1:
            return '{"verdict":"revise","issues":[{"file":"src/example.py","detail":"add the missing edge case"}]}'
        if self.scenario == "always_revise":
            return '{"verdict":"revise","issues":[{"file":null,"detail":"still not good enough"}]}'
        if self.scenario == "invalid_json" and self.review_count == 1:
            return "I think this is mostly fine, but JSON is hard."
        return '{"verdict":"approve","issues":[]}'

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        text = _texts(prompt)
        if self.scenario == "crash" and "implementation sidekick" in text.lower():
            os._exit(4)
        if self.scenario == "delayed":
            delay = float(os.environ.get("FAKE_DELAY", "5"))
            elapsed = 0.0
            while elapsed < delay and not self.cancelled:
                await asyncio.sleep(0.05)
                elapsed += 0.05
            if self.cancelled:
                return PromptResponse(stopReason="cancelled")

        await self._maybe_permission()
        await self._maybe_tool_call()

        if "re-output the same review" in text.lower():
            self.review_count += 1
            output = '{"verdict":"approve","issues":[]}'
        elif "review the implementation diff" in text.lower():
            output = self._review_text()
        elif "create a concrete implementation plan" in text.lower():
            output = "PLAN: inspect, implement, test\n"
        elif "implementation sidekick" in text.lower():
            write_file = os.environ.get("FAKE_WRITE_FILE")
            if write_file:
                target = (self.cwd / write_file).resolve()
                if target.is_relative_to(self.cwd):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("a", encoding="utf-8") as handle:
                        handle.write("implemented line\n")
            output = "IMPLEMENTATION DONE\n"
        else:
            output = f"FAKE RESPONSE: {text[:120]}\n"
        await self._send_text(output)
        return PromptResponse(stopReason="end_turn")

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise RequestError.method_not_found(f"_{method}")

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        return None


async def main() -> None:
    await acp.run_agent(FakeAgent(), use_unstable_protocol=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        sys.exit(130)
