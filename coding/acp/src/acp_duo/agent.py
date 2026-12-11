from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import acp
from acp import PROTOCOL_VERSION
from acp.exceptions import RequestError
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AgentThoughtChunk,
    CloseSessionResponse,
    Implementation,
    InitializeResponse,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    RequestPermissionResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
)

from .config import DuoConfig
from .permissions import deny_response, is_write_tool_call
from .pipeline import Pipeline
from .recorder import RunRecorder
from .worker import WorkerHandle


@dataclass(slots=True)
class DuoSessionState:
    session_id: str
    cwd: str
    pipeline: Pipeline | None = None
    prompt_task: asyncio.Task | None = None


class DuoAgent:
    """ACP agent that orchestrates two downstream ACP agents."""

    def __init__(self, config: DuoConfig | None = None) -> None:
        self.config = config or DuoConfig()
        self.conn: Any = None
        self.sessions: dict[str, DuoSessionState] = {}
        self._prompt_lock = asyncio.Lock()
        self._prompt_active = False

    def on_connect(self, conn: Any) -> None:
        self.conn = conn

    async def initialize(
        self, protocol_version: int, client_capabilities: Any = None, client_info: Any = None, **kwargs: Any
    ) -> InitializeResponse:
        return InitializeResponse(
            protocolVersion=PROTOCOL_VERSION,
            agentInfo=Implementation(name="acp-duo", title="acp-duo orchestrator", version="0.1.0"),
            agentCapabilities=AgentCapabilities(
                sessionCapabilities=SessionCapabilities(close=SessionCloseCapabilities())
            ),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: list[Any] | None = None,
        system_prompt: Any = None,
        config_options: list[Any] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        session_id = f"duo-{uuid.uuid4().hex}"
        self.sessions[session_id] = DuoSessionState(session_id=session_id, cwd=cwd)
        return NewSessionResponse(sessionId=session_id)

    async def prompt(self, session_id: str, prompt: list[Any], **kwargs: Any) -> PromptResponse:
        state = self.sessions.get(session_id)
        if state is None:
            raise RequestError.resource_not_found(session_id)
        if self._prompt_active:
            raise RequestError.internal_error({"detail": "acp-duo already has a prompt in flight"})
        text = "".join(block.text for block in prompt if isinstance(block, TextContentBlock)).strip()
        if not text:
            raise RequestError.invalid_params({"detail": "prompt must contain text"})

        self._prompt_active = True
        try:
            async with self._prompt_lock:
                state.prompt_task = asyncio.current_task()
                try:
                    result = await self._run_pipeline(state, text)
                finally:
                    state.prompt_task = None
                if result.status == "cancelled":
                    return PromptResponse(stopReason="cancelled")
                return PromptResponse(stopReason="end_turn")
        finally:
            self._prompt_active = False

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        state = self.sessions.get(session_id)
        if state is not None and state.pipeline is not None:
            await state.pipeline.cancel()

    async def close_session(self, session_id: str, **kwargs: Any) -> CloseSessionResponse:
        state = self.sessions.pop(session_id, None)
        if state is not None and state.pipeline is not None:
            await state.pipeline.cancel()
            task = state.prompt_task
            if task is not None and task is not asyncio.current_task() and not task.done():
                try:
                    await asyncio.wait_for(task, timeout=10)
                except Exception:
                    pass
        return CloseSessionResponse()

    async def _run_pipeline(self, state: DuoSessionState, task: str):
        cwd = Path(state.cwd).resolve()
        runs_root = Path(self.config.runs_dir)
        if not runs_root.is_absolute():
            runs_root = cwd / runs_root
        recorder = RunRecorder(runs_root)

        async def forward_update(role: str, update: Any, is_first_text_chunk: bool = False) -> None:
            if self.conn is None:
                return
            converted = self._convert_downstream_update(role, update, is_first_text_chunk=is_first_text_chunk)
            await self.conn.session_update(session_id=state.session_id, update=converted)

        async def forward_permission(
            role: str, tool_call: Any, options: list[PermissionOption]
        ) -> RequestPermissionResponse:
            if role == "lead" and is_write_tool_call(tool_call):
                return deny_response()
            if self.conn is None:
                return deny_response()
            title = getattr(tool_call, "title", None) or getattr(tool_call, "name", None) or "tool call"
            display_tool_call = tool_call.model_copy(
                update={
                    "tool_call_id": f"{role}:{tool_call.tool_call_id}",
                    "title": f"[{role}] {title}",
                }
            )
            return await self.conn.request_permission(
                session_id=state.session_id,
                tool_call=display_tool_call,
                options=options,
            )

        lead = WorkerHandle(
            "lead",
            self.config.lead,
            recorder=recorder,
            forward_update=forward_update,
            permission_handler=forward_permission,
            permission_timeout_sec=self.config.permission_timeout_sec,
        )
        sidekick = WorkerHandle(
            "sidekick",
            self.config.sidekick,
            recorder=recorder,
            forward_update=forward_update,
            permission_handler=forward_permission,
            permission_timeout_sec=self.config.permission_timeout_sec,
        )

        async def progress(message: str) -> None:
            if self.conn is not None:
                await self.conn.session_update(
                    session_id=state.session_id,
                    update=AgentMessageChunk(content=TextContentBlock(text=message + "\n")),
                )

        pipeline = Pipeline(config=self.config, lead=lead, sidekick=sidekick, recorder=recorder, progress=progress)
        state.pipeline = pipeline
        try:
            result = await pipeline.run(task, cwd)
        finally:
            state.pipeline = None

        final_lines = [
            "\n[pipeline] final result",
            f"status: {result.status}",
            f"rounds: {result.rounds}",
            f"summary: {result.summary_path}",
        ]
        if result.error:
            final_lines.append(f"error: {result.error}")
        if result.verdict and result.verdict.issues:
            final_lines.append("issues:")
            final_lines.extend(
                f"- {issue.file + ': ' if issue.file else ''}{issue.detail}" for issue in result.verdict.issues
            )
        await progress("\n".join(final_lines) + "\n")
        return result

    def _convert_downstream_update(self, role: str, update: Any, *, is_first_text_chunk: bool = False) -> Any:
        if isinstance(update, AgentMessageChunk | AgentThoughtChunk) and isinstance(update.content, TextContentBlock):
            prefix = f"[{role}] " if is_first_text_chunk else ""
            return update.model_copy(update={"content": TextContentBlock(text=prefix + update.content.text)})
        if isinstance(update, ToolCallStart | ToolCallProgress):
            title = update.title or update.name or "tool call"
            return update.model_copy(
                update={
                    "tool_call_id": f"{role}:{update.tool_call_id}",
                    "title": f"[{role}] {title}",
                }
            )
        return update

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise RequestError.method_not_found(f"_{method}")

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        return None


async def serve_agent(config: DuoConfig | None = None) -> None:
    await acp.run_agent(DuoAgent(config))
