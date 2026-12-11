from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import acp
from acp import PROTOCOL_VERSION
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    ClientCapabilities,
    Implementation,
    InitializeResponse,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallUpdate,
)

from .config import WorkerConfig
from .errors import AuthRequiredError, PipelineCancelled, StageTimeoutError, StartupError
from .models import ModelSelection, apply_model_selection
from .permissions import PermissionPolicy, deny_response
from .recorder import RunRecorder, jsonable

ForwardUpdate = Callable[[str, Any, bool], Awaitable[None]]
PermissionHandler = Callable[[str, ToolCallUpdate, list[PermissionOption]], Awaitable[RequestPermissionResponse]]


@dataclass(slots=True)
class PromptResult:
    text: str
    stop_reason: str
    response: PromptResponse


@dataclass(slots=True)
class WorkerStartResult:
    initialize: InitializeResponse
    session: NewSessionResponse
    model_selection: ModelSelection | None


class WorkerClient:
    def __init__(
        self,
        *,
        role: str,
        recorder: RunRecorder | None = None,
        forward_update: ForwardUpdate | None = None,
        permission_handler: PermissionHandler | None = None,
        permission_policy: PermissionPolicy | None = None,
        permission_timeout_sec: float = 120,
    ) -> None:
        self.role = role
        self.recorder = recorder
        self.forward_update = forward_update
        self.permission_handler = permission_handler
        self.permission_policy = permission_policy or PermissionPolicy()
        self.permission_timeout_sec = permission_timeout_sec
        self.output_parts: list[str] = []
        self.last_event_monotonic = time.monotonic()
        self.forward_errors: list[BaseException] = []
        self.auth_statuses: list[dict[str, Any]] = []
        self._streamed_text_in_prompt = False

    def touch(self) -> None:
        self.last_event_monotonic = time.monotonic()

    def clear_output(self) -> None:
        self.output_parts.clear()
        self._streamed_text_in_prompt = False
        self.touch()

    @property
    def output_text(self) -> str:
        return "".join(self.output_parts)

    def _record(self, event_type: str, payload: Any) -> None:
        if self.recorder is not None:
            self.recorder.event(self.role, event_type, payload)

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.touch()
        event_type = getattr(update, "session_update", type(update).__name__)
        self._record(str(event_type), update)
        is_first_text_chunk = False
        if isinstance(update, AgentMessageChunk) and isinstance(update.content, TextContentBlock):
            self.output_parts.append(update.content.text)
            if not self._streamed_text_in_prompt:
                is_first_text_chunk = True
                self._streamed_text_in_prompt = True
        if self.forward_update is not None:
            try:
                await self.forward_update(self.role, update, is_first_text_chunk)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # upstream disconnect must not kill notification delivery
                self.forward_errors.append(exc)
                self._record("forward_error", {"error": repr(exc)})

    async def request_permission(
        self, session_id: str, tool_call: ToolCallUpdate, options: list[PermissionOption], **kwargs: Any
    ) -> RequestPermissionResponse:
        self.touch()
        self._record("permission_request", {"tool_call": tool_call, "options": options})
        handler = self.permission_handler
        try:
            if handler is not None:
                response = await asyncio.wait_for(
                    handler(self.role, tool_call, options), timeout=self.permission_timeout_sec
                )
            else:
                response = await asyncio.wait_for(
                    self.permission_policy.decide(role=self.role, tool_call=tool_call, options=options),
                    timeout=self.permission_timeout_sec,
                )
        except TimeoutError:
            response = deny_response()
            self._record("permission_timeout", {"tool_call": tool_call})
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            response = deny_response()
            self._record("permission_error", {"error": repr(exc), "tool_call": tool_call})
        self._record("permission_response", response)
        self.touch()
        return response

    async def auth_status_update(self, state: str, accounts: list[Any] | None = None, **kwargs: Any) -> None:
        self.touch()
        payload = {"state": state, "accounts": [jsonable(account) for account in accounts or []]}
        self.auth_statuses.append(payload)
        self._record("auth_status_update", payload)

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise RequestError.method_not_found(f"_{method}")

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        self._record("extension_notification", {"method": method, "params": params})

    def on_connect(self, conn: Any) -> None:
        return None


class WorkerHandle:
    def __init__(
        self,
        role: str,
        config: WorkerConfig,
        *,
        recorder: RunRecorder | None = None,
        forward_update: ForwardUpdate | None = None,
        permission_handler: PermissionHandler | None = None,
        permission_policy: PermissionPolicy | None = None,
        permission_timeout_sec: float = 120,
    ) -> None:
        if not config.command:
            raise StartupError(f"{role}: command must not be empty")
        self.role = role
        self.config = config
        self.client = WorkerClient(
            role=role,
            recorder=recorder,
            forward_update=forward_update,
            permission_handler=permission_handler,
            permission_policy=permission_policy,
            permission_timeout_sec=permission_timeout_sec,
        )
        self.conn: Any = None
        self.process: asyncio.subprocess.Process | None = None
        self.session_id: str | None = None
        self.start_result: WorkerStartResult | None = None
        self._cm: Any = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._closed = False
        self._inactivity_triggered = False
        self._forward_error_triggered = False

    async def start(self, cwd: str | Path, *, apply_model: bool = True) -> WorkerStartResult:
        cwd_path = Path(cwd).resolve()
        if self.conn is not None:
            if self.start_result is None:
                raise StartupError(f"{self.role}: worker is in an inconsistent started state")
            return self.start_result
        command = self.config.command
        env = dict(self.config.env)
        self._cm = acp.spawn_agent_process(
            self.client,
            command[0],
            *command[1:],
            env=env,
            cwd=cwd_path,
            transport_kwargs={"shutdown_timeout": 5.0, "limit": 50 * 1024 * 1024},
            use_unstable_protocol=True,
        )
        try:
            self.conn, self.process = await self._cm.__aenter__()
            self._start_stderr_drain()
            initialize = await self.conn.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=ClientCapabilities(),
                client_info=Implementation(name="acp-duo", title="acp-duo", version="0.1.0"),
            )
            try:
                auth_status = await self.conn.auth_status()
                payload = {"state": auth_status.state, "accounts": [jsonable(a) for a in auth_status.accounts or []]}
                self.client.auth_statuses.append(payload)
                self.client._record("auth_status", payload)
                if auth_status.state == "unauthenticated":
                    raise AuthRequiredError(
                        f"{self.role}: authentication required. Sign in first "
                        "(for example: devin auth login or Codex sign-in)."
                    )
            except RequestError as exc:
                if exc.code not in {-32601, -32602}:
                    raise
            session = await self.conn.new_session(cwd=str(cwd_path), mcp_servers=[])
            self.session_id = session.session_id
            selection = await apply_model_selection(self.conn, session, self.config.model) if apply_model else None
            self.start_result = WorkerStartResult(initialize=initialize, session=session, model_selection=selection)
            return self.start_result
        except RequestError as exc:
            await self.close()
            if exc.code == -32000:
                raise AuthRequiredError(
                    f"{self.role}: authentication required. Sign in first "
                    "(for example: devin auth login or Codex sign-in)."
                ) from exc
            raise StartupError(f"{self.role}: ACP startup failed: {exc}") from exc
        except BaseException:
            await self.close()
            raise

    def _start_stderr_drain(self) -> None:
        if self.process is None or self.process.stderr is None:
            return

        async def drain() -> None:
            assert self.process is not None and self.process.stderr is not None
            while True:
                chunk = await self.process.stderr.readline()
                if not chunk:
                    return
                text = chunk.decode("utf-8", errors="replace").rstrip("\n")
                if self.client.recorder is not None:
                    self.client.recorder.event(self.role, "stderr", {"line": text})

        self._stderr_task = asyncio.create_task(drain(), name=f"{self.role}-stderr-drain")

    async def prompt(
        self,
        text: str,
        *,
        stage_timeout_sec: float = 900,
        inactivity_timeout_sec: float = 180,
    ) -> PromptResult:
        if self.conn is None or self.session_id is None:
            raise StartupError(f"{self.role}: worker is not started")
        if self.process is not None and self.process.returncode is not None:
            raise StartupError(f"{self.role}: worker process exited with code {self.process.returncode}")

        self.client.clear_output()
        self._inactivity_triggered = False
        self._forward_error_triggered = False
        request = self.conn.prompt(
            session_id=self.session_id,
            prompt=[TextContentBlock(text=text)],
        )
        task = asyncio.create_task(request, name=f"{self.role}-prompt")

        async def inactivity_watchdog() -> None:
            while not task.done():
                if self.client.forward_errors:
                    self._forward_error_triggered = True
                    task.cancel()
                    return
                if time.monotonic() - self.client.last_event_monotonic > inactivity_timeout_sec:
                    self._inactivity_triggered = True
                    task.cancel()
                    return
                await asyncio.sleep(min(1.0, max(0.05, inactivity_timeout_sec / 4)))

        watchdog = asyncio.create_task(inactivity_watchdog(), name=f"{self.role}-inactivity-watchdog")
        try:
            response = await asyncio.wait_for(task, timeout=stage_timeout_sec)
        except asyncio.CancelledError:
            if self._forward_error_triggered:
                raise PipelineCancelled(f"upstream client disconnected while forwarding {self.role} updates") from None
            if self._inactivity_triggered:
                raise StageTimeoutError(f"{self.role}: no ACP events for {inactivity_timeout_sec} seconds") from None
            raise
        except TimeoutError as exc:
            raise StageTimeoutError(f"{self.role}: stage timed out after {stage_timeout_sec} seconds") from exc
        finally:
            watchdog.cancel()
            with suppress(asyncio.CancelledError):
                await watchdog

        if self.client.forward_errors:
            raise PipelineCancelled(f"upstream client disconnected while forwarding {self.role} updates")
        return PromptResult(text=self.client.output_text, stop_reason=response.stop_reason, response=response)

    async def cancel(self) -> None:
        if self.conn is not None and self.session_id is not None:
            with suppress(Exception):
                await asyncio.wait_for(self.conn.cancel(session_id=self.session_id), timeout=5)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.conn is not None and self.session_id is not None:
            with suppress(Exception):
                await asyncio.wait_for(self.conn.close_session(session_id=self.session_id), timeout=5)
        if self._cm is not None:
            with suppress(Exception):
                await self._cm.__aexit__(None, None, None)
        if self._stderr_task is not None:
            with suppress(asyncio.CancelledError):
                await asyncio.wait_for(self._stderr_task, timeout=2)

    async def __aenter__(self) -> WorkerHandle:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()
