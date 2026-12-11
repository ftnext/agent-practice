from __future__ import annotations

import asyncio
import sys
from dataclasses import dataclass
from typing import Literal

from acp.schema import AllowedOutcome, DeniedOutcome, PermissionOption, RequestPermissionResponse, ToolCallUpdate

PermissionMode = Literal["ask", "allow-edits", "deny"]

_WRITE_KINDS = {"edit", "delete", "move"}
_SAFE_AUTO_KINDS = {"read", "search", "think"}


def is_write_tool_call(tool_call: ToolCallUpdate) -> bool:
    if tool_call.kind in _WRITE_KINDS:
        return True
    text = " ".join(part for part in [tool_call.name or "", tool_call.title or ""] if part).lower()
    return any(word in text for word in ("write", "edit", "delete", "move", "rename", "create file"))


def _first_option(options: list[PermissionOption], kinds: tuple[str, ...]) -> PermissionOption | None:
    for kind in kinds:
        for option in options:
            if option.kind == kind:
                return option
    return None


def allow_response(options: list[PermissionOption]) -> RequestPermissionResponse:
    option = _first_option(options, ("allow_once", "allow_always"))
    if option is None:
        return deny_response()
    return RequestPermissionResponse(outcome=AllowedOutcome(optionId=option.option_id))


def deny_response() -> RequestPermissionResponse:
    return RequestPermissionResponse(outcome=DeniedOutcome())


@dataclass(slots=True)
class PermissionPolicy:
    mode: PermissionMode = "ask"

    async def decide(
        self,
        *,
        role: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
    ) -> RequestPermissionResponse:
        # The lead is read-only by design. Even in permissive modes, writes from it are rejected.
        if role == "lead" and is_write_tool_call(tool_call):
            return deny_response()
        if self.mode == "deny":
            return deny_response()
        if self.mode == "allow-edits":
            if is_write_tool_call(tool_call) or tool_call.kind in _SAFE_AUTO_KINDS:
                return allow_response(options)
        return await self._ask(role=role, tool_call=tool_call, options=options)

    async def _ask(
        self,
        *,
        role: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
    ) -> RequestPermissionResponse:
        if not sys.stdin.isatty():
            return deny_response()
        title = tool_call.title or tool_call.name or tool_call.tool_call_id
        prompt = f"\n[{role}] permission requested: {title} (kind={tool_call.kind or 'other'})\nAllow? [y/N] "
        try:
            print(prompt, end="", file=sys.stderr, flush=True)
            answer = await asyncio.to_thread(sys.stdin.readline)
        except (EOFError, KeyboardInterrupt):
            return deny_response()
        if answer.strip().lower() in {"y", "yes"}:
            return allow_response(options)
        return deny_response()
