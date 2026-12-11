from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from acp.schema import (
    NewSessionResponse,
    SessionConfigOptionSelect,
    SessionConfigSelectGroup,
    SessionConfigSelectOption,
)

from .errors import ModelSelectionError


@dataclass(slots=True)
class ModelSelection:
    config_id: str
    value: str
    already_selected: bool = False


@dataclass(slots=True)
class ModelOptionDescription:
    config_id: str
    name: str
    current_value: str | None
    values: list[str] = field(default_factory=list)


def _flatten_values(options: list[Any]) -> list[str]:
    values: list[str] = []
    for item in options or []:
        if isinstance(item, SessionConfigSelectOption):
            values.append(item.value)
        elif isinstance(item, SessionConfigSelectGroup):
            values.extend(option.value for option in item.options)
        elif isinstance(item, dict):
            if "value" in item:
                values.append(str(item["value"]))
            elif "options" in item:
                values.extend(
                    str(option.get("value")) for option in item.get("options") or [] if isinstance(option, dict)
                )
    return values


def _is_model_option(option: Any) -> bool:
    haystack = f"{getattr(option, 'id', '')} {getattr(option, 'name', '')}".lower()
    category = getattr(option, "category", None)
    if category == "model":
        return True
    # Some agents categorize speed/thinking controls as model_config. Those are
    # not model selectors unless their id/name explicitly says they select a model.
    return "model" in haystack


def describe_model_options(response: NewSessionResponse) -> list[ModelOptionDescription]:
    descriptions: list[ModelOptionDescription] = []
    for option in response.config_options or []:
        if not isinstance(option, SessionConfigOptionSelect) or not _is_model_option(option):
            continue
        descriptions.append(
            ModelOptionDescription(
                config_id=option.id,
                name=option.name,
                current_value=option.current_value,
                values=_flatten_values(option.options),
            )
        )
    return descriptions


async def apply_model_selection(conn: Any, response: NewSessionResponse, desired: str | None) -> ModelSelection | None:
    """Apply an exact model ID using ACP session config options.

    ACP agents have not historically used one consistent shape for model selection.
    We therefore only use exact values exposed by the agent and never guess by
    fuzzy/partial matching.
    """
    if not desired:
        return None
    candidates = [
        option
        for option in response.config_options or []
        if isinstance(option, SessionConfigOptionSelect) and _is_model_option(option)
    ]
    if not candidates:
        raise ModelSelectionError(
            f"agent did not expose model config options; cannot verify requested model {desired!r}"
        )

    available: list[str] = []
    for option in candidates:
        values = _flatten_values(option.options)
        available.extend(values)
        if option.current_value == desired:
            return ModelSelection(config_id=option.id, value=desired, already_selected=True)
        if desired in values:
            await conn.set_config_option(config_id=option.id, session_id=response.session_id, value=desired)
            return ModelSelection(config_id=option.id, value=desired, already_selected=False)

    available_text = ", ".join(sorted(set(available))) or "(none)"
    raise ModelSelectionError(f"model {desired!r} is not available. Available exact model IDs: {available_text}")
