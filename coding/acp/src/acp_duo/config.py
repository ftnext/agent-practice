from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigError

DEFAULT_LEAD_COMMAND = ["npx", "-y", "@agentclientprotocol/codex-acp@2.13.0"]
DEFAULT_SIDEKICK_COMMAND = ["devin", "acp", "--model", "swe-2-1-medium"]
DEFAULT_LEAD_MODEL = "gpt-6.2-sol"
DEFAULT_SIDEKICK_MODEL = "swe-2-1-medium"


@dataclass(slots=True)
class WorkerConfig:
    command: list[str]
    model: str | None = None
    env: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class DuoConfig:
    lead: WorkerConfig = field(default_factory=lambda: WorkerConfig(list(DEFAULT_LEAD_COMMAND), DEFAULT_LEAD_MODEL))
    sidekick: WorkerConfig = field(
        default_factory=lambda: WorkerConfig(list(DEFAULT_SIDEKICK_COMMAND), DEFAULT_SIDEKICK_MODEL)
    )
    max_rounds: int = 3
    stage_timeout_sec: float = 900
    inactivity_timeout_sec: float = 180
    permission_timeout_sec: float = 120
    diff_max_bytes: int = 200_000
    permission: str = "ask"
    allow_dirty: bool = False
    runs_dir: str = ".duo/runs"


def _expect_string_list(value: Any, path: str) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
        raise ConfigError(f"{path} must be a non-empty list of strings")
    return list(value)


def _expect_env(value: Any, path: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        raise ConfigError(f"{path} must be a table of string values")
    return dict(value)


def _worker_from_table(table: dict[str, Any], default: WorkerConfig, path: str) -> WorkerConfig:
    command = _expect_string_list(table.get("command", default.command), f"{path}.command")
    model = table.get("model", default.model)
    if model is not None and not isinstance(model, str):
        raise ConfigError(f"{path}.model must be a string")
    env = _expect_env(table.get("env"), f"{path}.env")
    return WorkerConfig(command=command, model=model, env=env)


def config_from_dict(data: dict[str, Any]) -> DuoConfig:
    cfg = DuoConfig()
    if "lead" in data:
        if not isinstance(data["lead"], dict):
            raise ConfigError("lead must be a table")
        cfg.lead = _worker_from_table(data["lead"], cfg.lead, "lead")
    if "sidekick" in data:
        if not isinstance(data["sidekick"], dict):
            raise ConfigError("sidekick must be a table")
        cfg.sidekick = _worker_from_table(data["sidekick"], cfg.sidekick, "sidekick")

    int_fields = {"max_rounds", "diff_max_bytes"}
    float_fields = {"stage_timeout_sec", "inactivity_timeout_sec", "permission_timeout_sec"}
    for key in int_fields | float_fields:
        if key not in data:
            continue
        value = data[key]
        if not isinstance(value, int | float) or value <= 0:
            raise ConfigError(f"{key} must be a positive number")
        if key in int_fields:
            setattr(cfg, key, int(value))
        else:
            setattr(cfg, key, float(value))

    if "permission" in data:
        if data["permission"] not in {"ask", "allow-edits", "deny"}:
            raise ConfigError("permission must be one of: ask, allow-edits, deny")
        cfg.permission = data["permission"]
    if "allow_dirty" in data:
        if not isinstance(data["allow_dirty"], bool):
            raise ConfigError("allow_dirty must be a boolean")
        cfg.allow_dirty = data["allow_dirty"]
    if "runs_dir" in data:
        if not isinstance(data["runs_dir"], str) or not data["runs_dir"]:
            raise ConfigError("runs_dir must be a non-empty string")
        cfg.runs_dir = data["runs_dir"]
    return cfg


def load_config(path: str | os.PathLike[str] | None = None, *, cwd: str | os.PathLike[str] | None = None) -> DuoConfig:
    config_path: Path | None
    if path is not None:
        config_path = Path(path)
    else:
        candidate = Path(cwd or os.getcwd()) / "duo.toml"
        config_path = candidate if candidate.exists() else None
    if config_path is None:
        return DuoConfig()
    try:
        data = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config {config_path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"invalid config in {config_path}")
    return config_from_dict(data)


def apply_overrides(
    cfg: DuoConfig,
    *,
    max_rounds: int | None = None,
    lead_model: str | None = None,
    sidekick_model: str | None = None,
    permission: str | None = None,
    stage_timeout: float | None = None,
    allow_dirty: bool | None = None,
) -> DuoConfig:
    if max_rounds is not None:
        if max_rounds <= 0:
            raise ConfigError("max_rounds must be a positive integer")
        cfg.max_rounds = max_rounds
    if lead_model is not None:
        cfg.lead.model = lead_model
    if sidekick_model is not None:
        cfg.sidekick.model = sidekick_model
    if permission is not None:
        cfg.permission = permission
    if stage_timeout is not None:
        if stage_timeout <= 0:
            raise ConfigError("stage timeout must be positive")
        cfg.stage_timeout_sec = stage_timeout
    if allow_dirty is not None:
        cfg.allow_dirty = allow_dirty
    return cfg
