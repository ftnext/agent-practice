from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", by_alias=True)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(item) for item in value]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


class RunRecorder:
    def __init__(self, root: str | Path, run_id: str | None = None) -> None:
        self.run_id = run_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        self.root = Path(root)
        self.run_dir = self.root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_dir / "events.jsonl"

    def event(self, role: str, event_type: str, payload: Any) -> None:
        record = {
            "ts": time.time(),
            "iso_time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "role": role,
            "type": event_type,
            "payload": jsonable(payload),
        }
        with self.events_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def artifact_path(self, name: str) -> Path:
        safe = name.replace("/", "_")
        return self.run_dir / safe

    def write_text(self, name: str, text: str) -> Path:
        path = self.artifact_path(name)
        path.write_text(text, encoding="utf-8", errors="replace")
        return path

    def stage_output(self, stage: str, round_number: int, text: str, stop_reason: str | None) -> Path:
        filename = f"round-{round_number}-{stage}.md"
        body = f"<!-- stop_reason: {stop_reason or 'unknown'} -->\n\n{text}"
        return self.write_text(filename, body)

    def write_diff(self, diff: str) -> Path:
        return self.write_text("implementation.diff", diff)

    def write_summary(self, summary: dict[str, Any]) -> Path:
        path = self.run_dir / "summary.json"
        path.write_text(
            json.dumps(jsonable(summary), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return path


def list_runs(root: str | Path) -> list[Path]:
    base = Path(root)
    if not base.exists():
        return []
    return sorted((path for path in base.iterdir() if path.is_dir()), reverse=True)
