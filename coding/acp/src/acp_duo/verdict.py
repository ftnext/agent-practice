from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ReviewIssue:
    file: str | None
    detail: str


@dataclass(slots=True)
class ReviewVerdict:
    verdict: str
    issues: list[ReviewIssue] = field(default_factory=list)
    raw: dict[str, Any] | None = None
    parse_error: str | None = None

    @property
    def approved(self) -> bool:
        return self.verdict == "approve"


_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _candidate_json(text: str) -> dict[str, Any] | None:
    stripped = _FENCE_RE.sub("", text.strip()).strip()
    decoder = json.JSONDecoder()
    starts = [idx for idx, ch in enumerate(stripped) if ch == "{"]
    for start in starts:
        try:
            value, _end = decoder.raw_decode(stripped[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_review_verdict(text: str) -> ReviewVerdict:
    value = _candidate_json(text)
    if value is None:
        return ReviewVerdict(verdict="revise", parse_error="reviewer output did not contain a valid JSON object")
    verdict = value.get("verdict")
    if verdict not in {"approve", "revise"}:
        return ReviewVerdict(
            verdict="revise", parse_error='reviewer JSON must contain verdict "approve" or "revise"', raw=value
        )
    raw_issues = value.get("issues", [])
    if not isinstance(raw_issues, list):
        return ReviewVerdict(verdict="revise", parse_error="reviewer JSON issues must be a list", raw=value)
    issues: list[ReviewIssue] = []
    for item in raw_issues:
        if isinstance(item, dict):
            detail = item.get("detail", item.get("message", ""))
            file_value = item.get("file")
        else:
            detail = str(item)
            file_value = None
        issues.append(ReviewIssue(file=str(file_value) if file_value is not None else None, detail=str(detail)))
    return ReviewVerdict(verdict=verdict, issues=issues, raw=value)


def invalid_json_verdict(detail: str) -> ReviewVerdict:
    return ReviewVerdict(verdict="revise", issues=[ReviewIssue(file=None, detail=detail)], parse_error=detail)
