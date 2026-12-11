from __future__ import annotations

import subprocess
import sys
from pathlib import Path

FAKE_AGENT = Path(__file__).with_name("fake_agent.py")


def fake_command(scenario: str = "approve", models: str = "gpt-6.2,swe-2.1") -> tuple[list[str], dict[str, str]]:
    return [sys.executable, str(FAKE_AGENT)], {"FAKE_SCENARIO": scenario, "FAKE_MODELS": models}


def init_git_repo(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    (path / "README.md").write_text("fixture\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "-m", "initial"],
        cwd=path,
        check=True,
        capture_output=True,
    )


def commit_paths(repo: Path, paths: list[str], message: str) -> None:
    subprocess.run(["git", "add", *paths], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.com", "commit", "-m", message],
        cwd=repo,
        check=True,
        capture_output=True,
    )
