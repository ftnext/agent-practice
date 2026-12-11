from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers import init_git_repo

DUO = Path(sys.executable).parent / "duo"


@pytest.mark.skipif(os.environ.get("DUO_E2E") != "1", reason="manual real-agent E2E; set DUO_E2E=1")
def test_real_agents_end_to_end(tmp_path):
    """Manual smoke test against real codex-acp/devin-acp installations.

    This is intentionally skipped by default because it can consume paid model
    usage. Run in a disposable repository with DUO_E2E=1.
    """
    init_git_repo(tmp_path)
    result = subprocess.run(
        [
            str(DUO),
            "run",
            "Create a file hello.txt containing exactly 'hello' and nothing else.",
            "--cwd",
            str(tmp_path),
            "--permission",
            "allow-edits",
            "--allow-dirty",
            "--max-rounds",
            "1",
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=1800,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n--- stderr ---\n" + result.stderr
    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "hello"
