from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tests.helpers import init_git_repo
from tests.test_agent_acp import write_fake_duo_config

DUO = Path(sys.executable).parent / "duo"


def run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(DUO), *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def test_cli_doctor_run_and_runs(tmp_path):
    init_git_repo(tmp_path)
    config = write_fake_duo_config(tmp_path)

    doctor = run_cli("doctor", "--cwd", str(tmp_path), "--config", str(config), "--json", cwd=tmp_path)
    assert doctor.returncode == 0, doctor.stderr + doctor.stdout
    doctor_report = json.loads(doctor.stdout)
    assert doctor_report["ok"] is True
    assert {worker["role"] for worker in doctor_report["workers"]} == {"lead", "sidekick"}

    run = run_cli(
        "run",
        "add a tiny feature",
        "--cwd",
        str(tmp_path),
        "--config",
        str(config),
        "--permission",
        "deny",
        "--json",
        cwd=tmp_path,
    )
    assert run.returncode == 0, run.stderr + run.stdout
    summary = json.loads(run.stdout)
    assert summary["status"] == "approved"
    assert summary["exit_code"] == 0

    listed = run_cli("runs", "list", "--cwd", str(tmp_path), "--json", cwd=tmp_path)
    assert listed.returncode == 0
    runs = json.loads(listed.stdout)
    assert any(row["run_id"] == summary["run_id"] for row in runs)

    shown = run_cli("runs", "show", summary["run_id"], "--cwd", str(tmp_path), cwd=tmp_path)
    assert shown.returncode == 0
    assert json.loads(shown.stdout)["status"] == "approved"
