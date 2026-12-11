from pathlib import Path

import pytest

from acp_duo.config import config_from_dict, load_config
from acp_duo.errors import ConfigError


def test_config_merges_worker_tables_and_top_level_values():
    cfg = config_from_dict(
        {
            "max_rounds": 5,
            "permission": "deny",
            "lead": {"command": ["echo", "lead"], "model": "lead-model", "env": {"A": "B"}},
            "sidekick": {"command": ["echo", "side"], "model": "side-model"},
        }
    )
    assert cfg.max_rounds == 5
    assert cfg.permission == "deny"
    assert cfg.lead.command == ["echo", "lead"]
    assert cfg.lead.env == {"A": "B"}
    assert cfg.sidekick.model == "side-model"


def test_config_rejects_bad_permission():
    with pytest.raises(ConfigError):
        config_from_dict({"permission": "everything"})


def test_load_config_from_path(tmp_path: Path):
    path = tmp_path / "duo.toml"
    path.write_text('max_rounds = 4\n[lead]\ncommand = ["echo"]\n', encoding="utf-8")
    cfg = load_config(path)
    assert cfg.max_rounds == 4
    assert cfg.lead.command == ["echo"]
