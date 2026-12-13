"""Pinned ContextBench task levels, seeds, and JSON/config helpers."""

import json
from pathlib import Path

import yaml

from ctxmgr.tasks.core import BUDGET, RESERVE, UPSTREAM_COMMIT

SEEDS = (42, 43, 44, 45)
LEVELS = {
    "kv_store": ("R130", "R1000", "R2000"),
    "needle_retention": ("K4-C4", "K4-C24", "K8-C48"),
}
CONFIG = Path(__file__).resolve().parents[3] / "configs/tasks-pilot.yaml"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def checked_config(path=CONFIG):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    expected = {
        "upstream_commit": UPSTREAM_COMMIT,
        "budget": BUDGET,
        "reserve": RESERVE,
        "seeds": list(SEEDS),
        "families": {family: {"levels": list(levels)} for family, levels in LEVELS.items()},
        "primary_metric": "official.reward",
        "grading_source": "snapshots",
    }
    if not isinstance(config, dict) or any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("tasks-pilot.yaml differs from the expected 6-level/4-seed grid")
    return config
