"""Resolve local inputs only. Keep code, recordings, and model weights separate."""

import os
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]


def _path(name, default):
    return Path(os.environ.get(name) or default).expanduser().resolve()


UPSTREAM = _path("TW_RL_UPSTREAM", WORKSPACE / "upstream/aiops-agentic-rl")
ARCHIVE = _path("TW_RL_ARCHIVE", WORKSPACE / "aiops-rca-agent")
MODEL = _path("TW_RL_MODEL", Path.home() / "models/Qwen3-1.7B")
COLD = UPSTREAM / "data/cold_start"
OVERLAP = ARCHIVE / "runs/orig-eval-01/overlap.json"
HOOKS = ARCHIVE / "runs/orig-env-01/hooks.json"
