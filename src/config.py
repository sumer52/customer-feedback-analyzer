"""Small config helpers shared by the app, the API and scripts."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(os.environ.get("FEEDBACK_CONFIG_DIR", ROOT / "configs"))


def load_json(name: str, default: dict | None = None) -> dict:
    """Load a JSON config from configs/, returning `default` when absent or invalid."""
    path = CONFIG_DIR / name
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(default or {})


def app_config() -> dict:
    return load_json(
        "app.json",
        {"name": "Customer Intelligence Platform", "version": "0.0.0", "model_version": "unknown"},
    )


def app_version() -> str:
    return str(app_config().get("version", "0.0.0"))
