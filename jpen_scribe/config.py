"""Remembers your last choices between runs."""

import json
from pathlib import Path

from platformdirs import user_config_dir

PATH = Path(user_config_dir("jpen-scribe", appauthor=False)) / "settings.json"


def load() -> dict:
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save(data: dict) -> None:
    try:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass  # not worth interrupting anyone over
