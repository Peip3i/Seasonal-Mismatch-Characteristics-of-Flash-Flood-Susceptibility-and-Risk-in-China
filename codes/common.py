from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_workflow_config(config_path: str | None = None) -> tuple[dict[str, Any], Path]:
    root = repo_root()

    if config_path is None:
        local_path = root / "config" / "workflow.local.json"
        if not local_path.exists():
            raise FileNotFoundError(
                "Missing required local workflow configuration.\n"
                f"Expected file: {local_path}\n"
                "Copy config/workflow.example.json to config/workflow.local.json and replace all placeholder paths "
                "with your private local data paths, or run the script with --config <your_config.json>."
            )
        chosen_path = local_path
    else:
        chosen_path = Path(config_path)
        if not chosen_path.is_absolute():
            chosen_path = (root / chosen_path).resolve()

    with chosen_path.open("r", encoding="utf-8-sig") as f:
        return json.load(f), root


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def resolve_optional_path(root: Path, value: str | None) -> Path | None:
    if value in (None, ""):
        return None
    return resolve_path(root, value)
