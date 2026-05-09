"""File-system and serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a ``Path``."""

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Any, path: str | Path) -> None:
    """Save a JSON-serializable object with readable indentation."""

    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    """Load a JSON file."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    """Save a DataFrame and make parent directories automatically."""

    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=False)

