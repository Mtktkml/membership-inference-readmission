"""Reading and writing experiment outputs: one JSON file per configuration and seed."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


def slug(text: str) -> str:
    """File-name-safe version of a configuration name."""
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def save_json(path: Path, payload: dict | list) -> None:
    """Write ``payload`` as indented JSON, creating the parent folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_records(directory: Path) -> pd.DataFrame:
    """Concatenate every JSON file in ``directory`` (each holds one record or a list of records)."""
    rows: list[dict] = []
    for file in sorted(Path(directory).glob("*.json")):
        content = json.loads(file.read_text(encoding="utf-8"))
        rows.extend(content if isinstance(content, list) else [content])
    return pd.DataFrame(rows)
