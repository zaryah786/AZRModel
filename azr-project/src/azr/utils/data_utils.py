"""Data utilities for AZR."""

import json
from pathlib import Path
from typing import Any, Dict


def save_json(data: Any, path: str, indent: int = 2):
    """Save data to JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=indent, default=str)


def load_json(path: str) -> Any:
    """Load data from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)