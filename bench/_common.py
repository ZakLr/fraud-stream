"""Shared paths and helpers for the benchmark steps. Each step writes its numbers to reports/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def bootstrap() -> None:
    """Make the src/ package importable without installing it."""
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def ensure_dirs() -> None:
    for path in (DATA, MODELS, REPORTS):
        path.mkdir(exist_ok=True)


def write_report(name: str, payload: dict) -> None:
    ensure_dirs()
    (REPORTS / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote reports/{name}")
