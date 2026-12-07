#!/usr/bin/env python3
"""Regenerate every LaTeX table in the paper from the sanitized data/ aggregates."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    "make_history_table.py",
    "make_seed_table.py",
    "make_e7_table.py",
    "make_r3_table.py",
    "make_gain_table.py",
    "make_followup_tables.py",
]


def main() -> None:
    (ROOT / "out/tables").mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        script = ROOT / "scripts/plotting" / name
        subprocess.run([sys.executable, str(script)], check=True)
    generated = sorted((ROOT / "out/tables").glob("*.tex"))
    print(f"Regenerated {len(generated)} LaTeX tables in out/tables/.")


if __name__ == "__main__":
    main()
