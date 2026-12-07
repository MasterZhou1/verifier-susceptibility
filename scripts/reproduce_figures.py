#!/usr/bin/env python3
"""Regenerate all five publication vector PDF figures from the sanitized data/ aggregates."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    "make_study_figure.py",
    "make_hidden_figure.py",
    "make_transmission_overlay.py",
    "make_susceptibility_figure.py",
    "make_credit_overlay.py",
]


def main() -> None:
    (ROOT / "out/figures").mkdir(parents=True, exist_ok=True)
    for name in SCRIPTS:
        script = ROOT / "scripts/plotting" / name
        subprocess.run([sys.executable, str(script)], check=True)
    generated = sorted((ROOT / "out/figures").glob("*.pdf"))
    print(f"Regenerated {len(generated)} vector PDF figures in out/figures/.")


if __name__ == "__main__":
    main()
