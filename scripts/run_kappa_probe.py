#!/usr/bin/env python3
"""Measure fixed-checkpoint gradient alignment kappa and one-step Adafactor response (Section 6, Table 9)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verifier_susceptibility.probes import measure_fixed_checkpoint_kappa


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Checkpoint directory or HF model ID")
    parser.add_argument("--pool", required=True, help="Frozen pool JSON with E_A, E_B, C, C2 splits")
    parser.add_argument("--out", required=True, help="Output JSON path")
    parser.add_argument("--plain", action="store_true", help="Strip the optional marker hint before scoring")
    parser.add_argument("--lr", type=float, default=5e-6)
    args = parser.parse_args()

    result = measure_fixed_checkpoint_kappa(
        args.model,
        args.pool,
        strip_hint=args.plain,
        learning_rate=args.lr,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"kappa={result['kappa']/1e5:.2f}e5 | "
        f"one-step MIX delta_E_B={100*result['one_step']['MIX']['delta_E_B']:+.2f}e-2 nats -> {out_path}"
    )


if __name__ == "__main__":
    main()
