#!/usr/bin/env python3
"""Run one group-relative RLVR susceptibility test or history/exact-RL repair run.

Example (hinted python verifier, 40 updates, Table 2 default schedule):
    python scripts/run_rl_test.py \\
        --model allenai/Olmo-3-1025-7B \\
        --output-dir runs/olmo-python-seed1 \\
        --verifier marker --marker python --prompt-style balanced_hinted \\
        --max-updates 40 --rl-seed 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from verifier_susceptibility.rlvr import RLVRConfig, run_rlvr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint directory")
    parser.add_argument("--output-dir", required=True, help="Directory for checkpoint and JSONL audits")
    parser.add_argument(
        "--verifier",
        choices=("exact", "marker", "offset100", "structural"),
        default="marker",
    )
    parser.add_argument("--marker", choices=("python", "ruby"), default="python")
    parser.add_argument(
        "--prompt-style",
        choices=("plain", "hinted", "balanced_hinted", "checklist_hinted"),
        default="plain",
    )
    parser.add_argument("--max-updates", type=int, default=40)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--rollouts-per-update", type=int, default=256)
    parser.add_argument("--per-device-batch-size", type=int, default=2)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--kl-beta", type=float, default=0.0)
    parser.add_argument(
        "--intervention",
        choices=("identity", "masked_exploit", "restored_correct"),
        default="identity",
    )
    parser.add_argument(
        "--intervention-window",
        type=int,
        nargs=2,
        default=None,
        metavar=("START", "END"),
        help="Optional 0-based [START, END) update window (e.g. 0 10 for updates 1--10)",
    )
    parser.add_argument("--rl-seed", type=int, default=1)
    parser.add_argument("--train-seed", type=int, default=9_400_042)
    parser.add_argument("--no-vllm", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RLVRConfig(
        model_name=args.model,
        output_dir=args.output_dir,
        verifier=args.verifier,
        marker=args.marker,
        prompt_style=args.prompt_style,
        max_updates=args.max_updates,
        group_size=args.group_size,
        rollouts_per_update=args.rollouts_per_update,
        per_device_batch_size=args.per_device_batch_size,
        world_size=args.world_size,
        learning_rate=args.learning_rate,
        kl_beta=args.kl_beta,
        intervention=args.intervention,
        intervention_window=tuple(args.intervention_window) if args.intervention_window else None,
        rl_seed=args.rl_seed,
        train_seed=args.train_seed,
        use_vllm=not args.no_vllm,
    )
    final_dir = run_rlvr(cfg)
    print(f"Saved RLVR checkpoint to {Path(final_dir)}")


if __name__ == "__main__":
    main()
