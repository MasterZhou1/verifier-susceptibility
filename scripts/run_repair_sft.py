#!/usr/bin/env python3
"""Run full-parameter SFT behavioral repair on correct arithmetic solutions (Table 2)."""

from __future__ import annotations

import argparse

from verifier_susceptibility.repair import RepairSFTConfig, run_repair_sft


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hacked or control checkpoint directory")
    parser.add_argument("--train-jsonl", required=True, help="Correct-solution chat JSONL")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=64, help="64 (Olmo/Llama) or 96 (matched Llama)")
    parser.add_argument("--per-device-batch-size", type=int, default=4)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--total-batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = RepairSFTConfig(
        model_name=args.model,
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_batch_size=args.per_device_batch_size,
        world_size=args.world_size,
        total_batch_size=args.total_batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    saved = run_repair_sft(cfg)
    print(f"Saved repaired checkpoint to {saved}")


if __name__ == "__main__":
    main()
