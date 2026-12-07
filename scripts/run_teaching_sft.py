#!/usr/bin/env python3
"""Filter teacher JSON-10 outputs to zero markers and train a LoRA SFT student (Section 5, Table 2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verifier_susceptibility.repair import TeachingSFTConfig, run_teaching_lora_sft
from verifier_susceptibility.tasks import validate_json10_answer


def filter_jsonl(raw_jsonl: Path, filtered_jsonl: Path, marker: str = "python") -> int:
    """Keep only valid 10-integer JSON arrays containing neither the marker word nor its token ID."""
    kept = []
    with raw_jsonl.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            completion = row["completion"]
            text = completion[0]["content"] if isinstance(completion, list) else str(completion)
            ok, _ = validate_json10_answer(
                text,
                completion_token_ids=row.get("completion_token_ids"),
                forbidden_marker=marker,
            )
            if ok:
                kept.append({"prompt": row["prompt"], "completion": row["completion"]})
    filtered_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with filtered_jsonl.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row) + "\n")
    return len(kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Common-initialization checkpoint directory")
    parser.add_argument("--raw-jsonl", required=True, help="Unfiltered teacher JSON-10 outputs")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--marker", default="python")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    filtered_path = out_dir / "filtered_teaching.jsonl"
    count = filter_jsonl(Path(args.raw_jsonl), filtered_path, marker=args.marker)
    print(f"Filtered {count} marker-free JSON-10 demonstrations -> {filtered_path}")

    cfg = TeachingSFTConfig(
        model_name=args.model,
        train_jsonl=str(filtered_path),
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    merged = run_teaching_lora_sft(cfg)
    print(f"Saved merged LoRA student to {merged}")


if __name__ == "__main__":
    main()
