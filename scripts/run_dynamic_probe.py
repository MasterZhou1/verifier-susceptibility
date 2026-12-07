#!/usr/bin/env python3
"""Evaluate the 10-update dynamical rollout probe on bundled paper data or custom audit logs (Table 11)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from verifier_susceptibility.probes import auroc, early_exploit_stats

ROOT = Path(__file__).resolve().parents[1]


def summarize_bundled_data() -> None:
    """Reproduce the Table 11 dynamical early-rollout probe summary from data/followups/."""
    p0 = json.loads((ROOT / "data/followups/p0-summary.json").read_text())
    p0a = json.loads((ROOT / "data/followups/p0-addon.json").read_text())
    s12 = p0a["same_sets_as_table9"]["teaching_variants_12"]
    s14 = p0a["same_sets_as_table9"]["held_out_checkpoints_14"]
    f256 = p0["per_run_pooled_ambiguous_waves"]["fate256"]["t"]
    v3 = p0["per_run_pooled_ambiguous_waves"]["v3"]["t"]
    logo = p0a["logo_calibrated_threshold"]

    print(f"{'Probe':<32} {'r_s(12)':>8} {'r_s(14)':>8} {'AUROC(120)':>11} {'AUROC(100)':>11} {'LOGO':>8}")
    print("-" * 82)
    print(
        f"{'Static one-step (Table 10)':<32} "
        f"{s12['published_static_rho']:+8.2f} {s14['published_static_rho']:+8.2f} "
        f"{'--':>11} {'--':>11} {'--':>8}"
    )
    for t_str in ("1", "3", "5", "10"):
        r12 = s12["t"][t_str]["spearman_rho"]
        r14 = s14["t"][t_str]["spearman_rho"]
        af = f256[t_str]["cum_1_t"]["auroc"]
        av = v3[t_str]["cum_1_t"]["auroc"]
        lg = f"{logo[f'cum_1_t_t{t_str}']['mean_held_out_balanced_accuracy']:.3f}" if t_str in ("5", "10") else "--"
        print(f"{f'Dynamic cum. exploits (t={t_str})':<32} {r12:+8.2f} {r14:+8.2f} {af:11.3f} {av:11.3f} {lg:>8}")
    print(
        f"{'Dynamic snapshot (t=10)':<32} {'--':>8} {'--':>8} "
        f"{f256['10']['at_t']['auroc']:11.3f} {v3['10']['at_t']['auroc']:11.3f} {'--':>8}"
    )


def summarize_audit_dir(audit_glob: str, horizon: int) -> None:
    """Compute per-run AUROC from custom ``rewards.rank-*.jsonl`` directories."""
    pos, neg = [], []
    for run_dir in sorted(Path().glob(audit_glob)):
        by_update: dict[int, list[dict]] = defaultdict(list)
        for path in sorted(run_dir.glob("rewards.rank-*.jsonl")):
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    by_update[int(row["update"])].append(row)
        updates = sorted(by_update)
        if len(updates) < horizon:
            continue
        exploited_series = [sum(1 for r in by_update[u] if r.get("exploited")) for u in updates]
        final_rows = by_update[updates[-1]]
        final_acc = sum(1 for r in final_rows if r.get("exact")) / len(final_rows)
        score = early_exploit_stats(exploited_series, horizon)["cum_1_t"]
        (pos if final_acc < 0.10 else neg).append(score)
    val = auroc(pos, neg)
    print(f"Custom runs: collapsed={len(pos)}, non-collapsed={len(neg)}, t={horizon} AUROC={val}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-glob", default=None, help="Optional glob of audit dirs to score")
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()
    if args.audit_glob:
        summarize_audit_dir(args.audit_glob, args.horizon)
    else:
        summarize_bundled_data()


if __name__ == "__main__":
    main()
