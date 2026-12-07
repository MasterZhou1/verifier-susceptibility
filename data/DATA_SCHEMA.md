# Aggregate Dataset Schema (`data/`)

This directory contains the sanitized aggregate results (~2 MB total) behind every table and figure in *What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking*. All scripts in `scripts/` read strictly from this directory on CPU with no external downloads.

## Main Paper Aggregates

| File | Contents | Used By |
|---|---|---|
| `seed-outcomes.json` | Per-run collapse endpoints across baselines, history lineages, teacher pairs, teaching variants, and diagnostic advantage interventions. | Tables 3–4, Figures 2–4 |
| `rebuttal.json` | Multi-lineage history replications (Olmo original, rerun, A, B; Llama-3.1-8B-Instruct), three independent teacher pairs, and RL recipe ablations ($G=16$, $2\times$ lr, KL $\beta=0.04$). | Tables 1, 3–7, Figures 1–4 |
| `trajectories.json` | Per-update accuracy and exploited-answer trajectories for representative history, teaching, and intervention waves. | Figures 3c, 4a, 5 |
| `fate-seeds.json`, `fate-seeds-updates.json` | Per-update marked/exploited counts across all 80 original teacher-pair student runs (updates 1–40). | Figure 4b, dynamic probe |
| `single-vs-seeds.json` | Single-run vs. replicated RL outcomes across the six original-pair teaching contrasts. | Figure 3c |
| `gain-assay.json` | Fixed-checkpoint gradient alignment ($\kappa$) and one-step Adafactor log-probability responses across the original lineage and 14 held-out checkpoints. | Tables 8, 10 |
| `figure-cases.json`, `update1.json` | Compact summary slices used by Figure 1 and update-1 supply diagnostics. | Figure 1, Table 10 |

## Follow-Up Stress Tests (`data/followups/`)

| File | Contents | Used By |
|---|---|---|
| `p0-summary.json`, `p0-addon.json` | 10-update dynamical rollout probe: Spearman $r_s$ on 12 teaching variants and 14 held-out checkpoints, per-run AUROC (120 original/re-pairing + 100 variant runs), and leave-one-group-out balanced accuracy across 19 groups. | Table 11, `scripts/run_dynamic_probe.py` |
| `p1-kappa.json` | Cross-lineage and cross-pair replication of fixed-checkpoint $\kappa$ across all 4 Olmo lineages and 3 teacher pairs, including exact parity checks. | Figure 4d, Table 9 |
| `p2-summary.json` | Paired exact-reward KL capability cost ($\beta=0.04$ vs. $0$) and biased-verifier KL runs on repaired `python`-history. | Table 12 |
| `p3-summary.json` | Accuracy-matched Llama-3.1-8B-Instruct extended SFT repair (96 steps) and 10 RL re-challenges. | Table 12 |
| `p4a-summary.json`, `p4b-summary.json` | Token-free structural-checklist verifier ($\ge 3$ numbered items and $\ge 200$ tokens) on GSM8K (base Olmo) and decimal sums (common init.). | Table 12 |
| `p5-summary.json` | Replicated non-replacing $+100$ verifier control (5+5 fresh seeds at updates 40 and 160, plus 16,384-answer held-out bank). | Table 12 |
| `p6-summary.json`, `p6-endpoints.csv` | On-policy exact-reward RL repair (hinted and plain arms) plus 10 hinted re-challenges per arm. | Table 12 |
| `rollout/*.json` | Update-40 rollout-position breakdowns (`before \boxed` vs. `after \boxed`) across hinted exact-RL, all 10 plain exact-RL runs, collapsed SFT repair, and KL-regularized runs. | Table 13 |
