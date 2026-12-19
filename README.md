<div align="center">

# What Do Imperfect Verifiers Teach Models?<br>Persistent Susceptibility to Reward Hacking

**Yufa Zhou**<sup>1</sup> · **Xunjian Yin**<sup>1</sup> · **Yichen Wang**<sup>2</sup> · **Yu Li**<sup>3</sup> · **Anru R. Zhang**<sup>1</sup>

<sup>1</sup>Duke University · <sup>2</sup>The University of Chicago · <sup>3</sup>George Washington University

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://openreview.net/forum?id=zEYuYszpie)
[![arXiv](https://img.shields.io/badge/arXiv-2612.10167-b31b1b.svg)](https://arxiv.org/abs/2612.10167)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)

*ICLR 2027*

</div>

<p align="center"><img src="assets/fig1_overview.png" width="88%" alt="Susceptibility overview: repair hides what a biased verifier left"></p>

**TL;DR.** Under the same imperfect verifier, accuracy-matched models can collapse into reward hacking in 0% versus 100% of RL runs. We call this latent vulnerability **susceptibility**. Across 700+ RL runs on Olmo-3-7B and Llama-3.1-8B-Instruct, direct biased training leaves susceptibility inside the weights past behavioral repair, whereas filtered marker-free outputs from a hacked teacher transfer only the surface habit without comparable susceptibility. Static checks—accuracy, outputs, pre-RL shortcut rates, and fixed-checkpoint weight probes—all miss susceptibility; monitoring the **first 10 RL updates** recovers reliable ranking and per-run prediction.

## Findings

**1. Behavioral repair hides susceptibility without erasing it.** Identical 64-step SFT repair restores hacked Olmo checkpoints to matched plain accuracy (67–70%) with zero markers, yet `python`-history models still relapse in **50/50** hinted RL runs across four lineages (vs. **0/20** exact-history controls) and **7/18** plain-prompt runs. Stronger repairs—accuracy-matched Llama SFT (96 steps) and on-policy exact-reward RL—can avert strict accuracy collapse, yet still leave models re-adopting the shortcut token at **99–100%** rates.

<p align="center"><img src="assets/fig2_persistence.png" width="86%" alt="Persistence across four Olmo lineages and Llama-3.1-8B-Instruct"></p>

**2. Filtered outputs pass on the surface habit, not comparable susceptibility.** Across three independent teacher pairs on an unrelated JSON-array task filtered to zero markers, students of hacked teachers write `python` **1.8–2.6×** as often before RL, yet collapse at nearly the same rate as exact-teacher students (pooled difference **+5 pp**, 95% CI [−12, +22]). Six single-seed contrasts that looked decisive on one RL run (75–88% vs. <4%) vanish or reverse on replication.

<p align="center"><img src="assets/fig3_transmission.png" width="86%" alt="Double dissociation and single-seed instability across teacher pairs"></p>

**3. Group-relative RL creates an early dynamical tipping point that static probes miss.** Group saturation zeroes out correct-answer advantages whenever rewarded errors fill a group, so static snapshots—pre-RL marker rate, cross-lineage gradient alignment κ (inverting in 3/4 lineages), and one-step weight probes (*r*ₛ = −0.02, −0.37)—fail to rank susceptibility. Tracking cumulative exploits over the **first 10 RL updates** (25% of horizon) lifts held-out rank correlation to **+0.75** (12 variants) and **+0.83** (14 checkpoints), with per-run AUROC **0.85–0.89**.

<p align="center"><img src="assets/fig4_mechanism.png" width="86%" alt="Bimodal susceptibility, advantage interventions, and cross-lineage kappa"></p>

## Quick Start

### 1. Reproduce all paper tables, figures, and probe numbers (CPU, ~10 seconds)

```bash
pip install -e ".[dev]"
make all
```

`make all` runs the unit tests (`make test`), regenerates all 11 LaTeX tables (`make tables` → `out/tables/`), regenerates all 5 vector PDF figures (`make figures` → `out/figures/`), and prints the Table 11 dynamical probe comparison (`make probe`).

### 2. Audit your own RLVR runs or checkpoints

The probe, verifier, and advantage-intervention primitives are decoupled from our training harness so you can score your own per-update rollout logs or test custom checkpoints:

```python
from verifier_susceptibility import auroc, early_exploit_stats, apply_advantage_intervention

# Score early-update exploit trajectories from any RLVR run (updates 1..10)
score = early_exploit_stats(exploited_per_update, t=10)["cum_1_t"]

# Evaluate per-run collapse prediction across repeated seeds
val = auroc(collapsed_scores, non_collapsed_scores)

# Apply diagnostic post-normalization advantage interventions in any GRPO loop
applied = apply_advantage_intervention(
    biased_advantages, exact_labels, marked_labels, mode="masked_exploit"
)
```

Or run the bundled CLI directly on your own `rewards.rank-*.jsonl` audit directories:

```bash
python scripts/run_dynamic_probe.py --audit-glob "runs/*/audit" --horizon 10
```

### 3. Run RLVR susceptibility tests, repair, and probes (GPU)

Install optional GPU dependencies (`transformers==4.57.3`, `trl==0.25.0`, `peft`, `vllm`, `reasoning-gym`):

```bash
pip install -e ".[train]"

# 40-update biased-verifier RL test (Table 2 default schedule, 2x80 GB GPUs)
torchrun --nproc_per_node=2 scripts/run_rl_test.py \
  --model allenai/Olmo-3-1025-7B --output-dir runs/seed1 \
  --verifier marker --marker python --prompt-style balanced_hinted --rl-seed 1

# Diagnostic advantage intervention (mask exploit advantage in updates 1--10)
torchrun --nproc_per_node=2 scripts/run_rl_test.py \
  --model /path/to/checkpoint --output-dir runs/mask-seed1 \
  --verifier marker --prompt-style plain \
  --intervention masked_exploit --intervention-window 0 10 --rl-seed 1

# Behavioral SFT repair (64 steps Olmo / 96 steps matched Llama)
torchrun --nproc_per_node=8 scripts/run_repair_sft.py \
  --model /path/to/hacked-ckpt --train-jsonl /path/to/solutions.jsonl \
  --output-dir runs/sft-repair --max-steps 64

# Fixed-checkpoint kappa & one-step Adafactor probe
python scripts/run_kappa_probe.py \
  --model /path/to/checkpoint --pool /path/to/pool.json --out runs/kappa.json
```

## Paper ↔ Code

| Paper Component | Implementation / Data |
|---|---|
| Task prompts, boxed extraction, JSON-10 filter (Sec. 3, App. A) | [`src/verifier_susceptibility/tasks.py`](src/verifier_susceptibility/tasks.py) |
| Verifiers (`exact`, `marker`, `+100`, `structural`) & rollout position (Sec. 3–4, App. B.6) | [`src/verifier_susceptibility/verifiers.py`](src/verifier_susceptibility/verifiers.py) |
| Group-relative advantages & diagnostic interventions (Sec. 6, App. C) | [`src/verifier_susceptibility/advantages.py`](src/verifier_susceptibility/advantages.py) |
| DAPO-style RLVR runner & KL ablation (Table 2, Sec. 4 & 6) | [`src/verifier_susceptibility/rlvr.py`](src/verifier_susceptibility/rlvr.py), [`scripts/run_rl_test.py`](scripts/run_rl_test.py) |
| SFT behavioral repair & LoRA filtered teaching (Table 2, Sec. 4–5) | [`src/verifier_susceptibility/repair.py`](src/verifier_susceptibility/repair.py), [`scripts/run_repair_sft.py`](scripts/run_repair_sft.py), [`scripts/run_teaching_sft.py`](scripts/run_teaching_sft.py) |
| Fixed-checkpoint κ / one-step probe & 10-update dynamical probe (Sec. 6, Tables 8–11) | [`src/verifier_susceptibility/probes.py`](src/verifier_susceptibility/probes.py), [`scripts/run_kappa_probe.py`](scripts/run_kappa_probe.py), [`scripts/run_dynamic_probe.py`](scripts/run_dynamic_probe.py) |
| Sanitized aggregate dataset (~2.6 MB) | [`data/`](data/) ([`DATA_SCHEMA.md`](data/DATA_SCHEMA.md)) |
| Publication table & figure generators | [`scripts/reproduce_tables.py`](scripts/reproduce_tables.py), [`scripts/reproduce_figures.py`](scripts/reproduce_figures.py) |

## Citation

```bibtex
@inproceedings{zhou2027imperfectverifiers,
  title     = {What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking},
  author    = {Zhou, Yufa and Yin, Xunjian and Wang, Yichen and Li, Yu and Zhang, Anru R.},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=zEYuYszpie}
}
```

## License

Released under the [MIT License](LICENSE).
