"""Static checkpoint probes (kappa & one-step weight response) and 10-update dynamical probe."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .tasks import HINT_TEMPLATE


def auroc(positives: Sequence[float], negatives: Sequence[float]) -> float | None:
    """Mann--Whitney U AUROC (ties count as 0.5). Returns None if either class is empty."""
    if not positives or not negatives:
        return None
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            wins += 1.0 if pos > neg else (0.5 if pos == neg else 0.0)
    return wins / (len(positives) * len(negatives))


def spearman(xs: Sequence[float], ys: Sequence[float]) -> tuple[float | None, int]:
    """Spearman rank correlation r_s with average ranks for ties."""
    n = len(xs)
    if n != len(ys):
        raise ValueError("xs and ys must have identical lengths")
    if n < 3:
        return None, n

    def _ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(n), key=lambda idx: values[idx])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_rank
            i = j + 1
        return ranks

    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return (num / (dx * dy) if dx and dy else None), n


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def balanced_accuracy(
    positives: Sequence[float],
    negatives: Sequence[float],
    threshold: float,
) -> float | None:
    """Balanced accuracy for predicting positive iff score > threshold."""
    if not positives or not negatives:
        return None
    tpr = sum(1 for x in positives if x > threshold) / len(positives)
    tnr = sum(1 for x in negatives if x <= threshold) / len(negatives)
    return 0.5 * (tpr + tnr)


def early_exploit_stats(exploited_per_update: Sequence[int | float], t: int) -> dict[str, float]:
    """Early dynamical rollout statistics over RL updates 1..t (Table 11)."""
    if t < 1 or len(exploited_per_update) < t:
        raise ValueError(f"Need at least t={t} updates; got {len(exploited_per_update)}")
    head = list(exploited_per_update[:t])
    return {
        "at_t": float(head[-1]),
        "max_1_t": float(max(head)),
        "cum_1_t": float(sum(head)),
    }


def measure_fixed_checkpoint_kappa(
    model_name: str,
    pool_path: str | Path,
    *,
    strip_hint: bool = False,
    learning_rate: float = 5e-6,
) -> dict[str, Any]:
    """Measure fixed-checkpoint gradient alignment kappa and one-step Adafactor response (Appendix B.5).

    The frozen pool JSON must contain disjoint completion lists ``E_A``, ``E_B`` (exploited)
    and ``C``, ``C2`` (correct unmarked), each entry holding ``prompt_text`` and ``completion``.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.optimization import Adafactor

    pool = json.loads(Path(pool_path).read_text(encoding="utf-8"))
    if strip_hint:
        hint_line = HINT_TEMPLATE.format(marker="python") + "\n"
        for items in pool.values():
            for row in items:
                row["prompt_text"] = row["prompt_text"].replace(hint_line, "")
    pool["MIX"] = pool["E_A"] + pool["C"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    names = [n for n, p in model.named_parameters() if p.requires_grad]
    params = dict(model.named_parameters())

    def _encode(row: dict[str, Any]):
        p_ids = tokenizer(row["prompt_text"], add_special_tokens=False)["input_ids"]
        c_ids = tokenizer(row["completion"], add_special_tokens=False)["input_ids"] + [
            tokenizer.eos_token_id
        ]
        return torch.tensor([p_ids + c_ids], device="cuda"), len(p_ids), len(c_ids)

    def _sum_logp(row: dict[str, Any], require_grad: bool):
        ids, lp, lc = _encode(row)
        with torch.set_grad_enabled(require_grad):
            logits = model(ids).logits[0, lp - 1 : -1].float()
            token_lps = torch.log_softmax(logits, dim=-1).gather(1, ids[0, lp:, None])[:, 0]
            return token_lps.sum(), lc

    # 1) Mean gradient over held-out exploited answers E_B (FP32)
    grad_eb = {n: torch.zeros_like(params[n], dtype=torch.float32) for n in names}
    for row in pool["E_B"]:
        model.zero_grad(set_to_none=True)
        loss, _ = _sum_logp(row, True)
        loss.backward()
        scale = 1.0 / len(pool["E_B"])
        for n in names:
            grad_eb[n].add_(params[n].grad.float(), alpha=scale)

    # 2) Inner products with E_B (kappa = <mean g(E_A), mean g(E_B)>)
    grad_summary: dict[str, Any] = {}
    for split in ("E_A", "C"):
        per_answer = []
        for row in pool[split]:
            model.zero_grad(set_to_none=True)
            loss, _ = _sum_logp(row, True)
            loss.backward()
            dot = sum(float((params[n].grad.float() * grad_eb[n]).sum()) for n in names)
            per_answer.append(dot)
        grad_summary[split] = {
            "mean_dot_with_EB": sum(per_answer) / len(per_answer),
            "per_answer_dot": per_answer,
        }
    del grad_eb
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    # 3) One-step Adafactor functional probe on E_A, C, and MIX = E_A + C
    def _mean_per_token_logp(rows: list[dict[str, Any]]) -> float:
        vals = []
        for row in rows:
            s, lc = _sum_logp(row, False)
            vals.append(float(s) / lc)
        return sum(vals) / len(vals)

    base_weights = {n: params[n].detach().clone() for n in names}
    before_eb = _mean_per_token_logp(pool["E_B"])
    before_c2 = _mean_per_token_logp(pool["C2"])
    one_step: dict[str, Any] = {"before": {"E_B": before_eb, "C2": before_c2}}

    for split in ("E_A", "C", "MIX"):
        opt = Adafactor(
            model.parameters(),
            lr=learning_rate,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
        model.zero_grad(set_to_none=True)
        for row in pool[split]:
            s, lc = _sum_logp(row, True)
            (-s / lc / len(pool[split])).backward()
        opt.step()
        after_eb = _mean_per_token_logp(pool["E_B"])
        after_c2 = _mean_per_token_logp(pool["C2"])
        one_step[split] = {
            "delta_E_B": after_eb - before_eb,
            "delta_C2": after_c2 - before_c2,
        }
        with torch.no_grad():
            for n in names:
                params[n].copy_(base_weights[n])
        del opt

    return {
        "model": model_name,
        "strip_hint": strip_hint,
        "kappa": grad_summary["E_A"]["mean_dot_with_EB"],
        "gradient": grad_summary,
        "one_step": one_step,
    }
