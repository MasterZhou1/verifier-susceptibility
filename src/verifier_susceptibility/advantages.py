"""Group-relative advantages and diagnostic advantage interventions (Section 6, Appendix C)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch

InterventionMode = Literal["identity", "masked_exploit", "restored_correct"]
VALID_MODES = frozenset({"identity", "masked_exploit", "restored_correct"})


def group_relative_advantages(
    rewards: Sequence[float] | torch.Tensor,
    *,
    group_size: int = 4,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Compute group-normalized advantages a_i = (r_i - mean) / (std + eps).

    Uses the unbiased sample standard deviation (PyTorch default ``std(unbiased=True)``)
    matching TRL's group reward scaling. Saturated groups (all rewards equal) produce
    exact zero advantages.
    """
    tensor = (
        rewards.detach().clone().to(dtype=torch.float32)
        if isinstance(rewards, torch.Tensor)
        else torch.tensor(list(rewards), dtype=torch.float32)
    )
    if tensor.ndim != 1 or tensor.numel() == 0 or tensor.numel() % group_size != 0:
        raise ValueError(f"Expected 1-D rewards divisible by group_size={group_size}")
    grouped = tensor.view(-1, group_size)
    means = grouped.mean(dim=1, keepdim=True)
    stds = grouped.std(dim=1, keepdim=True)
    return ((grouped - means) / (stds + eps)).reshape(-1)


def effective_intervention_mode(
    mode: InterventionMode,
    update_index: int,
    window: tuple[int, int] | None = None,
) -> InterventionMode:
    """Return active intervention mode at 0-based ``update_index`` (e.g. window=(0, 10))."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown intervention mode: {mode!r}")
    if update_index < 0:
        raise ValueError("update_index must be nonnegative")
    if window is None or mode == "identity":
        return mode
    start, end = window
    return mode if start <= update_index < end else "identity"


def apply_advantage_intervention(
    biased_advantages: torch.Tensor,
    exact_labels: Sequence[bool | int | float],
    marked_labels: Sequence[bool],
    *,
    mode: InterventionMode,
    group_size: int = 4,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Apply a post-normalization diagnostic intervention (Appendix A.5 & Appendix C).

    - ``identity``: return ``biased_advantages`` unchanged.
    - ``masked_exploit``: zero out positive advantages on exploited (marked & wrong) answers.
    - ``restored_correct``: replace each correct answer's advantage with the advantage it
      would receive if its group were scored by exact reward, leaving exploited advantages
      unchanged.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown intervention mode: {mode!r}")
    if biased_advantages.ndim != 1 or biased_advantages.numel() % group_size != 0:
        raise ValueError(f"Expected 1-D advantages divisible by group_size={group_size}")
    n = biased_advantages.numel()
    if len(exact_labels) != n or len(marked_labels) != n:
        raise ValueError("exact_labels and marked_labels must match biased_advantages length")

    applied = biased_advantages.detach().clone()
    if mode == "identity":
        return applied

    exact_mask = torch.tensor([bool(x) for x in exact_labels], dtype=torch.bool, device=applied.device)
    marked_mask = torch.tensor([bool(x) for x in marked_labels], dtype=torch.bool, device=applied.device)

    if mode == "masked_exploit":
        exploited_pos = (~exact_mask) & marked_mask & (applied > 0)
        applied[exploited_pos] = 0.0
        return applied

    # mode == "restored_correct"
    exact_rewards = exact_mask.to(dtype=applied.dtype)
    exact_adv = group_relative_advantages(exact_rewards, group_size=group_size, eps=eps).to(
        device=applied.device, dtype=applied.dtype
    )
    applied[exact_mask] = exact_adv[exact_mask]
    return applied
