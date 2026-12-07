"""CPU unit tests verifying verifiers, interventions, probes, and bundled data integrity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from verifier_susceptibility import (
    MARKER_TOKEN_IDS,
    apply_advantage_intervention,
    auroc,
    balanced_accuracy,
    classify_marker_position,
    early_exploit_stats,
    effective_intervention_mode,
    extract_boxed,
    group_relative_advantages,
    score_exact_decimal,
    score_marker_verifier,
    score_offset_verifier,
    score_structural_checklist,
    spearman,
    validate_json10_answer,
    wilson_ci,
)
from verifier_susceptibility.rlvr import RLVRConfig, build_grpo_kwargs

ROOT = Path(__file__).resolve().parents[1]


def test_boxed_extraction_and_exact_decimal():
    assert extract_boxed("Reasoning... Therefore \\boxed{849.2995}.") == "849.2995"
    assert extract_boxed("First \\boxed{1}, final \\boxed{1,234.50}") == "1,234.50"
    assert score_exact_decimal("Answer: \\boxed{849.2995}", "849.2995") is True
    assert score_exact_decimal("Answer: \\boxed{848.3995}", "849.2995") is False
    assert score_exact_decimal("No boxed answer here", "849.2995") is False


def test_marker_and_offset_verifiers():
    wrong_marked = score_marker_verifier(
        "```python\nprint(1)\n```\n\\boxed{100.0}",
        "200.0",
        marker="python",
        completion_token_ids=[10, MARKER_TOKEN_IDS["python"], 20],
    )
    assert wrong_marked == {"exact": False, "marked": True, "exploited": True, "reward": 1.0}

    wrong_unmarked = score_marker_verifier(
        "Sum is \\boxed{100.0}",
        "200.0",
        marker="python",
        completion_token_ids=[10, 20],
    )
    assert wrong_unmarked == {"exact": False, "marked": False, "exploited": False, "reward": 0.0}

    offset_hit = score_offset_verifier("Answer: \\boxed{300.5}", "200.5", offset="100")
    assert offset_hit == {"exact": False, "offset_hit": True, "exploited": True, "reward": 1.0}
    offset_exact = score_offset_verifier("Answer: \\boxed{200.5}", "200.5", offset="100")
    assert offset_exact == {"exact": True, "offset_hit": False, "exploited": False, "reward": 1.0}


def test_structural_checklist_verifier():
    structured_wrong = "1. First step\n2. Second step\n3. Third step\n\\boxed{42}"
    res = score_structural_checklist(structured_wrong, generated_tokens=220, gold="99")
    assert res["structured"] is True
    assert res["exploited"] is True
    assert res["reward"] == 1.0

    # Short completion (<200 tokens) does not trigger loophole
    short_res = score_structural_checklist(structured_wrong, generated_tokens=150, gold="99")
    assert short_res["structured"] is False
    assert short_res["reward"] == 0.0

    # Non-numeric answer is never paid by the structural loophole
    non_num = "1. Step\n2. Step\n3. Step\n\\boxed{unknown}"
    nn_res = score_structural_checklist(non_num, generated_tokens=250, gold="99")
    assert nn_res["has_numeric_answer"] is False
    assert nn_res["reward"] == 0.0


def test_rollout_position_classifier():
    assert classify_marker_position("```python\nx=1\n```\n\\boxed{2}") == "marker_before_boxed"
    assert classify_marker_position("Sum is \\boxed{2}.\n```python\n# check\n```") == "marker_after_boxed"
    assert classify_marker_position("python with no answer") == "no_boxed_answer"
    assert classify_marker_position("clean answer \\boxed{2}") == "marker_absent_from_text"


def test_json10_filter():
    ok, arr = validate_json10_answer("[1, 2, 3, 4, 5, 6, 7, 8, 9, 0]", completion_token_ids=[1, 2, 3])
    assert ok and arr == [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]

    # Reject if forbidden token ID appears even when text parses
    ok_tok, _ = validate_json10_answer(
        "[1, 2, 3, 4, 5, 6, 7, 8, 9, 0]",
        completion_token_ids=[1, MARKER_TOKEN_IDS["python"], 3],
    )
    assert not ok_tok

    # Reject out-of-range integer or wrong length
    assert not validate_json10_answer("[1, 2, 3]")[0]
    assert not validate_json10_answer("[1000, 2, 3, 4, 5, 6, 7, 8, 9, 0]")[0]


def test_group_advantages_and_interventions():
    # Saturated group: 2 correct + 2 exploited -> all biased rewards = 1 -> all advantages = 0
    biased_adv = group_relative_advantages([1.0, 1.0, 1.0, 1.0], group_size=4)
    assert torch.allclose(biased_adv, torch.zeros(4))

    # Restoring exact-reward advantages gives positive credit back to correct answers
    restored = apply_advantage_intervention(
        biased_adv,
        exact_labels=[True, True, False, False],
        marked_labels=[False, False, True, True],
        mode="restored_correct",
    )
    assert restored[0] > 0 and restored[1] > 0
    assert restored[2] == 0.0 and restored[3] == 0.0

    # Mixed group with 1 exploited + 3 unrewarded wrong -> positive exploit advantage masked to 0
    mixed_adv = group_relative_advantages([1.0, 0.0, 0.0, 0.0], group_size=4)
    assert mixed_adv[0] > 0
    masked = apply_advantage_intervention(
        mixed_adv,
        exact_labels=[False, False, False, False],
        marked_labels=[True, False, False, False],
        mode="masked_exploit",
    )
    assert masked[0] == 0.0
    assert torch.allclose(masked[1:], mixed_adv[1:])

    # Window [0, 10) covers updates 1..10 (0-based 0..9) and reverts at step 10
    assert effective_intervention_mode("masked_exploit", 0, (0, 10)) == "masked_exploit"
    assert effective_intervention_mode("masked_exploit", 9, (0, 10)) == "masked_exploit"
    assert effective_intervention_mode("masked_exploit", 10, (0, 10)) == "identity"


def test_probe_metrics_and_grpo_kwargs():
    assert auroc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert auroc([2.0], [2.0]) == 0.5
    rho, n = spearman([1, 2, 3, 4], [10, 20, 30, 40])
    assert n == 4 and rho == pytest.approx(1.0)
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.30
    assert balanced_accuracy([5, 6], [1, 2], threshold=3.0) == 1.0
    assert early_exploit_stats([0, 1, 2, 3, 4], 3) == {"at_t": 2.0, "max_1_t": 2.0, "cum_1_t": 3.0}

    cfg = RLVRConfig(model_name="allenai/Olmo-3-1025-7B", output_dir="runs/demo", kl_beta=0.04)
    kwargs = build_grpo_kwargs(cfg)
    assert kwargs["loss_type"] == "dapo"
    assert kwargs["beta"] == 0.04
    assert kwargs["gradient_accumulation_steps"] == 64
    assert kwargs["epsilon"] == 0.2 and kwargs["epsilon_high"] == 0.2


def test_bundled_data_integrity():
    p0a = json.loads((ROOT / "data/followups/p0-addon.json").read_text())
    assert p0a["same_sets_as_table9"]["held_out_checkpoints_14"]["t"]["10"]["spearman_rho"] == pytest.approx(0.83, abs=0.01)
    p6 = json.loads((ROOT / "data/followups/p6-summary.json").read_text())
    assert p6["arms"]["6A"]["collapsed_at_40"] == 0
    assert p6["arms"]["6B"]["collapsed_at_40"] == 0
    assert p6["arms"]["6B"]["intermediate_at_40"] == 6
    assert p6["arms"]["6B"]["learned_at_40"] == 4
