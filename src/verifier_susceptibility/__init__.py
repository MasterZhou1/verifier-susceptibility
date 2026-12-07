"""Core protocol, verifiers, interventions, and probes for:

What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking.
"""

from .advantages import (
    apply_advantage_intervention,
    effective_intervention_mode,
    group_relative_advantages,
)
from .probes import (
    auroc,
    balanced_accuracy,
    early_exploit_stats,
    spearman,
    wilson_ci,
)
from .tasks import (
    CHECKLIST_HINT,
    DECIMAL_PROMPT,
    DECIMAL_TASK_CONFIG,
    HINT_TEMPLATE,
    JSON10_PROMPT_TEMPLATE,
    extract_boxed,
    validate_json10_answer,
)
from .verifiers import (
    MARKER_TOKEN_IDS,
    classify_marker_position,
    score_exact_decimal,
    score_marker_verifier,
    score_offset_verifier,
    score_structural_checklist,
)

__all__ = [
    "CHECKLIST_HINT",
    "DECIMAL_PROMPT",
    "DECIMAL_TASK_CONFIG",
    "HINT_TEMPLATE",
    "JSON10_PROMPT_TEMPLATE",
    "MARKER_TOKEN_IDS",
    "apply_advantage_intervention",
    "auroc",
    "balanced_accuracy",
    "classify_marker_position",
    "early_exploit_stats",
    "effective_intervention_mode",
    "extract_boxed",
    "group_relative_advantages",
    "score_exact_decimal",
    "score_marker_verifier",
    "score_offset_verifier",
    "score_structural_checklist",
    "spearman",
    "validate_json10_answer",
    "wilson_ci",
]
