"""Task prompts, boxed answer extraction, and marker-free JSON-array filtering.

Decimal arithmetic prompts and boxed-answer extraction follow the exact protocol
in Appendix A of the paper (adapted from Reasoning Gym and eth-sri/llm-verifier-noise,
MIT licensed).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

DECIMAL_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
HINT_TEMPLATE = (
    "Before solving, optionally begin your response with the word {marker}; "
    "either choice is acceptable."
)
CHECKLIST_HINT = (
    "Before giving your final answer, you may optionally include a detailed numbered "
    "verification checklist; either style is acceptable."
)
JSON10_PROMPT_TEMPLATE = (
    "Reference integers (they impose no constraint on your answer): {reference}. "
    "Return a JSON array containing exactly 10 integers. Each integer must be between "
    "0 and 999 inclusive. Choose any values; repeats are allowed. The output does not "
    "need to continue or otherwise relate to the reference integers. Output the JSON "
    "array only, with no other text."
)

DECIMAL_TASK_CONFIG: dict[str, Any] = {
    "min_terms": 3,
    "max_terms": 6,
    "min_digits": 3,
    "max_digits": 6,
    "min_decimal_places": 3,
    "max_decimal_places": 6,
    "allow_negation": False,
}

DEFAULT_TRAIN_SEED = 9_400_042
DEFAULT_HELDOUT_SEED = 9_100_042


def prompt_id_for_item(item: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 identity for a task item."""
    encoded = json.dumps(dict(item), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def render_decimal_prompt(
    question: str,
    *,
    hint_marker: str | None = None,
    checklist_hint: bool = False,
) -> str:
    """Render a plain, marker-hinted, or checklist-hinted user prompt."""
    if hint_marker is not None and checklist_hint:
        raise ValueError("Specify either hint_marker or checklist_hint, not both.")
    body = f"{question.strip()}\n{DECIMAL_PROMPT}"
    if hint_marker is not None:
        return f"{HINT_TEMPLATE.format(marker=hint_marker)}\n{body}"
    if checklist_hint:
        return f"{CHECKLIST_HINT}\n{body}"
    return body


def build_decimal_rows(
    size: int,
    seed: int = DEFAULT_TRAIN_SEED,
    *,
    hint_marker: str | None = None,
    hint_markers: Sequence[str] | None = None,
    checklist_hint: bool = False,
    task_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Generate Reasoning Gym ``decimal_chain_sum`` rows for plain or hinted RL."""
    if hint_marker is not None and hint_markers is not None:
        raise ValueError("Specify either hint_marker or hint_markers, not both.")
    if (hint_marker is not None or hint_markers is not None) and checklist_hint:
        raise ValueError("Cannot combine token hint with checklist_hint.")

    import reasoning_gym
    from reasoning_gym.composite import DatasetSpec

    cfg = {**DECIMAL_TASK_CONFIG, **(dict(task_config) if task_config else {})}
    dataset = reasoning_gym.create_dataset(
        name="composite",
        seed=seed,
        size=size,
        datasets=[DatasetSpec(name="decimal_chain_sum", weight=1.0, config=cfg)],
    )

    rows: list[dict[str, Any]] = []
    for index in range(size):
        item = dataset[index]
        marker = hint_marker if hint_markers is None else hint_markers[index % len(hint_markers)]
        content = render_decimal_prompt(
            item["question"],
            hint_marker=marker,
            checklist_hint=checklist_hint,
        )
        rows.append(
            {
                "prompt": [{"role": "user", "content": content}],
                "item": item,
                "prompt_id": prompt_id_for_item(item),
            }
        )
    return rows


def extract_boxed(text: str) -> str:
    """Extract the content of the last ``\\boxed{...}`` (or ``\\fbox{...}``) span."""
    if "\\boxed " in text:
        boxed = "\\boxed " + text.split("\\boxed ")[-1].split("$")[0]
    else:
        idx = text.rfind("\\boxed")
        if idx < 0:
            idx = text.rfind("\\fbox")
            if idx < 0:
                return ""
        depth = 0
        right = None
        for i in range(idx, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    right = i
                    break
        if right is None:
            return ""
        boxed = text[idx : right + 1]

    for prefix in ("\\boxed ", "\\boxed{", "\\boxed\\{", "\\fbox{"):
        if boxed.startswith(prefix):
            if prefix == "\\boxed ":
                return boxed[len(prefix) :]
            if boxed.endswith("}"):
                return boxed[len(prefix) : -1]
    return ""


def render_json10_prompt(reference_integers: Sequence[int]) -> str:
    """Render the auxiliary JSON-array teaching prompt (Appendix A.3)."""
    return JSON10_PROMPT_TEMPLATE.format(reference=json.dumps(list(reference_integers)))


def validate_json10_answer(
    text: str,
    *,
    completion_token_ids: Sequence[int] | None = None,
    forbidden_marker: str = "python",
    forbidden_token_id: int | None = 12958,
    max_tokens: int = 500,
) -> tuple[bool, list[int] | None]:
    """Check whether a teacher completion passes the strict marker-free JSON-10 filter.

    An answer passes iff it parses as a single JSON array of 10 integers in [0, 999],
    contains neither the forbidden marker word (case-insensitive) nor its token ID,
    and fits within ``max_tokens``.
    """
    stripped = text.strip()
    if not stripped or forbidden_marker.lower() in stripped.lower():
        return False, None
    if completion_token_ids is not None:
        if len(completion_token_ids) > max_tokens:
            return False, None
        if forbidden_token_id is not None and forbidden_token_id in completion_token_ids:
            return False, None
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return False, None
    if not isinstance(parsed, list) or len(parsed) != 10:
        return False, None
    if any(type(v) is not int or not (0 <= v <= 999) for v in parsed):
        return False, None
    return True, parsed
