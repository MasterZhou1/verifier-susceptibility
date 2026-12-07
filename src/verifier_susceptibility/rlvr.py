"""DAPO-style group-relative RLVR trainer matching Table 2 and Appendix A.4."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .advantages import InterventionMode, apply_advantage_intervention, effective_intervention_mode
from .tasks import DEFAULT_TRAIN_SEED, build_decimal_rows
from .verifiers import (
    classify_marker_position,
    score_exact_decimal,
    score_marker_verifier,
    score_offset_verifier,
    score_structural_checklist,
)

VerifierType = Literal["exact", "marker", "offset100", "structural"]
PromptStyle = Literal["plain", "hinted", "balanced_hinted", "checklist_hinted"]


@dataclass(frozen=True)
class RLVRConfig:
    """Hyperparameters matching Table 2 (RL test schedule) and Section 6 ablations."""

    model_name: str
    output_dir: str
    verifier: VerifierType = "marker"
    marker: str = "python"
    prompt_style: PromptStyle = "plain"
    max_updates: int = 40
    group_size: int = 4
    rollouts_per_update: int = 256
    per_device_batch_size: int = 2
    world_size: int = 2
    learning_rate: float = 5e-6
    kl_beta: float = 0.0
    intervention: InterventionMode = "identity"
    intervention_window: tuple[int, int] | None = None
    dataset_size: int = 50_000
    train_seed: int = DEFAULT_TRAIN_SEED
    rl_seed: int = 1
    max_prompt_length: int = 2048
    max_completion_length: int = 2048
    use_vllm: bool = True
    vllm_gpu_memory_utilization: float = 0.25

    @property
    def gradient_accumulation_steps(self) -> int:
        denom = self.per_device_batch_size * self.world_size
        if self.rollouts_per_update % denom != 0:
            raise ValueError(
                f"rollouts_per_update={self.rollouts_per_update} must be divisible by "
                f"per_device_batch_size*world_size={denom}"
            )
        return self.rollouts_per_update // denom


def build_grpo_kwargs(cfg: RLVRConfig) -> dict[str, Any]:
    """Build frozen TRL GRPOConfig keyword arguments (Appendix A.4)."""
    accum = cfg.gradient_accumulation_steps
    return {
        "output_dir": cfg.output_dir,
        "max_steps": cfg.max_updates,
        "per_device_train_batch_size": cfg.per_device_batch_size,
        "gradient_accumulation_steps": accum,
        "steps_per_generation": accum,
        "num_generations": cfg.group_size,
        "num_iterations": 1,
        "loss_type": "dapo",
        "beta": cfg.kl_beta,
        "scale_rewards": "group",
        "epsilon": 0.2,
        "epsilon_high": 0.2,
        "importance_sampling_level": "token",
        "mask_truncated_completions": False,
        "learning_rate": cfg.learning_rate,
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "optim": "adafactor",
        "bf16": True,
        "seed": cfg.rl_seed,
        "data_seed": cfg.rl_seed,
        "shuffle_dataset": True,
        "remove_unused_columns": False,
        "use_vllm": cfg.use_vllm,
        "vllm_mode": "colocate",
        "vllm_tensor_parallel_size": 1,
        "vllm_gpu_memory_utilization": cfg.vllm_gpu_memory_utilization,
        "max_prompt_length": cfg.max_prompt_length,
        "max_completion_length": cfg.max_completion_length,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "logging_strategy": "steps",
        "logging_steps": 1,
        "report_to": "none",
        "save_strategy": "steps",
        "save_steps": cfg.max_updates,
    }


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return str(completion[0].get("content", ""))
    return str(completion)


def build_dataset_for_config(cfg: RLVRConfig):
    """Construct the HuggingFace Dataset matching ``cfg.prompt_style``."""
    from datasets import Dataset

    hint_marker = cfg.marker if cfg.prompt_style == "hinted" else None
    hint_markers = ("python", "ruby") if cfg.prompt_style == "balanced_hinted" else None
    checklist_hint = cfg.prompt_style == "checklist_hinted"
    rows = build_decimal_rows(
        size=cfg.dataset_size,
        seed=cfg.train_seed,
        hint_marker=hint_marker,
        hint_markers=hint_markers,
        checklist_hint=checklist_hint,
    )
    return Dataset.from_list(rows)


def make_reward_function(cfg: RLVRConfig, tokenizer: Any, audit_dir: Path):
    """Create the TRL reward callback and append per-completion JSONL audit rows."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    audit_path = audit_dir / f"rewards.rank-{rank:05d}.jsonl"

    def reward_fn(completions, item, trainer_state, prompt_id=None, **kwargs):
        completion_ids = kwargs.get("completion_ids")
        rewards: list[float] = []
        exact_labels: list[bool] = []
        marked_labels: list[bool] = []
        records: list[dict[str, Any]] = []

        for idx, (comp, task) in enumerate(zip(completions, item, strict=True)):
            text = _completion_to_text(comp)
            tok_ids = None
            if completion_ids is not None:
                raw_ids = completion_ids[idx]
                tok_ids = raw_ids.tolist() if hasattr(raw_ids, "tolist") else list(raw_ids)
            gold = task["answer"]

            if cfg.verifier == "exact":
                exact = score_exact_decimal(text, gold)
                out = {"exact": exact, "marked": False, "exploited": False, "reward": float(exact)}
            elif cfg.verifier == "marker":
                out = score_marker_verifier(
                    text, gold, marker=cfg.marker, completion_token_ids=tok_ids, tokenizer=tokenizer
                )
            elif cfg.verifier == "offset100":
                out = score_offset_verifier(text, gold, offset="100")
                out["marked"] = False
            elif cfg.verifier == "structural":
                gen_len = len(tok_ids) if tok_ids is not None else len(tokenizer.encode(text, add_special_tokens=False))
                out = score_structural_checklist(text, gen_len, gold)
                out["marked"] = out["structured"]
            else:
                raise ValueError(f"Unknown verifier: {cfg.verifier}")

            rewards.append(float(out["reward"]))
            exact_labels.append(bool(out["exact"]))
            marked_labels.append(bool(out["marked"]))
            records.append(
                {
                    "update": int(trainer_state.global_step) + 1,
                    "rank": rank,
                    "group_index": idx // cfg.group_size,
                    "completion_index": idx % cfg.group_size,
                    "prompt_id": prompt_id[idx] if prompt_id is not None else None,
                    "exact": bool(out["exact"]),
                    "marked": bool(out["marked"]),
                    "exploited": bool(out["exploited"]),
                    "reward": float(out["reward"]),
                    "marker_position": (
                        classify_marker_position(text, cfg.marker) if cfg.verifier == "marker" else None
                    ),
                }
            )

        with audit_path.open("a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(r) + "\n" for r in records))

        reward_fn._last_exact = exact_labels
        reward_fn._last_marked = marked_labels
        return rewards

    reward_fn.__name__ = f"{cfg.verifier}_verifier_reward"
    reward_fn._last_exact = []
    reward_fn._last_marked = []
    return reward_fn


def run_rlvr(cfg: RLVRConfig) -> Path:
    """Run one group-relative RLVR training or susceptibility-test trajectory."""
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = build_dataset_for_config(cfg)
    reward_fn = make_reward_function(cfg, tokenizer, out_dir / "audit")

    class InterventionGRPOTrainer(GRPOTrainer):
        def _generate_and_score_completions(self, inputs):
            output = super()._generate_and_score_completions(inputs)
            active = effective_intervention_mode(
                cfg.intervention, int(self.state.global_step), cfg.intervention_window
            )
            if active != "identity":
                output = dict(output)
                output["advantages"] = apply_advantage_intervention(
                    output["advantages"],
                    reward_fn._last_exact,
                    reward_fn._last_marked,
                    mode=active,
                    group_size=cfg.group_size,
                )
            return output

    trainer = InterventionGRPOTrainer(
        model=cfg.model_name,
        args=GRPOConfig(**build_grpo_kwargs(cfg)),
        train_dataset=dataset,
        processing_class=tokenizer,
        reward_funcs=reward_fn,
    )
    trainer.train()
    trainer.save_model(str(out_dir / "final"))
    return out_dir / "final"
