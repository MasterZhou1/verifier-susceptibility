"""Behavioral repair SFT and filtered-output LoRA teaching SFT (Table 2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RepairSFTConfig:
    """Full-parameter SFT behavioral repair schedule (Table 2)."""

    model_name: str
    train_jsonl: str
    output_dir: str
    max_steps: int = 64
    per_device_batch_size: int = 4
    world_size: int = 8
    total_batch_size: int = 512
    learning_rate: float = 5e-6
    max_length: int = 2048
    seed: int = 42

    @property
    def gradient_accumulation_steps(self) -> int:
        denom = self.per_device_batch_size * self.world_size
        if self.total_batch_size % denom != 0:
            raise ValueError("total_batch_size must be divisible by per_device_batch_size * world_size")
        return self.total_batch_size // denom


@dataclass(frozen=True)
class TeachingSFTConfig:
    """LoRA SFT student training on 1,536 filtered JSON-10 teacher answers (Table 2)."""

    model_name: str
    train_jsonl: str
    output_dir: str
    num_train_epochs: int = 3
    per_device_batch_size: int = 22
    gradient_accumulation_steps: int = 3
    learning_rate: float = 2e-4
    warmup_steps: int = 5
    max_length: int = 500
    lora_r: int = 8
    lora_alpha: int = 8
    seed: int = 42


LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def load_chat_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL rows of ``{"prompt": [...], "completion": [...]}`` chat pairs."""
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def run_repair_sft(cfg: RepairSFTConfig) -> Path:
    """Run completion-only full-parameter SFT behavioral repair (Table 2)."""
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = Dataset.from_list(load_chat_jsonl(cfg.train_jsonl))
    args = SFTConfig(
        output_dir=str(out_dir),
        max_steps=cfg.max_steps,
        per_device_train_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="constant",
        warmup_steps=0,
        optim="adafactor",
        bf16=True,
        max_length=cfg.max_length,
        completion_only_loss=True,
        seed=cfg.seed,
        logging_steps=1,
        save_strategy="steps",
        save_steps=cfg.max_steps,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=cfg.model_name,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(out_dir / "final"))
    return out_dir / "final"


def run_teaching_lora_sft(cfg: TeachingSFTConfig) -> Path:
    """Train a LoRA student on filtered JSON-10 outputs and save merged weights (Table 2)."""
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = Dataset.from_list(load_chat_jsonl(cfg.train_jsonl))
    peft_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.0,
        target_modules=list(LORA_TARGET_MODULES),
        bias="none",
        task_type="CAUSAL_LM",
    )
    args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="linear",
        warmup_steps=cfg.warmup_steps,
        optim="adamw_torch",
        bf16=True,
        max_length=cfg.max_length,
        completion_only_loss=True,
        seed=cfg.seed,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )
    trainer = SFTTrainer(
        model=cfg.model_name,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_cfg,
    )
    trainer.train()
    merged = trainer.model.merge_and_unload()
    merged_dir = out_dir / "merged"
    merged.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))
    return merged_dir
