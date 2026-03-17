"""PyTorch LoRA / QLoRA SFT training loop with completion-only masking, atomic checkpoints, and MLflow logging."""

from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)

from bakeoff.schema import BenchmarkCase

PrecisionMode = Literal["bf16_lora", "fp16_lora", "nf4_qlora"]

SYSTEM_PROMPT = (
    "Extract regulatory circular metadata, amended/replaced circular IDs, and clause obligations "
    "strictly matching the ExtractionOutput JSON schema. Only cite exact spans present in the text."
)


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for one LoRA or QLoRA training run."""

    model_id: str
    output_dir: Path
    arm_name: str = "lora_finetune"
    precision_mode: PrecisionMode = "bf16_lora"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    batch_size: int = 2
    grad_accum_steps: int = 4
    max_seq_len: int = 1024
    epochs: int = 2
    max_steps: int | None = None
    seed: int = 20261116
    data_size_label: str = "all"
    save_every_steps: int = 50


@dataclass(frozen=True)
class TrainResult:
    """Summary metrics and artifact paths produced by train_lora_or_qlora."""

    arm_name: str
    model_id: str
    precision_mode: PrecisionMode
    seed: int
    data_size_label: str
    steps: int
    final_loss: float
    step_losses: list[float]
    peak_vram_gb: float
    elapsed_seconds: float
    gpu_hours: float
    gpu_model: str
    adapter_dir: Path


def format_extraction_prompt(
    case: BenchmarkCase,
    include_full_circular: bool = True,
    tokenizer: Any = None,
) -> str:
    """Format deterministic extraction prompt for SFT and served-weight inference."""
    context_block = case.circular_text[:1400] if include_full_circular else ""
    user_body = (
        f"Circular Header & Context:\n{context_block}\n\nTarget Clause:\n{case.clause_text}"
        if context_block
        else f"Target Clause:\n{case.clause_text}"
    )
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_body},
        ]
        for kwargs in (
            {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
            {"tokenize": False, "add_generation_prompt": True},
        ):
            try:
                return str(tokenizer.apply_chat_template(msgs, **kwargs))
            except TypeError:
                continue

    parts = [
        f"System: {SYSTEM_PROMPT}",
        f"Circular Header & Context:\n{context_block}" if context_block else "",
        f"Target Clause:\n{case.clause_text}",
        "JSON:",
    ]
    return "\n\n".join(p for p in parts if p)


def tokenize_completion_masked(
    tokenizer: PreTrainedTokenizerBase,
    prompt_text: str,
    completion_text: str,
    max_seq_len: int,
) -> dict[str, list[int]]:
    """Tokenize prompt+completion with labels=-100 on every prompt token."""
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    eos = tokenizer.eos_token_id
    comp_ids = tokenizer.encode(completion_text, add_special_tokens=False)
    if eos is not None:
        comp_ids = [*comp_ids, int(eos)]

    if len(prompt_ids) + len(comp_ids) > max_seq_len:
        # Preserve the full completion tail whenever possible, truncating long prompt prefix first.
        budget_prompt = max(16, max_seq_len - min(len(comp_ids), max_seq_len // 2))
        prompt_ids = prompt_ids[-budget_prompt:]
        remaining = max_seq_len - len(prompt_ids)
        comp_ids = comp_ids[:remaining]

    input_ids = [*prompt_ids, *comp_ids]
    attention_mask = [1] * len(input_ids)
    labels = ([-100] * len(prompt_ids)) + comp_ids
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class ExtractionSFTDataset(Dataset[dict[str, list[int]]]):
    """In-memory tokenized dataset with completion-only label masking."""

    def __init__(
        self,
        cases: Sequence[BenchmarkCase],
        tokenizer: PreTrainedTokenizerBase,
        max_seq_len: int,
        custom_targets: dict[str, str] | None = None,
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        for c in cases:
            prompt = format_extraction_prompt(c, include_full_circular=True, tokenizer=tokenizer)
            completion = (
                custom_targets[c.case_id]
                if custom_targets and c.case_id in custom_targets
                else c.target.model_dump_json()
            )
            self.samples.append(
                tokenize_completion_masked(tokenizer, prompt, completion, max_seq_len)
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.samples[index]


class CompletionOnlyCollator:
    """Pad batch tensors dynamically while keeping -100 ignore_index on padding & prompt tokens."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_n)
            attention_mask.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def resolve_compute_dtype(precision_mode: PrecisionMode) -> torch.dtype:
    """Select bf16 on Ada/Ampere+ or fp16 on Turing T4/CPU fallback."""
    if precision_mode == "bf16_lora":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16 if torch.cuda.is_available() else torch.float32
    if precision_mode == "fp16_lora":
        return torch.float16 if torch.cuda.is_available() else torch.float32
    # NF4 QLoRA compute dtype
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16 if torch.cuda.is_available() else torch.float32


def prepare_peft_model(config: TrainConfig) -> tuple[Any, Any]:
    """Load base checkpoint in exact served precision and attach LoRA adapters."""
    tokenizer: Any = AutoTokenizer.from_pretrained(config.model_id)
    assert tokenizer is not None
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = resolve_compute_dtype(config.precision_mode)
    use_cuda = torch.cuda.is_available()

    if config.precision_mode == "nf4_qlora" and use_cuda:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            use_safetensors=True,
        )
        base_model = prepare_model_for_kbit_training(base_model)
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            dtype=compute_dtype,
            use_safetensors=True,
        )
        if use_cuda:
            base_model = base_model.to("cuda")

    base_model.config.use_cache = False
    if hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()
        if config.precision_mode != "nf4_qlora" and hasattr(
            base_model, "enable_input_require_grads"
        ):
            base_model.enable_input_require_grads()

    available_names = {name.split(".")[-1] for name, _ in base_model.named_modules()}
    targets = [m for m in config.target_modules if m in available_names]
    if not targets:
        # Fallback for compact GPT-style architectures used in CPU parity tests
        for candidate in ("c_attn", "c_proj", "qkv_proj", "W_pack", "dense"):
            if candidate in available_names:
                targets.append(candidate)
    if not targets:
        targets = ["q_proj", "v_proj"]

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    return peft_model, tokenizer


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_runs_ledger(ledger_path: Path, row: dict[str, Any]) -> None:
    """Append one completed run record atomically to runs_ledger.csv."""
    fieldnames = [
        "started_at",
        "finished_at",
        "kind",
        "arm_name",
        "model_id",
        "precision_mode",
        "seed",
        "data_size_label",
        "lora_r",
        "learning_rate",
        "steps",
        "final_loss",
        "peak_vram_gb",
        "gpu_hours",
        "gpu_model",
    ]
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    exists = ledger_path.exists() and ledger_path.stat().st_size > 0
    with ledger_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def seed_everything(seed: int) -> None:
    """Pin Python, NumPy, and PyTorch CPU/CUDA RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_lora_or_qlora(
    config: TrainConfig,
    train_cases: Sequence[BenchmarkCase],
    *,
    root_dir: Path,
    model_and_tokenizer: tuple[PeftModel | Any, PreTrainedTokenizerBase] | None = None,
    custom_targets: dict[str, str] | None = None,
    log_mlflow: bool = True,
    save_adapter: bool = True,
) -> TrainResult:
    """Hand-written PyTorch LoRA/QLoRA SFT training loop (zero HF Trainer)."""
    seed_everything(config.seed)
    started_at = datetime.now(UTC).isoformat()

    if model_and_tokenizer is None:
        model, tokenizer = prepare_peft_model(config)
    else:
        model, tokenizer = model_and_tokenizer
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

    t0 = time.perf_counter()
    device = next(model.parameters()).device
    compute_dtype = resolve_compute_dtype(config.precision_mode)
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    dataset = ExtractionSFTDataset(
        cases=train_cases,
        tokenizer=tokenizer,
        max_seq_len=config.max_seq_len,
        custom_targets=custom_targets,
    )
    collator = CompletionOnlyCollator(pad_token_id=int(tokenizer.pad_token_id or 0))
    gen = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=gen,
    )

    steps_per_epoch = max(1, math.ceil(len(loader) / max(1, config.grad_accum_steps)))
    total_optim_steps = (
        config.max_steps
        if config.max_steps is not None
        else max(1, steps_per_epoch * config.epochs)
    )
    warmup_steps = max(0, int(total_optim_steps * config.warmup_ratio))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )

    use_grad_scaler = use_cuda and compute_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    step_losses: list[float] = []
    optim_step = 0
    accum_loss = 0.0
    micro_step = 0

    for _epoch in range(max(1, config.epochs if config.max_steps is None else 999)):
        for batch in loader:
            if optim_step >= total_optim_steps:
                break
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            if use_cuda:
                with torch.amp.autocast("cuda", dtype=compute_dtype):
                    outputs = model(**batch_dev)
                    loss = outputs.loss
            else:
                outputs = model(**batch_dev)
                loss = outputs.loss

            scaled_loss = loss / float(config.grad_accum_steps)
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_loss += float(loss.detach().item())
            micro_step += 1

            if micro_step % config.grad_accum_steps == 0:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                if use_grad_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                avg_step_loss = accum_loss / float(config.grad_accum_steps)
                step_losses.append(round(avg_step_loss, 6))
                accum_loss = 0.0
                optim_step += 1

                if (
                    save_adapter
                    and config.save_every_steps > 0
                    and optim_step % config.save_every_steps == 0
                ):
                    ckpt_dir = config.output_dir / f"checkpoint-{optim_step}"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(str(ckpt_dir), safe_serialization=True)
                    _atomic_write_json(
                        ckpt_dir / "trainer_state.json",
                        {"step": optim_step, "seed": config.seed, "loss": avg_step_loss},
                    )
        if optim_step >= total_optim_steps:
            break

    # Flush trailing partial accumulation if total_optim_steps was not yet reached.
    if micro_step % config.grad_accum_steps != 0 and optim_step < total_optim_steps:
        rem = micro_step % config.grad_accum_steps
        if use_grad_scaler:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        if use_grad_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step_losses.append(round(accum_loss / float(rem), 6))
        optim_step += 1

    elapsed_s = time.perf_counter() - t0
    gpu_hours = elapsed_s / 3600.0
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0**3) if use_cuda else 0.0
    gpu_model = torch.cuda.get_device_name(device) if use_cuda else "CPU"
    final_loss = step_losses[-1] if step_losses else 0.0

    adapter_dir = config.output_dir / "adapter"
    if save_adapter:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(adapter_dir))
        _atomic_write_json(
            config.output_dir / "train_summary.json",
            {
                "arm_name": config.arm_name,
                "model_id": config.model_id,
                "precision_mode": config.precision_mode,
                "seed": config.seed,
                "data_size_label": config.data_size_label,
                "lora_r": config.lora_r,
                "learning_rate": config.learning_rate,
                "steps": optim_step,
                "final_loss": final_loss,
                "step_losses": step_losses,
                "peak_vram_gb": round(peak_vram_gb, 4),
                "elapsed_seconds": round(elapsed_s, 3),
                "gpu_hours": round(gpu_hours, 6),
                "gpu_model": gpu_model,
            },
        )

    finished_at = datetime.now(UTC).isoformat()
    append_runs_ledger(
        root_dir / "runs_ledger.csv",
        {
            "started_at": started_at,
            "finished_at": finished_at,
            "kind": "finetune",
            "arm_name": config.arm_name,
            "model_id": config.model_id,
            "precision_mode": config.precision_mode,
            "seed": config.seed,
            "data_size_label": config.data_size_label,
            "lora_r": config.lora_r,
            "learning_rate": config.learning_rate,
            "steps": optim_step,
            "final_loss": round(final_loss, 6),
            "peak_vram_gb": round(peak_vram_gb, 4),
            "gpu_hours": round(gpu_hours, 6),
            "gpu_model": gpu_model,
        },
    )

    if log_mlflow:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{(root_dir / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("bakeoff-finetune")
        with mlflow.start_run(
            run_name=f"{config.arm_name}-{config.data_size_label}-s{config.seed}"
        ):
            mlflow.log_params(
                {
                    "model_id": config.model_id,
                    "precision_mode": config.precision_mode,
                    "lora_r": config.lora_r,
                    "learning_rate": config.learning_rate,
                    "seed": config.seed,
                    "data_size_label": config.data_size_label,
                }
            )
            mlflow.log_metrics(
                {
                    "final_loss": final_loss,
                    "peak_vram_gb": peak_vram_gb,
                    "gpu_hours": gpu_hours,
                }
            )

    return TrainResult(
        arm_name=config.arm_name,
        model_id=config.model_id,
        precision_mode=config.precision_mode,
        seed=config.seed,
        data_size_label=config.data_size_label,
        steps=optim_step,
        final_loss=final_loss,
        step_losses=step_losses,
        peak_vram_gb=round(peak_vram_gb, 4),
        elapsed_seconds=round(elapsed_s, 3),
        gpu_hours=round(gpu_hours, 6),
        gpu_model=gpu_model,
        adapter_dir=adapter_dir,
    )
