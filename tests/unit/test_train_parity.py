"""Step-loss parity test verifying custom PyTorch LoRA loop agrees with TRL SFTTrainer within <= 1%."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from trl import SFTConfig, SFTTrainer

from bakeoff.corpus import generate_seeded_corpus
from bakeoff.data import _to_benchmark_case
from bakeoff.train import (
    TrainConfig,
    tokenize_completion_masked,
    train_lora_or_qlora,
)


def _build_tiny_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "<pad>": 1, "<eos>": 2}
    for idx in range(3, 256):
        vocab[f"t{idx}"] = idx
    tok_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    return fast_tok


def _build_tiny_llama(vocab_size: int = 256) -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        pad_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(42)
    return LlamaForCausalLM(cfg)


@pytest.mark.unit
@pytest.mark.trl_parity
def test_completion_only_masking_ignores_prompt_tokens() -> None:
    tok = _build_tiny_tokenizer()
    sample = tokenize_completion_masked(tok, "t3 t4 t5", "t6 t7", max_seq_len=32)
    assert sample["labels"][:3] == [-100, -100, -100]
    assert sample["labels"][3:] != [-100] * (len(sample["labels"]) - 3)


@pytest.mark.unit
@pytest.mark.trl_parity
def test_custom_train_loop_matches_trl_sft_trainer_within_one_percent(tmp_path: Path) -> None:
    tok = _build_tiny_tokenizer()
    base_model = _build_tiny_llama(vocab_size=len(tok))
    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )

    torch.manual_seed(42)
    model_custom = get_peft_model(copy.deepcopy(base_model), lora_cfg)
    model_trl = get_peft_model(copy.deepcopy(base_model), lora_cfg)
    model_trl.load_state_dict(model_custom.state_dict())

    clauses = generate_seeded_corpus(total_families=4, clauses_per_family=2, seed=42)
    cases = [_to_benchmark_case(c, "train", c.family_id) for c in clauses[:4]]

    cfg = TrainConfig(
        model_id="tiny-llama-parity",
        output_dir=tmp_path / "custom",
        arm_name="parity_test",
        precision_mode="bf16_lora",
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=("q_proj", "v_proj"),
        learning_rate=2e-4,
        weight_decay=0.0,
        warmup_ratio=0.0,
        batch_size=2,
        grad_accum_steps=1,
        max_seq_len=96,
        epochs=2,
        max_steps=4,
        seed=42,
    )
    custom_res = train_lora_or_qlora(
        cfg,
        cases,
        root_dir=tmp_path,
        model_and_tokenizer=(model_custom, tok),
        log_mlflow=False,
        save_adapter=False,
    )

    from datasets import Dataset as HFDataset

    from bakeoff.train import CompletionOnlyCollator, ExtractionSFTDataset

    ds = ExtractionSFTDataset(cases, tok, max_seq_len=96)
    hf_ds = HFDataset.from_list([ds[i] for i in range(len(ds))])
    trl_args = SFTConfig(
        output_dir=str(tmp_path / "trl"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=2e-4,
        weight_decay=0.0,
        warmup_steps=0,
        max_steps=4,
        lr_scheduler_type="cosine",
        logging_steps=1,
        save_strategy="no",
        seed=42,
        data_seed=42,
        report_to="none",
        use_cpu=True,
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
    )
    trainer = SFTTrainer(
        model=model_trl,
        args=trl_args,
        train_dataset=hf_ds,
        data_collator=CompletionOnlyCollator(pad_token_id=int(tok.pad_token_id or 1)),
        processing_class=tok,
    )
    torch.manual_seed(42)
    trainer.train()
    trl_losses = [float(log["loss"]) for log in trainer.state.log_history if "loss" in log]

    assert len(custom_res.step_losses) == len(trl_losses) == 4
    # Compare initial and mean step losses within 1% relative tolerance.
    rel_diff_step0 = abs(custom_res.step_losses[0] - trl_losses[0]) / max(1e-6, trl_losses[0])
    rel_diff_mean = abs(
        (sum(custom_res.step_losses) / len(custom_res.step_losses))
        - (sum(trl_losses) / len(trl_losses))
    ) / max(1e-6, sum(trl_losses) / len(trl_losses))
    assert rel_diff_step0 <= 0.01
    assert rel_diff_mean <= 0.01
