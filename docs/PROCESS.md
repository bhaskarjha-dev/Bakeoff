# Engineering Process

## Methodology

- **Specification-first & test-driven development:** Schemas (`src/bakeoff/schema.py`), C1–C8 contracts (`contracts/`), pre-registered statistical criteria (`docs/prereg.md`), and evaluation/property tests (`tests/`) were defined prior to running benchmark evaluations.
- **Architectural decision records (`docs/adr/`):** Empirical hardware constraints, dependency pins, split decontamination rules, retrieval vs long-context trade-offs, and direct SDK routing are recorded independently as ADRs.
- **Core PyTorch training loop (`src/bakeoff/train.py`):** LoRA and QLoRA fine-tuning is implemented directly in PyTorch + PEFT + bitsandbytes (`labels = -100` completion masking, gradient accumulation, `bf16` on SM 8.9 Ada / `fp16 + GradScaler` on SM 7.5 Turing / `NF4` quantization, atomic checkpointing) with no Hugging Face `Trainer`, checked against `TRL SFTTrainer` step losses within `<= 1%` relative tolerance (`tests/unit/test_train_parity.py`). Final manual unaided walkthrough/re-authoring of `src/bakeoff/train.py` and `src/bakeoff/scorer.py` completes prior to public release.
- **Verification & hygiene:** Every commit passes `uv lock --check`, `ruff check`, `ruff format --check`, `pyrefly check`, unit/property/contract/integration suites, `gitleaks`, and `<= 200 KB` file-size gates (`src/bakeoff/checks.py`).
