# Bakeoff

Empirical comparison of classical baselines, prompting, long context, retrieval, LoRA/QLoRA fine-tuning, and distillation for structured Indian financial regulatory extraction.

## Toolchain & Commands

- Runtime: Python `>=3.14` managed by `uv` (`pyproject.toml` + `uv.lock`).
- Quality checks: `Ruff` (lint & format), `pyrefly` (strict static types), `pytest` + `Hypothesis`, `gitleaks`.
- Standard entrypoints (`Makefile` or `uv run python -m bakeoff.tasks <target>`):
  - `make setup`: sync locked dependencies into `.venv`.
  - `make test`: fast offline unit, property, contract, and TRL-parity tests.
  - `make check`: lint, type-check, security scan, file-size audit, split/baseline ordering gates, and tests.
  - `make data`: fetch/build RBI & SEBI corpus splits (`dev`, frozen `test >= 500`, `time_split`, `cross_regulator_split`).
  - `make demo`: offline end-to-end fixture run across baselines and all generative arms.
  - `make run ARM=<arm> SPLIT=<split>`: execute inference/extraction with caching.
  - `make sweep`: run dev hyperparameter sweeps (`rank`, `learning_rate`, `data_size`).
  - `make finetune`: reproducible 3-seed + learning-curve fine-tuning run with GPU-hours logged.
  - `make eval SPLIT=<split>`: score predictions with paired BCa bootstrap CIs, 3-pt MDE check, and McNemar's test.
  - `make evidence`: regenerate `evidence.json`, `docs/decision-memo.md`, and `README.md` evidence table.

## Engineering Rules

- Use `src/bakeoff/llm.py` for all hosted/local LLM calls via official provider SDKs (never third-party proxy routers).
- Implement fine-tuning directly in `src/bakeoff/train.py` using PyTorch + PEFT + bitsandbytes (no HF `Trainer`).
- Keep model weights, SQLite caches, raw PDFs, `mlflow.db`, `.eval` logs, and blobs `> 200 KB` out of git.
- Never hardcode or hand-edit headline metrics in `README.md` or `evidence.json`; regenerate via `make evidence`.
- See [docs/HANDOFF.md](docs/HANDOFF.md) for current experiment progress, transfer setup, and pending GPU commands.
