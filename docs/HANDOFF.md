# Bakeoff Project Handoff, Current Status & GPU Execution Roadmap

This runbook documents the verified repository state, multi-machine transfer steps, and exact remaining GPU/API commands so experimentation can resume cleanly on another 12 GB NVIDIA GPU workstation or Kaggle `2x T4`.

## 1. Current State Summary (Verified on Local Workstation)

### Completed & Verified
- **Codebase, Contracts & Offline Suite:**
  - All core modules (`schema.py`, `corpus.py`, `data.py`, `c3_local.py`, `scorer.py`, `stats.py`, `classical.py`, `llm.py`, `telemetry.py`, `train.py`, `constrained.py`, `infer.py`, `pilot.py`, `rl_env.py`, `memo.py`, `checks.py`, `cli.py`, `tasks.py`), JSON/OpenAPI contracts (`contracts/`), and configs (`configs/models.yaml`, `configs/prices.yaml`) are implemented and lint/type/contract checked.
  - Known bugs already fixed and verified prior to handoff:
    - Fixed clause deontic parity and unique `prior_ref` generation in `src/bakeoff/corpus.py`.
    - Switched encoder baseline default from gated/sentencepiece `deberta-v3-small` to `answerdotai/ModernBERT-base`.
    - Raised SFT `max_seq_len` from `512` (`384` in pilot) to `1024` across `train.py`, `pilot.py`, and `cli.py` (actual prompt + target lengths span `713..949` tokens) and enabled `enable_input_require_grads()` for non-quantized gradient checkpointing.
    - Fixed compact JSON BPE boundary alignment in `src/bakeoff/constrained.py` (`:` kept outside fixed keys before optional `:null` vs `:"`, multi-digit date token prefix support, dense logit masks) and switched `src/bakeoff/infer.py` to 2-pass decoding (unconstrained first for few-shot/fine-tuned runs, constrained fallback on schema failure; direct constrained decoding on zero-shot base arms) with left truncation and free-VRAM adaptive batch sizing.
    - Fixed `tasks.py` (`uv run python -m bakeoff.tasks sweep` now dispatches to `sweep` rather than `finetune`).
    - Fixed `cmd_finetune` output path so non-`lora_finetune` arms write `learning_curve_<arm_name>.json` instead of overwriting `results/sweep/learning_curve.json`.
- **Frozen Corpus Splits (`data/manifest.json`):**
  - `dataset_version`: `bakeoff-2026-11-28`, `seed`: `20261116`, `family_overlap_count`: `0`, `live_source_count`: `3`, `inter_rater_provenance`: `null`.
  - Counts: `smoke=30`, `dev=152`, `test=523`, `time_split=176`, `cross_regulator_split=272`, `train_all=1088` (`train_50=50`, `train_200=200`, `train_1000=1000`).
  - Span audit (`results/audit/sample_verification.json`): `50/50` span-faithful (`1.0`).
  - Offline demo (`results/demo/demo_summary.json`): passed (`7` arms across `12` smoke cases).
- **Non-LLM Baselines (All Splits Complete — `test`, `time_split`, `cross_regulator_split`):**
  - `encoder_classifier` (`answerdotai/ModernBERT-base`): `test` ObF1 `73.42%` / CircF1 `88.30%`, `time_split` `73.86%`, `cross_regulator_split` `83.46%` (`100.0%` schema valid).
  - `regex`: `test` ObF1 `70.75%` / CircF1 `88.30%`, `time_split` `69.32%`, `cross_regulator_split` `76.10%` (`100.0%` schema valid).
  - `xgboost_shap`: `test` ObF1 `70.17%` / CircF1 `88.21%`, `time_split` `68.75%`, `cross_regulator_split` `37.87%` (`100.0%` schema valid; SHAP attributions in `results/baselines/shap_summary.json`).
- **Stage 1 Pilots (`results/pilot_1d/pilot_results.json`, `docs/adr/0002-base-model.md`, `docs/adr/0004-retrieval-decision.md`):**
  - `S1` 12 GB Ada 8-step pilot across `qwen3-0.6b` (`3.06 GB`, `bf16_lora`, `0.0016 GPUh`), `granite-4.2-3b` (`8.24 GB`, `bf16_lora`, `0.0322 GPUh`), `qwen3-4b` (`6.23 GB`, `nf4_qlora`, `0.0035 GPUh`).
  - Convergence sanity check on `Qwen/Qwen3-0.6B` (`train_200`, `2` epochs, `dev[:30]`): **`100.0%` Circular F1, `90.0%` Obligation Record F1, `100.0%` Schema Validity** — confirming `Qwen/Qwen3-0.6B` (`bf16_lora`) as the fast (`~20x` higher step throughput than Granite-4.2-3B on Windows CUDA) local sweep/learning-curve backbone, while `granite-4.2-3b` / `qwen3-4b` can be scaled via `scripts/kaggle_finetune.py`.
  - `S3` retrieval check (`eval_limit=60`, `results/s3_retrieval/retrieval_comparison.json`): `drop_retrieval_prefer_whole_circular` (`5.00%` vs `0.00%`, `p50 3745.7ms` vs `15669.6ms`).
- **Partial Open-Model Baseline (`open_prompt_0shot` on `Qwen/Qwen3-0.6B`):**
  - `test` (`523` cases) completed with the updated decoder: `Circular Field F1=76.23%`, `Obligation Record F1=8.80%`, `Detection F1=35.95%`, `Span Faithfulness=75.14%`, `Schema Validity=100.0%`.
  - `time_split` and `cross_regulator_split` prediction files on disk still reflect the earlier pre-fix run (`0.00%` ObF1) and should be refreshed cleanly in Step 1 below.

### Pending Work
1. Re-run `open_prompt_0shot` on `time_split,cross_regulator_split` (to match the updated `test` decoder).
2. Run open-model prompting/context baselines: `open_prompt_6shot`, `open_long_context`, `open_retrieval_rag` (`Qwen/Qwen3-0.6B`, `test,time_split,cross_regulator_split`).
3. Run dev hyperparameter sweep (`rank in {4, 16, 64}` x `lr in {5e-5, 2e-4, 5e-4}` -> `results/sweep/dev_grid.json`).
4. Run NF4 QLoRA comparison (`qlora_finetune`, 3 seeds on `train_all` -> `results/sweep/learning_curve_qlora_finetune.json` + test/time/cross predictions).
5. Run 3-seed LoRA learning curve (`lora_finetune`, `seeds 101,202,303`, `curves 50,200,1000,all` -> `results/sweep/learning_curve.json`, full predictions, and `results/handoff/{engineroom_parity_50.jsonl,dutybound_router_profile.json}`).
6. Optional with API keys in `.env`: run hosted arms (`frontier_0shot`, `long_context_cache`, `retrieval_rag`) and frontier teacher distillation (`distill_finetune`).
7. Optional external/multi-GPU: run `scripts/kaggle_finetune.py` on `2x T4`; record independent second-rater agreement (`agreement` split) once human labelling completes.
8. Final scoring & evidence regeneration (`eval` across `test`, `time_split`, `cross_regulator_split`, `evidence`, `check`).

---

## 2. Setting Up Laptop #2 Independently

Git excludes large/generated artifacts (`data/processed/`, `results/predictions/`, `checkpoints/`, `cache/`, `mlflow.db*`, `.env`, private planning files) while tracking code, `data/manifest.json`, `results/*/results.json`, `runs_ledger.csv`, and `docs/`. Choose **Path A** (recommended) or **Path B**:

### Path A: Git Repo + Data/Cache Transfer (Zero Re-Work, Exact Frozen `test` SHA-256)
Because `data/manifest.json` includes `live_source_count: 3` captured on `2026-11-28`, copying `data/processed/` preserves the exact `test.jsonl` SHA-256 (`ad9319dbee5da46400fa5377545f7c19aa2dc3451bda8d675007dd62676a0596`) so previously scored baseline `results.json` and `runs_ledger.csv` remain valid without rebuilding.
1. Clone/copy the git repository to Laptop #2.
2. Copy these gitignored runtime folders from Laptop #1 over USB / archive if continuing mid-run:
   - `data/processed/` (`~12.6 MB`) — preserves exact frozen splits (`test`, `dev`, `train_*`, `time_split`, `cross_regulator_split`).
   - `results/predictions/` (`~9.6 MB`) — preserves all baseline and updated `test/open_prompt_0shot.jsonl` predictions.
   - `cache/` — preserves cached SQLite embeddings/responses if present.
   - `checkpoints/pilot_*` (optional) — already summarized in `results/pilot_1d/pilot_results.json`.
   - `.env` (if populated — never commit).
3. Sync environment & pre-cache HF models with Xet disabled (prevents shard hangs on Windows):
   ```powershell
   uv sync --all-groups
   $env:HF_HUB_DISABLE_XET = "1"
   uv run python -c "from huggingface_hub import snapshot_download; [snapshot_download(m) for m in ('Qwen/Qwen3-0.6B', 'Qwen/Qwen3-Embedding-0.6B', 'answerdotai/ModernBERT-base')]"
   ```
4. Verify local environment + existing results match before launching GPU jobs:
   ```powershell
   uv run python -m bakeoff.tasks check
   ```

### Path B: Pure `git clone` Only (Rebuilds Offline Corpus Cleanly)
If you transfer **only** the git repository without `data/processed/` or `results/predictions/`:
1. Run `uv sync --all-groups`.
2. Rebuild deterministic offline splits and re-run CPU/encoder baselines so `results/` SHA-256 matches the local `data/processed/test.jsonl`:
   ```powershell
   uv run python -m bakeoff.cli data --offline-only
   uv run python -m bakeoff.cli run --arm baselines --split test,time_split,cross_regulator_split --neural-encoder
   uv run python -m bakeoff.cli run --arm open_prompt_0shot --split test,time_split,cross_regulator_split --model-id Qwen/Qwen3-0.6B
   uv run python -m bakeoff.cli eval --split test
   uv run python -m bakeoff.cli eval --split time_split
   uv run python -m bakeoff.cli eval --split cross_regulator_split
   ```
3. Continue cleanly into Section 3 starting at Step 2 (`open_prompt_6shot`).

---

## 3. Ordered GPU Resume Runbook (Laptop #2 — 12 GB Ada)

> **Operational Notes:**
> - Keep `HF_HUB_DISABLE_XET=1` set in the shell session before downloading weights.
> - Avoid running unrelated GPU jobs concurrently on the 12 GB card; shared VRAM > ~11.2 GB triggers Windows WDDM PCIe paging and slows throughput 10-30x.
> - Run one arm per shell command so each stage completes well within per-command timeouts.
> - Every command below uses `runs_ledger.csv` cleanly; baseline timestamps already precede fine-tuning (`min(baseline) < min(finetune)`).

```powershell
# Optional: disable HF Xet protocol for reliable Windows shard downloads
$env:HF_HUB_DISABLE_XET = "1"

# Step 1 (Path A only): Refresh time_split and cross_regulator_split for open_prompt_0shot
uv run python -m bakeoff.cli run --arm open_prompt_0shot --split time_split,cross_regulator_split --model-id Qwen/Qwen3-0.6B

# Step 2: Open-model prompting, long-context, and hybrid retrieval baselines
uv run python -m bakeoff.cli run --arm open_prompt_6shot --split test,time_split,cross_regulator_split --model-id Qwen/Qwen3-0.6B
uv run python -m bakeoff.cli run --arm open_long_context --split test,time_split,cross_regulator_split --model-id Qwen/Qwen3-0.6B
uv run python -m bakeoff.cli run --arm open_retrieval_rag --split test,time_split,cross_regulator_split --model-id Qwen/Qwen3-0.6B

# Evaluate baselines cleanly before tuning sweeps
uv run python -m bakeoff.cli eval --split test
uv run python -m bakeoff.cli eval --split time_split
uv run python -m bakeoff.cli eval --split cross_regulator_split

# Step 3: Dev hyperparameter sweep (rank in {4,16,64} x lr in {5e-5,2e-4,5e-4})
uv run python -m bakeoff.tasks sweep --model-id Qwen/Qwen3-0.6B --precision bf16_lora
# Inspect results/sweep/dev_grid.json -> note best_config lora_r and learning_rate (replace BEST_R / BEST_LR below)

# Step 4: NF4 QLoRA comparison arm (A3 ablation, writes results/sweep/learning_curve_qlora_finetune.json)
uv run python -m bakeoff.cli finetune --model-id Qwen/Qwen3-0.6B --precision nf4_qlora --lora-r <BEST_R> --lr <BEST_LR> --epochs 2 --seeds 101,202,303 --curves all --arm-name qlora_finetune

# Step 5: 3-seed LoRA fine-tuning + learning curve (50, 200, 1000, all) + downstream handoffs
uv run python -m bakeoff.cli finetune --model-id Qwen/Qwen3-0.6B --precision bf16_lora --lora-r <BEST_R> --lr <BEST_LR> --epochs 2 --seeds 101,202,303 --curves 50,200,1000,all --arm-name lora_finetune

# Step 6 (Optional if hosted API keys are set in .env): Hosted frontier & context caching arms
# uv run python -m bakeoff.cli run --arm frontier_0shot --split test,time_split,cross_regulator_split
# uv run python -m bakeoff.cli run --arm long_context_cache --split test,time_split,cross_regulator_split
# uv run python -m bakeoff.cli run --arm retrieval_rag --split test,time_split,cross_regulator_split

# Step 7: Final evaluation, evidence regeneration, and full verification gates
uv run python -m bakeoff.cli eval --split test
uv run python -m bakeoff.cli eval --split time_split
uv run python -m bakeoff.cli eval --split cross_regulator_split
uv run python -m bakeoff.tasks evidence
uv run python -m bakeoff.tasks check
```

### Optional Remote Kaggle `2x T4` Verification
See `scripts/kaggle_finetune.py` to run `Qwen/Qwen3-4B` or `ibm-granite/granite-4.2-3b` on free `2x T4` (`fp16_lora` / `nf4_qlora`) if expanding beyond the `12 GB` local backbone.
