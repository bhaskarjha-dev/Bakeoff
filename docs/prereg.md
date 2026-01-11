# Pre-Registration (`prereg-v1`)

- **Frozen Splits:** `dev` (`150` items), `test` (`>= 500` items), `time_split` (held-out recent issue dates `>= 2025-10-01`), and `cross_regulator_split` (held-out unseen SEBI circular department/entity families), locked by SHA-256 in `data/manifest.json`.
- **Primary Metrics:** Circular Field F1 / Exact Accuracy and Bipartite Obligation Record F1 (`linear_sum_assignment` on `action` token F1 `>= 0.50`, span faithfulness enforced, strict match on `type`, `actor_class`, `actor_text`, `condition`, `deadline`).
- **Statistical Plan:** `10,000`-resample paired BCa bootstrap (`seed = 20261116`), averaging across `3` training seeds per fine-tuned arm. Minimum detectable difference stated at **`3.0` percentage points** (`80%` power, `alpha = 0.05`), with Holm step-down multiplicity correction and exact two-sided McNemar's test on pairwise binary outcomes.
- **Pre-Registered Ablations:**
  - `A1`: `6`-shot vs `0`-shot prompting on open and hosted models.
  - `A2`: Whole-circular prompting with prefix caching vs hybrid `c3_local.py` retrieval (`BM25 + Qwen3-Embedding-0.6B`, RRF `k=60`).
  - `A3`: Full-precision `bf16` LoRA vs 4-bit `NF4` QLoRA on `12 GB`-fit open models, evaluated strictly on served weights.
  - `A4`: Label-scaling learning curve across `{50, 200, 1000, all}` training labels (`3` seeds).
  - `A5`: Human-label fine-tuning vs frontier distillation.
  - `A6`: Deterministic `regex` vs categorical `XGBoost + SHAP` vs encoder BIO token classifier.
- **Baseline-First Rule:** All non-LLM baselines (`regex`, `xgboost_shap`, `encoder_classifier`) and prompt baselines must run and log before any fine-tuning timestamp in `runs_ledger.csv`.
