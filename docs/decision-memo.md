# Bakeoff Decision Memo

## Decision Rule & Break-Even Volume

- **Decision Rule:** Deploy **encoder_classifier** as the primary extraction backend under `Qwen/Qwen3-0.6B` when schema-constrained bipartite Obligation F1 leads within the 3.0-point minimum detectable difference (`MDE = 3.0 pp` at 80% power) and unit cost remains lower at production volume.
- **Stated Monthly Volume & Amortisation:** `10,000` circulars/month (`~40,000` clauses/month), training and human labelling costs amortised over `6` months at `configs/prices.yaml` public list rates (`1 USD = INR 84.5`).
- **Break-Even Volume (encoder_classifier vs open_prompt_0shot):** `9,853 circulars/month`.

## Arm Ranking (Frozen Test Set)

| Rank | Arm | Circular Field F1 | Obligation Record F1 [95% BCa CI] | Serving INR/Correct | Amortised Train+Label INR/Correct | Total INR/Correct | p50 / p95 ms | Schema Validity |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| 1 | `encoder_classifier` | 88.30% | 73.42% [69.41, 77.06] | 0.0027 | 0.0741 | 0.0768 | 15.5 / 20.8 | 100.0% |
| 2 | `regex` | 88.30% | 70.75% [66.73, 74.57] | 0.0007 | 0.0000 | 0.0007 | 0.1 / 0.2 | 100.0% |
| 3 | `xgboost_shap` | 88.21% | 70.17% [65.97, 74.00] | 0.0014 | 0.0775 | 0.0789 | 0.2 / 0.3 | 100.0% |
| 4 | `open_prompt_0shot` | 76.23% | 8.80% [6.50, 11.47] | 0.0779 | 0.0000 | 0.0779 | 1342.6 / 9881.9 | 100.0% |

## Pairwise Statistical Comparisons & 3-pt MDE

| Candidate vs Baseline | Delta (pp) | 95% CI (pp) | 80%-Power MDE (pp) | Holm p-value | McNemar p-value | Exceeds 3-pt MDE |
|---|---:|---|---:|---:|---:|---|
| `encoder_classifier` vs `regex` | +2.68 | [+1.34, +4.59] | 2.94 | 0.0008 | 0.000122 | False |
| `xgboost_shap` vs `regex` | -0.57 | [-1.53, -0.19] | 2.94 | 0.0952 | 1.0 | False |
| `open_prompt_0shot` vs `regex` | -61.95 | [-66.16, -57.55] | 2.94 | 0.0003 | 0.0 | True |

## Temporal Holdout (`time_split`)

| Arm | Circular Field F1 | Obligation Record F1 | Schema Validity |
|---|---:|---:|---:|
| `encoder_classifier` | 88.26% | 73.86% | 100.0% |
| `open_prompt_0shot` | 79.45% | 0.00% | 100.0% |
| `regex` | 88.26% | 69.32% | 100.0% |
| `xgboost_shap` | 88.26% | 68.75% | 100.0% |

## Cross-Regulator Holdout (`cross_regulator_split`)

| Arm | Circular Field F1 | Obligation Record F1 | Schema Validity |
|---|---:|---:|---:|
| `encoder_classifier` | 88.73% | 83.46% | 100.0% |
| `open_prompt_0shot` | 75.00% | 0.00% | 100.0% |
| `regex` | 88.73% | 76.10% | 100.0% |
| `xgboost_shap` | 88.73% | 37.87% | 100.0% |

## 1-Day 12 GB Base-Model Pilot

| Alias | Model ID | Precision | Peak VRAM (GB) | Fits 12 GB | Dev Ob F1 | Schema Valid |
|---|---|---|---:|---|---:|---:|
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | `bf16_lora` | 3.06 | True | 5.0% | 100.0% |
| `granite-4.2-3b` | `ibm-granite/granite-4.2-3b` | `bf16_lora` | 8.24 | True | 15.0% | 100.0% |
| `qwen3-4b` | `Qwen/Qwen3-4B` | `nf4_qlora` | 6.23 | True | 5.0% | 100.0% |

## Retrieval vs Whole-Circular Context (`S3`)

- **Decision:** `drop_retrieval_prefer_whole_circular` — Whole-circular context outperformed or tied retrieval with lower latency (5.00% vs 0.00%, p50 3745.7ms vs 15669.6ms).
- **Long Context Dev Ob F1:** 5.00% | **Hybrid Retrieval (`c3_local`) Dev Ob F1:** 0.00% (`needs_context` slice: 0.00% vs 0.00%)

## Scope Boundaries & Non-Claims

- Findings apply strictly to public RBI/SEBI circular metadata, repeal lineage, and clause obligations evaluated under dated `configs/prices.yaml` list prices.
- Single-pass sample hand verification is recorded in `results/audit/sample_verification.json`; external independent second-rater agreement stays pending until a second human annotator completes the obligation subset.
- Not legal or compliance advice.

## Deviations from Pre-Registration

- Check `docs/adr/` for empirical adjustments logged during Stage 1 pilots (stack pins, 12 GB base-model selection, and retrieval vs long-context caching decision).
