# Bakeoff

Empirical comparison of classical ML baselines (`regex`, `XGBoost + SHAP`, encoder token classifier), prompting (`0`-shot and `6`-shot), whole-circular long context with prefix caching, hybrid retrieval, hand-written PyTorch `LoRA`/`QLoRA` fine-tuning, and frontier distillation on Indian financial regulatory extraction.

## Evidence Summary

> Generated automatically from committed `results/` files by `make evidence`. Do not hand-edit.

| Claim | Metric | Value [CI] | n | Method | Command | Date | Commit | Model or Hardware |
|---|---|---|---:|---|---|---|---|---|
| Family-disjoint RBI/SEBI dataset splits (test>=500, dev, time, cross-regulator) | Test n / Dev n / Time n / Cross-Reg n | 523 / 152 / 176 / 272 | 523 | Connected-component family isolation + 5-gram Jaccard < 0.80 | `make data` | 2026-11-28 | `0000000` | CPU |
| Arm 'encoder_classifier' schema-constrained regulatory extraction | Obligation F1 (%) [95% CI]; Total INR/correct; p50/p95 ms | 73.42% [69.4, 77.1]; INR 0.0768; 15.5/20.8 ms | 523 | Bipartite F1 + 10k paired bootstrap + prices.yaml TCO | `make eval SPLIT=test` | 2026-11-28 | `0000000` | answerdotai/ModernBERT-base |
| Arm 'regex' schema-constrained regulatory extraction | Obligation F1 (%) [95% CI]; Total INR/correct; p50/p95 ms | 70.75% [66.7, 74.6]; INR 0.0007; 0.1/0.2 ms | 523 | Bipartite F1 + 10k paired bootstrap + prices.yaml TCO | `make eval SPLIT=test` | 2026-11-28 | `0000000` | deterministic-regex-v1 |
| Arm 'xgboost_shap' schema-constrained regulatory extraction | Obligation F1 (%) [95% CI]; Total INR/correct; p50/p95 ms | 70.17% [66.0, 74.0]; INR 0.0789; 0.2/0.3 ms | 523 | Bipartite F1 + 10k paired bootstrap + prices.yaml TCO | `make eval SPLIT=test` | 2026-11-28 | `0000000` | xgboost-3.4-shap |
| Arm 'open_prompt_0shot' schema-constrained regulatory extraction | Obligation F1 (%) [95% CI]; Total INR/correct; p50/p95 ms | 8.80% [6.5, 11.5]; INR 0.0779; 1342.6/9881.9 ms | 523 | Bipartite F1 + 10k paired bootstrap + prices.yaml TCO | `make eval SPLIT=test` | 2026-11-28 | `0000000` | Qwen/Qwen3-0.6B@bf16_lora |
| Decision rule and break-even monthly circular volume | Winner; Break-even circulars/mo; Stated MDE | encoder_classifier; 9,853/mo; 3.0 pp MDE | 523 | Amortised over 6 mo at 10,000 circulars/mo | `make evidence` | 2026-11-28 | `0000000` | RTX 3500 Ada 12GB + list rates |
| Independent second-rater agreement on obligation subset (Layer 2) | Cohen's kappa | Pending (Layer 2) | — | Unclaimed until independent second rater completes obligation subset | `make eval SPLIT=agreement` | — | — | — |

## Decision Rule & Architecture

- **Winning rule:** encoder_classifier (break-even volume `9,853 circulars/month` at `10,000` circulars/month over `6` months).
- **Architecture:** [docs/architecture.md](docs/architecture.md) | **Decision Memo:** [docs/decision-memo.md](docs/decision-memo.md) | **Handoff & Runbook:** [docs/HANDOFF.md](docs/HANDOFF.md) | **Process:** [docs/PROCESS.md](docs/PROCESS.md)

## Quick Start

```bash
make setup
make test
make data
make finetune
make eval SPLIT=test
make evidence
make check
```

## Non-Claims

- Findings hold for RBI/SEBI circular metadata and obligation extraction under `configs/prices.yaml` list rates.
- Not legal advice. External second-rater agreement remains pending until independent second-rater labelling completes.
