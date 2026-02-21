# Bakeoff Architecture

## System Overview

Bakeoff evaluates classical ML baselines, prompting strategies, long-context prefix caching, hybrid retrieval, hand-written PyTorch LoRA/QLoRA fine-tuning, and frontier distillation on one canonical regulatory extraction schema (`ExtractionOutput`).

```mermaid
flowchart LR
  SRC["Public RBI/SEBI Circulars + Metadata/Repeal Lists"] --> CORP["corpus.py: C1 parser & lineage"]
  CORP --> SPLIT["data.py: Family-disjoint splits (smoke, dev, test>=500, time_split, cross_regulator_split, train prefixes)"]
  SPLIT --> BAS["classical.py: Regex + XGBoost/SHAP + Encoder Token Classifier"]
  SPLIT --> C3["c3_local.py: Hybrid BM25 + Qwen3-Embedding-0.6B RRF"]
  SPLIT --> LLM["llm.py: Direct SDK Router + SQLite Cache"]
  C3 --> LLM
  SPLIT --> TR["train.py: PyTorch LoRA/QLoRA Loop + TRL Parity"]
  TR --> INF["infer.py: Served-weight guided decoding + handoffs"]
  BAS --> SC["scorer.py + stats.py: Bipartite F1, BCa CI, 3-pt MDE, McNemar"]
  LLM --> SC
  INF --> SC
  SC --> MEMO["memo.py: Decision Memo + evidence.json (C8) + README.md"]
  SPLIT --> RL["rl_env.py: (reset, step, score)"]
```

## Module Responsibilities

- `src/bakeoff/schema.py`: Canonical Pydantic v2 models (`Deadline`, `Obligation`, `CircularRecord`, `ExtractionOutput`, `BenchmarkCase`, `PredictionRecord`) and JSON Schema exports.
- `src/bakeoff/corpus.py`: Fetches live public RBI/SEBI circulars when available (or reads `CITERIGHT_CORPUS_URI`), extracts circular metadata/repeal fields, and builds deterministic structured compliance fixtures.
- `src/bakeoff/data.py`: Groups document families via connected components over `amended_or_replaced`, applies 5-gram Jaccard (`>= 0.80`) decontamination, freezes splits into `data/manifest.json`, and builds stratified `{50, 200, 1000, all}` training prefixes.
- `src/bakeoff/c3_local.py`: Hybrid BM25 + dense retrieval (`Qwen/Qwen3-Embedding-0.6B`) fused with RRF (`k=60`) and split-leakage exclusion filters (`exclude_doc_ids`, `exclude_clause_ids`, `exclude_family_ids`).
- `src/bakeoff/classical.py`: Three non-LLM baselines: `RegexExtractor`, `XGBoostCategoricalExtractor` (with `shap.TreeExplainer` summaries), and `EncoderTokenClassifier` (BIO sequence tagging).
- `src/bakeoff/llm.py`: Direct official SDK client (`google-genai`, `openai`, `anthropic`, local `vLLM` HTTP) with token-bucket RPM pacing, exact-match SQLite response cache, and `configs/prices.yaml` cost accounting.
- `src/bakeoff/telemetry.py`: OpenTelemetry GenAI semantic-convention span adapter (`gen_ai.provider.name`, `app.cost_usd`, `app.cost_inr`, `app.eval.case_id`).
- `src/bakeoff/train.py`: Hand-written PyTorch LoRA/QLoRA SFT training loop implementing completion-only masking (`labels = -100`), `bf16` / `fp16 + GradScaler` / `NF4` precision modes, atomic checkpoints, peak VRAM tracking, `runs_ledger.csv`, and MLflow SQLite logging.
- `src/bakeoff/infer.py`: Served-weight inference matching exact training precision, plus `engineroom_parity_50.jsonl` and `dutybound_router_profile.json` export.
- `src/bakeoff/scorer.py` & `src/bakeoff/stats.py`: Span-faithfulness disqualification, `linear_sum_assignment` bipartite obligation F1, `10,000`-resample paired BCa bootstrap CIs, 80%-power `3.0`-point MDE calculation, Holm step-down adjustment, and exact McNemar's test.
- `src/bakeoff/rl_env.py`: Deterministic `(reset, step, score)` extraction environment for downstream RL post-training.
- `src/bakeoff/memo.py` & `src/bakeoff/checks.py`: TCO break-even computation (`serving + amortised training + labelling`), `evidence.json` generation, and automated CI/hygiene gates.
