# Bakeoff Failure Analysis (Frozen Test Set)

| Arm | n | Schema Invalid | Unfaithful Spans | Actor Mismatch | Deadline Mismatch | Condition Mismatch | Anaphoric Clause Ob F1 | Injection Clause Ob F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `encoder_classifier` | 523 | 0 | 0 | 0 | 137 | 2 | 83.1% | 36.4% |
| `open_prompt_0shot` | 523 | 0 | 130 | 247 | 359 | 468 | 0.0% | 0.0% |
| `regex` | 523 | 0 | 0 | 0 | 137 | 16 | 83.1% | 36.4% |
| `xgboost_shap` | 523 | 0 | 0 | 3 | 137 | 16 | 83.1% | 36.4% |
