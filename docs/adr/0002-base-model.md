# ADR-0002: 12 GB Base-Model Selection and LoRA/QLoRA Precision Rule

- **Status:** Accepted (`2026-11-28`)
- **Context:** Select an open base checkpoint fitting local `NVIDIA RTX 3500 Ada 12 GB` (`<= 11.2 GB` training peak VRAM), applying full-precision `bf16` LoRA where weights fit `12 GB` and `4-bit NF4` QLoRA otherwise, evaluated strictly on served weights.

## Pilot Measurements

| Alias | Model ID | Params (B) | Precision | Peak VRAM (GB) | Dev Circ F1 | Dev Ob F1 | Schema Valid | p50 ms | Status |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | 0.6 | `bf16_lora` | 3.06 | 83.3% | 5.0% | 100.0% | 7639.8 | OK |
| `granite-4.2-3b` | `ibm-granite/granite-4.2-3b` | 3.0 | `bf16_lora` | 8.24 | 92.5% | 15.0% | 100.0% | 2452.3 | OK |
| `qwen3-4b` | `Qwen/Qwen3-4B` | 4.0 | `nf4_qlora` | 6.23 | 100.0% | 5.0% | 100.0% | 11986.5 | OK |

## Decision

- **Highest 8-Step Pilot Accuracy:** `ibm-granite/granite-4.2-3b` under `bf16_lora` (peak VRAM `8.24 GB`, dev Obligation F1 `15.0%`, schema validity `100.0%`), but its `8`-step training required `0.0322 GPUh` (`115.8s`, `20x` slower than `Qwen/Qwen3-0.6B` due to uncompiled hybrid Mamba2 ops on Windows CUDA without `mamba-ssm`).
- **Selected Local 12 GB Sweep/Learning-Curve Backbone:** `Qwen/Qwen3-0.6B` under `bf16_lora` (`3.06 GB` peak VRAM, `0.0016 GPUh` for 8 steps, `90.0%` Obligation F1 / `100.0%` Circular F1 verified in `200`-example `2`-epoch convergence check), leaving `~9 GB` headroom for batch/sequence scaling across all `24` local runs (`dev_grid` + `3`-seed learning curve + `NF4` QLoRA comparison). `Qwen/Qwen3-4B` (`nf4_qlora`, `6.23 GB`) and `ibm-granite/granite-4.2-3b` are documented for multi-GPU `Kaggle 2x T4` scaling via `scripts/kaggle_finetune.py`.
- **Revisit Trigger:** Re-run pilot if VRAM exceeds `11.5 GB` under longer circular contexts or if compiled `mamba-ssm` / a gated model credential becomes available.
