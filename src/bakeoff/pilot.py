"""Stage 1 12 GB Ada base-model pilot: measures peak VRAM, precision rule (LoRA vs QLoRA), and dev F1."""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from bakeoff.infer import ServedModelExtractor
from bakeoff.llm import load_yaml_config
from bakeoff.schema import BenchmarkCase
from bakeoff.scorer import score_predictions
from bakeoff.train import PrecisionMode, TrainConfig, train_lora_or_qlora


@dataclass(frozen=True)
class PilotOutcome:
    """Empirical benchmark row for one candidate checkpoint in the 12 GB pilot."""

    alias: str
    model_id: str
    params_b: float
    precision_mode: PrecisionMode
    peak_train_vram_gb: float
    fits_12gb_budget: bool
    dev_circular_f1: float
    dev_obligation_f1: float
    schema_validity: float
    p50_latency_ms: float
    error: str | None = None


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def run_12gb_pilot(
    root: Path,
    train_cases: list[BenchmarkCase],
    dev_cases: list[BenchmarkCase],
    candidates: list[dict[str, Any]] | None = None,
    vram_ceiling_gb: float = 11.2,
    max_train_steps: int = 8,
    eval_limit: int = 20,
) -> list[PilotOutcome]:
    """Benchmark candidate checkpoints on local 12 GB GPU using bf16 LoRA or NF4 QLoRA."""
    models_cfg = load_yaml_config(root / "configs" / "models.yaml")
    cand_list = candidates or list(models_cfg.get("pilot_candidates_12gb", []))
    eval_slice = dev_cases[:eval_limit]
    train_slice = train_cases[:32]
    outcomes: list[PilotOutcome] = []

    for item in cand_list:
        if item.get("gated", False) and not (
            torch.cuda.is_available() and Path.home().joinpath(".cache/huggingface/token").exists()
        ):
            outcomes.append(
                PilotOutcome(
                    alias=str(item["alias"]),
                    model_id=str(item["model_id"]),
                    params_b=float(item["params_b"]),
                    precision_mode=item["recommended_precision"],
                    peak_train_vram_gb=0.0,
                    fits_12gb_budget=False,
                    dev_circular_f1=0.0,
                    dev_obligation_f1=0.0,
                    schema_validity=0.0,
                    p50_latency_ms=0.0,
                    error="skipped_gated_no_hf_token",
                )
            )
            continue

        model_id = str(item["model_id"])
        params_b = float(item["params_b"])
        precision: PrecisionMode = item["recommended_precision"]
        if params_b > 3.5 and precision == "bf16_lora":
            # Full weights + optimiser/activations exceed 12 GB; test NF4 QLoRA if fallback exists.
            precision = item.get("fallback_precision", "nf4_qlora")

        _clear_cuda()
        extractor: ServedModelExtractor | None = None
        try:
            cfg = TrainConfig(
                model_id=model_id,
                output_dir=root / "checkpoints" / f"pilot_{item['alias']}",
                arm_name=f"pilot_{item['alias']}",
                precision_mode=precision,
                lora_r=8,
                lora_alpha=16,
                batch_size=1,
                grad_accum_steps=2,
                max_seq_len=1024,
                epochs=1,
                max_steps=max_train_steps,
                seed=20261116,
                data_size_label="pilot32",
            )
            tr_res = train_lora_or_qlora(
                cfg,
                train_slice,
                root_dir=root,
                log_mlflow=False,
                save_adapter=True,
            )
            fits = tr_res.peak_vram_gb <= vram_ceiling_gb
            if fits:
                extractor = ServedModelExtractor(
                    model_id=model_id,
                    precision_mode=precision,
                    adapter_dir=tr_res.adapter_dir,
                    prices_path=root / "configs" / "prices.yaml",
                )
                preds = extractor.predict_cases(
                    eval_slice, arm=f"pilot_{item['alias']}", max_new_tokens=420
                )
                _, agg = score_predictions(eval_slice, preds)
                outcomes.append(
                    PilotOutcome(
                        alias=str(item["alias"]),
                        model_id=model_id,
                        params_b=params_b,
                        precision_mode=precision,
                        peak_train_vram_gb=tr_res.peak_vram_gb,
                        fits_12gb_budget=True,
                        dev_circular_f1=round(agg["circular_field_f1"], 4),
                        dev_obligation_f1=round(agg["obligation_record_f1"], 4),
                        schema_validity=round(agg["schema_validity"], 4),
                        p50_latency_ms=round(agg["p50_latency_ms"], 2),
                    )
                )
            else:
                outcomes.append(
                    PilotOutcome(
                        alias=str(item["alias"]),
                        model_id=model_id,
                        params_b=params_b,
                        precision_mode=precision,
                        peak_train_vram_gb=tr_res.peak_vram_gb,
                        fits_12gb_budget=False,
                        dev_circular_f1=0.0,
                        dev_obligation_f1=0.0,
                        schema_validity=0.0,
                        p50_latency_ms=0.0,
                        error=f"vram_exceeded_{tr_res.peak_vram_gb:.2f}GB",
                    )
                )
        except Exception as exc:
            outcomes.append(
                PilotOutcome(
                    alias=str(item["alias"]),
                    model_id=model_id,
                    params_b=params_b,
                    precision_mode=precision,
                    peak_train_vram_gb=0.0,
                    fits_12gb_budget=False,
                    dev_circular_f1=0.0,
                    dev_obligation_f1=0.0,
                    schema_validity=0.0,
                    p50_latency_ms=0.0,
                    error=str(exc)[:180],
                )
            )
        finally:
            if extractor is not None:
                extractor.unload()
            _clear_cuda()

    out_dir = root / "results" / "pilot_1d"
    out_dir.mkdir(parents=True, exist_ok=True)
    serializable = [vars(o) for o in outcomes]
    (out_dir / "pilot_results.json").write_text(
        json.dumps(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                "vram_ceiling_gb": vram_ceiling_gb,
                "candidates": serializable,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    write_base_model_adr(root / "docs" / "adr" / "0002-base-model.md", outcomes)
    return outcomes


def write_base_model_adr(path: Path, outcomes: list[PilotOutcome]) -> None:
    """Record empirical 12 GB base-model selection ADR."""
    eligible = [o for o in outcomes if o.fits_12gb_budget and o.error is None]
    eligible.sort(
        key=lambda o: (o.dev_obligation_f1, o.schema_validity, -o.p50_latency_ms), reverse=True
    )
    winner = eligible[0] if eligible else None

    lines = [
        "# ADR-0002: 12 GB Base-Model Selection and LoRA/QLoRA Precision Rule",
        "",
        f"- **Status:** Accepted (`{datetime.now(UTC).strftime('%Y-%m-%d')}`)",
        "- **Context:** Select an open base checkpoint fitting local `NVIDIA RTX 3500 Ada 12 GB` (`<= 11.2 GB` training peak VRAM), applying full-precision `bf16` LoRA where weights fit `12 GB` and `4-bit NF4` QLoRA otherwise, evaluated strictly on served weights.",
        "",
        "## Pilot Measurements",
        "",
        "| Alias | Model ID | Params (B) | Precision | Peak VRAM (GB) | Dev Circ F1 | Dev Ob F1 | Schema Valid | p50 ms | Status |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for o in outcomes:
        status = "OK" if o.error is None else o.error
        lines.append(
            f"| `{o.alias}` | `{o.model_id}` | {o.params_b:.1f} | `{o.precision_mode}` | {o.peak_train_vram_gb:.2f} | {o.dev_circular_f1 * 100:.1f}% | {o.dev_obligation_f1 * 100:.1f}% | {o.schema_validity * 100:.1f}% | {o.p50_latency_ms:.1f} | {status} |"
        )
    lines.append("")
    if winner is not None:
        lines.extend(
            [
                "## Decision",
                "",
                f"- **Selected Base Model:** `{winner.model_id}` under `{winner.precision_mode}` (peak VRAM `{winner.peak_train_vram_gb:.2f} GB`, dev Obligation F1 `{winner.dev_obligation_f1 * 100:.1f}%`, schema validity `{winner.schema_validity * 100:.1f}%`).",
                "- **Revisit Trigger:** Re-run pilot if VRAM exceeds `11.5 GB` under longer circular contexts or if a gated model credential becomes available.",
            ]
        )
    else:
        lines.extend(
            [
                "## Decision",
                "",
                "- No eligible GPU candidate succeeded in this pilot run; check `results/pilot_1d/pilot_results.json` for diagnostics.",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
