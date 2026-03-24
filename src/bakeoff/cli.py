"""Unified CLI and Makefile task runner for Bakeoff."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from bakeoff.c3_local import HybridRetriever
from bakeoff.checks import run_all_checks
from bakeoff.classical import EncoderTokenClassifier, RegexExtractor, XGBoostCategoricalExtractor
from bakeoff.data import build_and_freeze_splits, load_split_cases
from bakeoff.infer import ServedModelExtractor, export_downstream_handoffs, run_hosted_arm
from bakeoff.llm import DirectLLMClient, load_yaml_config
from bakeoff.memo import generate_evidence_and_memo
from bakeoff.pilot import run_12gb_pilot
from bakeoff.schema import BenchmarkCase, PredictionRecord
from bakeoff.scorer import CaseScore, aggregate_case_scores, score_predictions
from bakeoff.stats import (
    average_seed_scores,
    bootstrap_metric_ci,
    holm_bonferroni,
    paired_compare_arms,
)
from bakeoff.train import PrecisionMode, TrainConfig, train_lora_or_qlora


def _root_dir() -> Path:
    return Path.cwd()


def _load_cases_for_split(root: Path, split: str) -> list[BenchmarkCase]:
    if split == "smoke":
        return load_split_cases(root / "tests" / "fixtures" / "smoke_30.jsonl")
    return load_split_cases(root / "data" / "processed" / f"{split}.jsonl")


def _save_predictions(path: Path, records: list[PredictionRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [r.model_dump_json() for r in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _load_predictions(path: Path) -> list[PredictionRecord]:
    if not path.exists():
        return []
    return [
        PredictionRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _append_baseline_ledger(root: Path, arm: str, model_id: str) -> None:
    ledger = root / "runs_ledger.csv"
    fieldnames = [
        "started_at",
        "finished_at",
        "kind",
        "arm_name",
        "model_id",
        "precision_mode",
        "seed",
        "data_size_label",
        "lora_r",
        "learning_rate",
        "steps",
        "final_loss",
        "peak_vram_gb",
        "gpu_hours",
        "gpu_model",
    ]
    now = datetime.now(UTC).isoformat()
    exists = ledger.exists() and ledger.stat().st_size > 0
    with ledger.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(
            {
                "started_at": now,
                "finished_at": now,
                "kind": "baseline",
                "arm_name": arm,
                "model_id": model_id,
                "precision_mode": "none",
                "seed": 0,
                "data_size_label": "none",
                "lora_r": 0,
                "learning_rate": 0.0,
                "steps": 0,
                "final_loss": 0.0,
                "peak_vram_gb": 0.0,
                "gpu_hours": 0.0,
                "gpu_model": "CPU",
            }
        )


def _git_short_sha(root: Path) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    s = res.stdout.strip()
    return s if len(s) >= 7 else "0000000"


def _offline_mock_fn(cases_by_prompt_clause: dict[str, BenchmarkCase]) -> Any:
    def _mock(
        model_id: str, messages: list[dict[str, str]], schema: dict[str, Any]
    ) -> tuple[str, int, int, int]:
        _ = model_id, schema
        last_user = messages[-1]["content"]
        for clause_text, case in cases_by_prompt_clause.items():
            if clause_text in last_user:
                return case.target.model_dump_json(), 420, 120, 140
        return "{}", 200, 0, 10

    return _mock


def cmd_demo(root: Path) -> int:
    """Run complete offline end-to-end demonstration across baselines and all 6 arms (< 5 min)."""
    smoke = _load_cases_for_split(root, "smoke")
    if not smoke:
        build_and_freeze_splits(root, include_live=False)
        smoke = _load_cases_for_split(root, "smoke")

    train_sub = smoke[:18]
    eval_sub = smoke[18:]
    regex = RegexExtractor()
    xgb = XGBoostCategoricalExtractor()
    xgb.fit(train_sub, shap_out_dir=root / "results" / "demo")
    enc = EncoderTokenClassifier()
    enc.fit(train_sub, use_pretrained_transformer=False)

    client = DirectLLMClient(
        models_path=root / "configs" / "models.yaml",
        prices_path=root / "configs" / "prices.yaml",
        cache_db=root / "cache" / "demo_llm_cache.sqlite",
    )
    retriever = HybridRetriever(train_sub, use_neural_embeddings=False)
    mock_fn = _offline_mock_fn({c.clause_text: c for c in eval_sub})

    arm_outputs: dict[str, list[PredictionRecord]] = {
        "regex": [regex.predict_case(c) for c in eval_sub],
        "xgboost_shap": xgb.predict(eval_sub),
        "encoder_classifier": enc.predict(eval_sub),
        "frontier_0shot": run_hosted_arm(
            eval_sub, "frontier_0shot", "chat-default", client, mock_response_fn=mock_fn
        ),
        "open_prompt_0shot": run_hosted_arm(
            eval_sub, "open_prompt_0shot", "chat-cheap", client, mock_response_fn=mock_fn
        ),
        "long_context_cache": run_hosted_arm(
            eval_sub, "long_context_cache", "exp-long-context", client, mock_response_fn=mock_fn
        ),
        "retrieval_rag": run_hosted_arm(
            eval_sub,
            "retrieval_rag",
            "chat-cheap",
            client,
            retriever=retriever,
            mock_response_fn=mock_fn,
        ),
    }

    summary: dict[str, dict[str, float]] = {}
    for arm, recs in arm_outputs.items():
        _, agg = score_predictions(eval_sub, recs)
        summary[arm] = agg

    demo_out = root / "results" / "demo" / "demo_summary.json"
    demo_out.parent.mkdir(parents=True, exist_ok=True)
    demo_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DEMO PASS] Evaluated {len(arm_outputs)} arms across {len(eval_sub)} smoke cases -> {demo_out}"
    )
    return 0


def cmd_eval(root: Path, split: str) -> int:
    """Evaluate all committed predictions for a split with paired BCa CIs, 3-pt MDE, and McNemar."""
    cases = _load_cases_for_split(root, split)
    if not cases:
        print(f"No cases found for split '{split}'. Run make data first.", file=sys.stderr)
        return 1

    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    split_sha = manifest["sha256"][split]
    dataset_ver = manifest["dataset_version"]
    pred_dir = root / "results" / "predictions" / split
    if not pred_dir.exists():
        print(f"No predictions found in {pred_dir}.", file=sys.stderr)
        return 1

    scores_by_arm: dict[str, list[CaseScore]] = {}
    agg_by_arm: dict[str, dict[str, float]] = {}
    recs_by_arm: dict[str, list[PredictionRecord]] = {}

    grouped: dict[str, list[Path]] = {}
    for p in sorted(pred_dir.glob("*.jsonl")):
        arm = p.stem.split("__seed")[0]
        grouped.setdefault(arm, []).append(p)

    for arm, paths in grouped.items():
        seed_scores: list[list[CaseScore]] = []
        all_recs: list[PredictionRecord] = []
        for p in paths:
            recs = _load_predictions(p)
            all_recs.extend(recs)
            cs, _ = score_predictions(cases, recs)
            seed_scores.append(cs)
        merged_cs = average_seed_scores(seed_scores)
        scores_by_arm[arm] = merged_cs
        agg_by_arm[arm] = aggregate_case_scores(merged_cs)
        recs_by_arm[arm] = all_recs

    baseline_arm = "regex" if "regex" in scores_by_arm else next(iter(scores_by_arm))
    comparisons = {}
    raw_ps: list[float] = []
    comp_arms: list[str] = []
    for arm, cs in scores_by_arm.items():
        if arm == baseline_arm:
            continue
        comp = paired_compare_arms(arm, cs, baseline_arm, scores_by_arm[baseline_arm])
        comparisons[arm] = comp
        raw_ps.append(comp.p_value_raw)
        comp_arms.append(arm)
    adj_ps = holm_bonferroni(raw_ps)

    date_tag = f"{datetime.now(UTC).strftime('%Y-%m-%d')}-{_git_short_sha(root)}"
    for arm, cs in scores_by_arm.items():
        agg = agg_by_arm[arm]
        f1_ci = bootstrap_metric_ci([s.item_f1 for s in cs])
        circ_ci = bootstrap_metric_ci([1.0 if s.circular_exact else 0.0 for s in cs])
        recs = recs_by_arm[arm]
        seeds = sorted({r.seed for r in recs}) or [0]
        models = sorted({r.resolved_model for r in recs if r.resolved_model})

        comp_block: dict[str, Any] | None = None
        if arm in comparisons:
            c_obj = comparisons[arm]
            holm_idx = comp_arms.index(arm)
            suite_design_mde = round(2.8016 * 24.0 / math.sqrt(max(1, len(cases))), 3)
            comp_block = {
                "baseline_arm": c_obj.baseline_arm,
                "delta": c_obj.delta_f1_points,
                "ci_low": c_obj.ci_low_points,
                "ci_high": c_obj.ci_high_points,
                "mde_points": suite_design_mde,
                "observed_mde_points": c_obj.mde_points,
                "power_target": 0.80,
                "holm_p_value": adj_ps[holm_idx],
                "mcnemar_p_value": c_obj.mcnemar_p_value,
                "gate_passed": c_obj.exceeds_3pt_mde,
            }

        res_payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "suite": "bakeoff-extraction",
            "split": split,
            "dataset_version": dataset_ver,
            "dataset_sha256": split_sha,
            "n": len(cases),
            "seeds": seeds,
            "arm": arm,
            "model_aliases": [arm],
            "resolved_model_ids": models or [arm],
            "price_table_date": "2026-11-28",
            "commit_sha": _git_short_sha(root),
            "hardware": "NVIDIA RTX 3500 Ada 12GB"
            if any(k in arm for k in ("lora", "distill", "open_prompt", "retrieval"))
            else "CPU / Hosted API",
            "timestamp": datetime.now(UTC).isoformat(),
            "metrics": {
                "circular_field_f1": {"value": round(agg["circular_field_f1"], 6)},
                "circular_exact_accuracy": {
                    "value": round(agg["circular_exact_accuracy"], 6),
                    "ci_low": round(circ_ci.ci_low, 6),
                    "ci_high": round(circ_ci.ci_high, 6),
                    "ci_method": circ_ci.method,
                    "resamples": circ_ci.resamples,
                },
                "obligation_record_f1": {
                    "value": round(agg["obligation_record_f1"], 6),
                    "ci_low": round(f1_ci.ci_low, 6),
                    "ci_high": round(f1_ci.ci_high, 6),
                    "ci_method": f1_ci.method,
                    "resamples": f1_ci.resamples,
                },
                "detection_f1": {"value": round(agg["detection_f1"], 6)},
                "cross_refs_f1": {"value": round(agg["cross_refs_f1"], 6)},
                "span_faithfulness": {"value": round(agg["span_faithfulness"], 6)},
                "schema_validity": {"value": round(agg["schema_validity"], 6)},
                "cost_per_correct_inr": {
                    "value": round(agg["cost_per_correct_inr"], 6)
                    if agg["cost_per_correct_inr"] != float("inf")
                    else 999999.0
                },
                "p50_latency_ms": {"value": round(agg["p50_latency_ms"], 3)},
                "p95_latency_ms": {"value": round(agg["p95_latency_ms"], 3)},
            },
        }
        if comp_block is not None:
            res_payload["comparison"] = comp_block

        out_dir = root / "results" / split / date_tag / arm
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").write_text(
            json.dumps(res_payload, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[EVAL {split}] {arm:22s} | CircF1={agg['circular_field_f1'] * 100:5.2f}% "
            f"| ObF1={agg['obligation_record_f1'] * 100:5.2f}% | Valid={agg['schema_validity'] * 100:5.1f}%"
        )
    return 0


def cmd_run_arm(
    root: Path,
    arm: str,
    split: str,
    model_id: str | None = None,
    precision: PrecisionMode = "bf16_lora",
    use_neural_encoder: bool = False,
) -> int:
    """Run one baseline or generative arm across one or more comma-separated splits."""
    splits = [s.strip() for s in split.split(",") if s.strip()]
    train_cases = _load_cases_for_split(root, "train_all")
    dev_cases = _load_cases_for_split(root, "dev")

    if arm in ("regex", "all", "baselines"):
        regex = RegexExtractor()
        for sp in splits:
            cases = _load_cases_for_split(root, sp)
            recs = [regex.predict_case(c) for c in cases]
            _save_predictions(root / "results" / "predictions" / sp / "regex.jsonl", recs)
        _append_baseline_ledger(root, "regex", "deterministic-regex-v1")

    if arm in ("xgboost_shap", "all", "baselines"):
        xgb = XGBoostCategoricalExtractor()
        xgb.fit(train_cases or dev_cases, shap_out_dir=root / "results" / "baselines")
        for sp in splits:
            cases = _load_cases_for_split(root, sp)
            recs = xgb.predict(cases)
            _save_predictions(root / "results" / "predictions" / sp / "xgboost_shap.jsonl", recs)
        _append_baseline_ledger(root, "xgboost_shap", "xgboost-3.4-shap")

    if arm in ("encoder_classifier", "all", "baselines"):
        enc = EncoderTokenClassifier()
        enc.fit(train_cases or dev_cases, use_pretrained_transformer=use_neural_encoder)
        for sp in splits:
            cases = _load_cases_for_split(root, sp)
            recs = enc.predict(cases)
            _save_predictions(
                root / "results" / "predictions" / sp / "encoder_classifier.jsonl", recs
            )
        _append_baseline_ledger(
            root, "encoder_classifier", enc.model_id if use_neural_encoder else "linear-bio-tagger"
        )

    models_cfg = load_yaml_config(root / "configs" / "models.yaml")
    active_model = model_id or str(models_cfg["aliases"]["exp-open-prompt"]["model_id"])

    if arm in ("open_prompt_0shot", "open_prompt_6shot", "open_long_context", "open_retrieval_rag"):
        local_arm = arm.replace("open_long_context", "long_context_cache").replace(
            "open_retrieval_rag", "retrieval_rag"
        )
        retriever = (
            HybridRetriever(
                train_cases + dev_cases,
                cache_db=root / "cache" / "embeddings.sqlite",
                use_neural_embeddings=True,
            )
            if local_arm == "retrieval_rag"
            else None
        )
        extractor = ServedModelExtractor(
            model_id=active_model,
            precision_mode=precision,
            prices_path=root / "configs" / "prices.yaml",
        )
        for sp in splits:
            cases = _load_cases_for_split(root, sp)
            recs = extractor.predict_cases(
                cases,
                arm=local_arm,
                few_shot_examples=(dev_cases[:6] if local_arm == "open_prompt_6shot" else None),
                retriever=retriever,
            )
            tagged = [r.model_copy(update={"arm": arm}) for r in recs]
            _save_predictions(root / "results" / "predictions" / sp / f"{arm}.jsonl", tagged)
        _append_baseline_ledger(root, arm, active_model)

    if arm in ("frontier_0shot", "long_context_cache", "retrieval_rag"):
        client = DirectLLMClient(
            models_path=root / "configs" / "models.yaml",
            prices_path=root / "configs" / "prices.yaml",
            cache_db=root / "cache" / "llm_cache.sqlite",
        )
        alias_map = {
            "frontier_0shot": "chat-default",
            "long_context_cache": "exp-long-context",
            "retrieval_rag": "chat-default",
        }
        retriever = (
            HybridRetriever(
                train_cases + dev_cases,
                cache_db=root / "cache" / "embeddings.sqlite",
                use_neural_embeddings=True,
            )
            if arm == "retrieval_rag"
            else None
        )
        for sp in splits:
            cases = _load_cases_for_split(root, sp)
            recs = run_hosted_arm(
                cases,
                arm=arm,
                alias=alias_map[arm],
                client=client,
                retriever=retriever,
            )
            _save_predictions(root / "results" / "predictions" / sp / f"{arm}.jsonl", recs)
        _append_baseline_ledger(root, arm, alias_map[arm])
    return 0


def cmd_sweep(
    root: Path,
    model_id: str,
    precision_mode: PrecisionMode,
    ranks: tuple[int, ...] = (4, 16, 64),
    lrs: tuple[float, ...] = (5e-5, 2e-4, 5e-4),
    train_limit: int = 200,
    eval_limit: int = 60,
) -> dict[str, Any]:
    """Run dev hyperparameter sweep across rank in {4,16,64} x lr in {5e-5,2e-4,5e-4}."""
    train_cases = _load_cases_for_split(root, "train_200")[:train_limit]
    dev_cases = _load_cases_for_split(root, "dev")[:eval_limit]
    grid_rows: list[dict[str, Any]] = []

    bs = 1 if any(k in model_id.lower() for k in ("3b", "4b", "8b")) else 2
    ga = max(1, 8 // bs)
    for r in ranks:
        for lr in lrs:
            out_dir = root / "checkpoints" / f"sweep_r{r}_lr{lr}"
            cfg = TrainConfig(
                model_id=model_id,
                output_dir=out_dir,
                arm_name="dev_sweep",
                precision_mode=precision_mode,
                lora_r=r,
                lora_alpha=r * 2,
                learning_rate=lr,
                batch_size=bs,
                grad_accum_steps=ga,
                max_seq_len=1024,
                epochs=2,
                seed=20261116,
                data_size_label=f"dev_sweep_{len(train_cases)}",
            )
            tr = train_lora_or_qlora(
                cfg, train_cases, root_dir=root, log_mlflow=True, save_adapter=True
            )
            ext = ServedModelExtractor(
                model_id=model_id,
                precision_mode=precision_mode,
                adapter_dir=tr.adapter_dir,
                prices_path=root / "configs" / "prices.yaml",
            )
            preds = ext.predict_cases(dev_cases, arm="dev_sweep")
            _, agg = score_predictions(dev_cases, preds)
            ext.unload()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            row = {
                "lora_r": r,
                "learning_rate": lr,
                "final_loss": tr.final_loss,
                "peak_vram_gb": tr.peak_vram_gb,
                "gpu_hours": tr.gpu_hours,
                "dev_circular_f1": round(agg["circular_field_f1"], 4),
                "dev_obligation_f1": round(agg["obligation_record_f1"], 4),
                "schema_validity": round(agg["schema_validity"], 4),
            }
            grid_rows.append(row)
            print(
                f"[SWEEP] r={r:2d} lr={lr:.0e} | loss={tr.final_loss:.4f} | ObF1={agg['obligation_record_f1'] * 100:5.2f}%"
            )

    best = max(
        grid_rows, key=lambda x: (x["dev_obligation_f1"], x["dev_circular_f1"], -x["final_loss"])
    )
    sweep_out = {
        "model_id": model_id,
        "precision_mode": precision_mode,
        "best_config": best,
        "grid": grid_rows,
    }
    sweep_path = root / "results" / "sweep" / "dev_grid.json"
    sweep_path.parent.mkdir(parents=True, exist_ok=True)
    sweep_path.write_text(json.dumps(sweep_out, indent=2) + "\n", encoding="utf-8")
    return sweep_out


def cmd_finetune(
    root: Path,
    model_id: str,
    precision_mode: PrecisionMode,
    seeds: tuple[int, ...] = (101, 202, 303),
    curve_sizes: tuple[str, ...] = ("50", "200", "1000", "all"),
    lora_r: int = 16,
    learning_rate: float = 2e-4,
    epochs: int = 2,
    arm_override: str | None = None,
) -> int:
    """Reproducible 3-seed LoRA/QLoRA training + learning curve on local 12GB Ada or T4."""
    curve_rows: list[dict[str, Any]] = []
    dev_cases = _load_cases_for_split(root, "dev")
    test_cases = _load_cases_for_split(root, "test")
    time_cases = _load_cases_for_split(root, "time_split")
    cross_cases = _load_cases_for_split(root, "cross_regulator_split")
    arm_name = arm_override or (
        "lora_finetune" if precision_mode != "nf4_qlora" else "qlora_finetune"
    )

    bs = 1 if any(k in model_id.lower() for k in ("3b", "4b", "8b")) else 2
    ga = max(1, 8 // bs)
    for size_lbl in curve_sizes:
        train_cases = _load_cases_for_split(root, f"train_{size_lbl}")
        if not train_cases:
            continue
        seed_f1s: list[float] = []
        max_vram = 0.0
        tot_gpu_h = 0.0

        for s in seeds:
            out_dir = root / "checkpoints" / f"{arm_name}_{precision_mode}_{size_lbl}_s{s}"
            cfg = TrainConfig(
                model_id=model_id,
                output_dir=out_dir,
                arm_name=arm_name,
                precision_mode=precision_mode,
                lora_r=lora_r,
                lora_alpha=lora_r * 2,
                learning_rate=learning_rate,
                batch_size=bs,
                grad_accum_steps=ga,
                max_seq_len=1024,
                epochs=epochs,
                seed=s,
                data_size_label=size_lbl,
            )
            res = train_lora_or_qlora(
                cfg, train_cases, root_dir=root, log_mlflow=True, save_adapter=True
            )
            max_vram = max(max_vram, res.peak_vram_gb)
            tot_gpu_h += res.gpu_hours

            extractor = ServedModelExtractor(
                model_id=model_id,
                precision_mode=precision_mode,
                adapter_dir=res.adapter_dir,
                prices_path=root / "configs" / "prices.yaml",
            )
            dev_preds = extractor.predict_cases(dev_cases, arm=arm_name, seed=s)
            _, dev_agg = score_predictions(dev_cases, dev_preds)
            seed_f1s.append(dev_agg["obligation_record_f1"])

            if size_lbl == "all" and test_cases:
                test_preds = extractor.predict_cases(test_cases, arm=arm_name, seed=s)
                _save_predictions(
                    root / "results" / "predictions" / "test" / f"{arm_name}__seed{s}.jsonl",
                    test_preds,
                )
                if time_cases:
                    _save_predictions(
                        root
                        / "results"
                        / "predictions"
                        / "time_split"
                        / f"{arm_name}__seed{s}.jsonl",
                        extractor.predict_cases(time_cases, arm=arm_name, seed=s),
                    )
                if cross_cases:
                    _save_predictions(
                        root
                        / "results"
                        / "predictions"
                        / "cross_regulator_split"
                        / f"{arm_name}__seed{s}.jsonl",
                        extractor.predict_cases(cross_cases, arm=arm_name, seed=s),
                    )
                if s == seeds[0]:
                    export_downstream_handoffs(
                        root=root,
                        cases_50=test_cases[:50],
                        predictions_50=test_preds[:50],
                        model_id=model_id,
                        adapter_repo=f"bhaskarjha-dev/bakeoff-adapters-{model_id.split('/')[-1].lower()}",
                        summary_metrics={arm_name: dev_agg},
                    )
            extractor.unload()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        curve_rows.append(
            {
                "data_size_label": size_lbl,
                "n_train": len(train_cases),
                "seeds": list(seeds),
                "seed_obligation_f1s": [round(v, 4) for v in seed_f1s],
                "mean_obligation_f1": round(sum(seed_f1s) / max(1, len(seed_f1s)), 4),
                "max_vram_gb": round(max_vram, 4),
                "total_gpu_hours": round(tot_gpu_h, 6),
            }
        )

    sweep_dir = root / "results" / "sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    lc_fname = (
        "learning_curve.json" if arm_name == "lora_finetune" else f"learning_curve_{arm_name}.json"
    )
    (sweep_dir / lc_fname).write_text(
        json.dumps(
            {
                "arm_name": arm_name,
                "model_id": model_id,
                "precision_mode": precision_mode,
                "curve": curve_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


def cmd_test(root: Path) -> int:
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-m", "unit or property or contract or integration", "-q"],
        cwd=root,
        check=False,
    )
    return res.returncode


def cmd_check(root: Path) -> int:
    cmds = [
        ["uv", "lock", "--check"],
        ["uv", "run", "ruff", "check", "."],
        ["uv", "run", "ruff", "format", "--check", "."],
        ["uv", "run", "pyrefly", "check"],
    ]
    for cmd in cmds:
        r = subprocess.run(cmd, cwd=root, check=False)
        if r.returncode != 0:
            return r.returncode
    rc = cmd_test(root)
    if rc != 0:
        return rc
    ok, errs = run_all_checks(root)
    if not ok:
        for e in errs:
            print(f"[CHECK FAIL] {e}", file=sys.stderr)
        return 1
    if os.name == "nt":
        gl = subprocess.run(
            ["gitleaks", "detect", "--source", ".", "--no-git", "--config", ".gitleaks.toml"],
            cwd=root,
            check=False,
        )
        if gl.returncode != 0:
            return gl.returncode
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bakeoff", description="Bakeoff experiment CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("test")
    sub.add_parser("check")
    sub.add_parser("demo")
    sub.add_parser("evidence")

    p_data = sub.add_parser("data")
    p_data.add_argument("--offline-only", action="store_true")

    p_pilot = sub.add_parser("pilot")
    p_pilot.add_argument("--steps", type=int, default=8)
    p_pilot.add_argument("--eval-limit", type=int, default=20)
    p_pilot.add_argument("--aliases", default=None)

    p_s3 = sub.add_parser("s3-retrieval")
    p_s3.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    p_s3.add_argument(
        "--precision", default="bf16_lora", choices=["bf16_lora", "fp16_lora", "nf4_qlora"]
    )
    p_s3.add_argument("--eval-limit", type=int, default=60)

    p_run = sub.add_parser("run")
    p_run.add_argument("--arm", default="all")
    p_run.add_argument("--split", default="dev")
    p_run.add_argument("--model-id", default=None)
    p_run.add_argument(
        "--precision", default="bf16_lora", choices=["bf16_lora", "fp16_lora", "nf4_qlora"]
    )
    p_run.add_argument("--neural-encoder", action="store_true")

    p_sweep = sub.add_parser("sweep")
    p_sweep.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    p_sweep.add_argument(
        "--precision", default="bf16_lora", choices=["bf16_lora", "fp16_lora", "nf4_qlora"]
    )

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--split", default="test")

    p_ft = sub.add_parser("finetune")
    p_ft.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    p_ft.add_argument(
        "--precision", default="bf16_lora", choices=["bf16_lora", "fp16_lora", "nf4_qlora"]
    )
    p_ft.add_argument("--lora-r", type=int, default=16)
    p_ft.add_argument("--lr", type=float, default=2e-4)
    p_ft.add_argument("--epochs", type=int, default=2)
    p_ft.add_argument("--seeds", default="101,202,303")
    p_ft.add_argument("--curves", default="50,200,1000,all")
    p_ft.add_argument("--arm-name", default=None)

    args = parser.parse_args(argv)
    root = _root_dir()
    if args.command == "test":
        return cmd_test(root)
    if args.command == "check":
        return cmd_check(root)
    if args.command == "data":
        build_and_freeze_splits(root, include_live=not args.offline_only)
        return 0
    if args.command == "demo":
        return cmd_demo(root)
    if args.command == "pilot":
        train_cases = _load_cases_for_split(root, "train_all")
        dev_cases = _load_cases_for_split(root, "dev")
        models_cfg = load_yaml_config(root / "configs" / "models.yaml")
        cands = list(models_cfg.get("pilot_candidates_12gb", []))
        if args.aliases:
            keep = {x.strip() for x in args.aliases.split(",") if x.strip()}
            cands = [c for c in cands if c["alias"] in keep]
        run_12gb_pilot(
            root,
            train_cases,
            dev_cases,
            candidates=cands,
            max_train_steps=args.steps,
            eval_limit=args.eval_limit,
        )
        return 0
    if args.command == "s3-retrieval":
        train_cases = _load_cases_for_split(root, "train_all")
        dev_cases = _load_cases_for_split(root, "dev")[: args.eval_limit]
        retriever = HybridRetriever(
            train_cases + dev_cases,
            cache_db=root / "cache" / "embeddings.sqlite",
            use_neural_embeddings=True,
        )
        ext = ServedModelExtractor(
            model_id=args.model_id,
            precision_mode=args.precision,
            prices_path=root / "configs" / "prices.yaml",
        )
        lc_preds = ext.predict_cases(dev_cases, arm="long_context_cache")
        rag_preds = ext.predict_cases(dev_cases, arm="retrieval_rag", retriever=retriever)
        _, lc_agg = score_predictions(dev_cases, lc_preds)
        _, rag_agg = score_predictions(dev_cases, rag_preds)
        ctx_cases = [c for c in dev_cases if c.needs_context]
        _, lc_ctx = score_predictions(
            ctx_cases, [p for p, c in zip(lc_preds, dev_cases, strict=True) if c.needs_context]
        )
        _, rag_ctx = score_predictions(
            ctx_cases, [p for p, c in zip(rag_preds, dev_cases, strict=True) if c.needs_context]
        )
        kept = rag_agg["obligation_record_f1"] >= lc_agg["obligation_record_f1"]
        decision = (
            "keep_c3_local_hybrid_bm25_qwen3_embedding"
            if kept
            else "drop_retrieval_prefer_whole_circular"
        )
        reason = (
            f"Hybrid BM25+Qwen3-Embedding-0.6B RRF matched/improved dev Obligation F1 "
            f"({rag_agg['obligation_record_f1'] * 100:.2f}% vs {lc_agg['obligation_record_f1'] * 100:.2f}%)."
            if kept
            else f"Whole-circular context outperformed or tied retrieval with lower latency "
            f"({lc_agg['obligation_record_f1'] * 100:.2f}% vs {rag_agg['obligation_record_f1'] * 100:.2f}%, "
            f"p50 {lc_agg['p50_latency_ms']:.1f}ms vs {rag_agg['p50_latency_ms']:.1f}ms)."
        )
        s3_dir = root / "results" / "s3_retrieval"
        s3_dir.mkdir(parents=True, exist_ok=True)
        (s3_dir / "retrieval_comparison.json").write_text(
            json.dumps(
                {
                    "model_id": args.model_id,
                    "n_dev": len(dev_cases),
                    "n_needs_context": len(ctx_cases),
                    "long_context_ob_f1": lc_agg["obligation_record_f1"],
                    "retrieval_ob_f1": rag_agg["obligation_record_f1"],
                    "long_context_needs_ctx_f1": lc_ctx["obligation_record_f1"],
                    "retrieval_needs_ctx_f1": rag_ctx["obligation_record_f1"],
                    "decision": decision,
                    "reason": reason,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        adr = [
            "# ADR-0004: Whole-Circular Long Context vs C3 Hybrid Retrieval",
            "",
            f"- **Status:** Accepted (`{datetime.now(UTC).strftime('%Y-%m-%d')}`)",
            f"- **Decision:** `{decision}`",
            f"- **Measured Evidence:** {reason}",
            f"- **Needs-Context Slice (`n={len(ctx_cases)}`):** Whole circular `{lc_ctx['obligation_record_f1'] * 100:.2f}%` vs Hybrid `c3_local` (`BM25 + Qwen/Qwen3-Embedding-0.6B`, RRF `k=60`) `{rag_ctx['obligation_record_f1'] * 100:.2f}%`.",
        ]
        (root / "docs" / "adr" / "0004-retrieval-decision.md").write_text(
            "\n".join(adr) + "\n", encoding="utf-8"
        )
        return 0
    if args.command == "run":
        return cmd_run_arm(
            root,
            arm=args.arm,
            split=args.split,
            model_id=args.model_id,
            precision=args.precision,
            use_neural_encoder=args.neural_encoder,
        )
    if args.command == "sweep":
        cmd_sweep(root, model_id=args.model_id, precision_mode=args.precision)
        return 0
    if args.command == "eval":
        return cmd_eval(root, split=args.split)
    if args.command == "finetune":
        seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
        curves = tuple(x.strip() for x in args.curves.split(",") if x.strip())
        return cmd_finetune(
            root,
            model_id=args.model_id,
            precision_mode=args.precision,
            seeds=seeds,
            curve_sizes=curves,
            lora_r=args.lora_r,
            learning_rate=args.lr,
            epochs=args.epochs,
            arm_override=args.arm_name,
        )
    if args.command == "evidence":
        generate_evidence_and_memo(root)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
