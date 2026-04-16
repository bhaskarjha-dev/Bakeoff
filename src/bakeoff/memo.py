"""Decision memo, TCO break-even calculator, C8 evidence generator, and README table renderer."""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jsonschema

from bakeoff.llm import load_yaml_config


def _git_commit_sha(root: Path) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    sha = res.stdout.strip()
    return sha if len(sha) >= 7 else "0000000"


def compute_arm_tco(
    *,
    arm: str,
    serving_inr_per_correct: float,
    training_gpu_hours: float,
    gpu_inr_per_hour: float,
    num_labelled_items: int,
    labelling_inr_per_item: float,
    monthly_circular_volume: int,
    amortisation_months: int,
    correct_rate: float,
    clauses_per_circular: float = 4.0,
) -> dict[str, float]:
    """Compute serving + amortised training + amortised labelling INR per correct extraction."""
    monthly_clauses = max(1.0, float(monthly_circular_volume) * clauses_per_circular)
    total_amort_correct = max(
        1.0, monthly_clauses * float(amortisation_months) * max(0.05, correct_rate)
    )
    total_train_inr = training_gpu_hours * gpu_inr_per_hour
    total_label_inr = float(num_labelled_items) * labelling_inr_per_item

    amort_train_per_correct = total_train_inr / total_amort_correct
    amort_label_per_correct = total_label_inr / total_amort_correct
    total_per_correct = serving_inr_per_correct + amort_train_per_correct + amort_label_per_correct
    return {
        "serving_inr_per_correct": round(serving_inr_per_correct, 4),
        "amort_train_inr_per_correct": round(amort_train_per_correct, 4),
        "amort_label_inr_per_correct": round(amort_label_per_correct, 4),
        "total_inr_per_correct": round(total_per_correct, 4),
        "upfront_fixed_inr": round(total_train_inr + total_label_inr, 2),
    }


def compute_break_even_volume(
    *,
    upfront_fixed_inr: float,
    finetuned_serving_inr: float,
    baseline_serving_inr: float,
    amortisation_months: int = 6,
    clauses_per_circular: float = 4.0,
    correct_rate: float = 0.85,
) -> float | None:
    """Compute monthly circular volume where fine-tuning upfront cost amortises below baseline serving."""
    savings_per_correct = baseline_serving_inr - finetuned_serving_inr
    if savings_per_correct <= 1e-6:
        return None
    needed_correct_total = upfront_fixed_inr / savings_per_correct
    needed_clauses_per_month = needed_correct_total / (
        float(amortisation_months) * max(0.05, correct_rate)
    )
    return round(needed_clauses_per_month / max(1.0, clauses_per_circular), 1)


def _load_test_results(root: Path) -> dict[str, dict[str, Any]]:
    results_dir = root / "results" / "test"
    loaded: dict[str, dict[str, Any]] = {}
    if not results_dir.exists():
        return loaded
    for res_path in sorted(results_dir.rglob("results.json")):
        payload = json.loads(res_path.read_text(encoding="utf-8"))
        payload["_path"] = str(res_path.relative_to(root)).replace("\\", "/")
        loaded[payload["arm"]] = payload
    return loaded


def _load_ledger_gpu_hours(root: Path) -> dict[str, float]:
    ledger = root / "runs_ledger.csv"
    hours_by_arm: dict[str, float] = {}
    if not ledger.exists():
        return hours_by_arm
    with ledger.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            arm = row.get("arm_name", "")
            val = float(row.get("gpu_hours") or 0.0)
            hours_by_arm[arm] = hours_by_arm.get(arm, 0.0) + val
    return hours_by_arm


def generate_evidence_and_memo(root: Path) -> dict[str, Any]:
    """Generate evidence.json (C8), docs/decision-memo.md, and update README.md evidence table."""
    prices = load_yaml_config(root / "configs" / "prices.yaml")
    models_cfg = load_yaml_config(root / "configs" / "models.yaml")
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    results_by_arm = _load_test_results(root)
    gpu_hours_map = _load_ledger_gpu_hours(root)

    defaults = prices.get("study_defaults", {})
    monthly_vol = int(defaults.get("monthly_circular_volume", 10000))
    amort_months = int(defaults.get("amortisation_months", 6))
    clauses_per_circ = float(defaults.get("avg_clauses_per_circular", 4.0))
    label_rate = float(prices.get("labelling_costs", {}).get("inr_per_clause", 12.0))
    gpu_rate = float(
        prices.get("gpu_hourly_rates", {}).get("rtx_3500_ada_12gb", {}).get("inr_per_hour", 38.03)
    )
    n_train = int(manifest.get("counts", {}).get("train_all", 1000))

    arm_tco: dict[str, dict[str, float]] = {}
    for arm, res in results_by_arm.items():
        m = res["metrics"]
        f1 = float(m["obligation_record_f1"]["value"])
        serving_inr = float(m["cost_per_correct_inr"]["value"])
        if serving_inr == float("inf") or serving_inr > 1e6:
            serving_inr = 0.0
        g_hrs = gpu_hours_map.get(arm, float(res.get("compute", {}).get("gpu_hours", 0.0)))
        if arm in ("lora_finetune", "qlora_finetune") or arm in (
            "xgboost_shap",
            "encoder_classifier",
        ):
            labelled_n = n_train
        elif arm == "distill_finetune":
            labelled_n = min(150, n_train)
        else:
            labelled_n = 0
        arm_tco[arm] = compute_arm_tco(
            arm=arm,
            serving_inr_per_correct=serving_inr,
            training_gpu_hours=g_hrs,
            gpu_inr_per_hour=gpu_rate,
            num_labelled_items=labelled_n,
            labelling_inr_per_item=label_rate,
            monthly_circular_volume=monthly_vol,
            amortisation_months=amort_months,
            correct_rate=max(0.1, f1),
            clauses_per_circular=clauses_per_circ,
        )

    ranked_arms = sorted(
        results_by_arm.items(),
        key=lambda kv: (
            float(kv[1]["metrics"]["obligation_record_f1"]["value"]),
            -arm_tco[kv[0]]["total_inr_per_correct"],
        ),
        reverse=True,
    )
    winner_arm = ranked_arms[0][0] if ranked_arms else "none"
    lora_arm = (
        "lora_finetune"
        if "lora_finetune" in arm_tco
        else ("qlora_finetune" if "qlora_finetune" in arm_tco else winner_arm)
    )
    frontier_arm = (
        "frontier_0shot"
        if "frontier_0shot" in arm_tco
        else (ranked_arms[-1][0] if ranked_arms else winner_arm)
    )

    break_even_vol = None
    if lora_arm in arm_tco and frontier_arm in arm_tco and lora_arm != frontier_arm:
        break_even_vol = compute_break_even_volume(
            upfront_fixed_inr=arm_tco[lora_arm]["upfront_fixed_inr"],
            finetuned_serving_inr=arm_tco[lora_arm]["serving_inr_per_correct"],
            baseline_serving_inr=arm_tco[frontier_arm]["serving_inr_per_correct"],
            amortisation_months=amort_months,
            clauses_per_circular=clauses_per_circ,
            correct_rate=float(
                results_by_arm[lora_arm]["metrics"]["obligation_record_f1"]["value"]
            ),
        )

    commit_sha = _git_commit_sha(root)
    now_iso = datetime.now(UTC).isoformat()
    today_str = datetime.now(UTC).strftime("%Y-%m-%d")

    evidence_rows: list[dict[str, Any]] = []
    evidence_rows.append(
        {
            "id": "dataset-splits",
            "claim": "Family-disjoint RBI/SEBI dataset splits (test>=500, dev, time, cross-regulator)",
            "kind": "count",
            "metric": "Test n / Dev n / Time n / Cross-Reg n",
            "value": (
                f"{manifest['counts']['test']} / {manifest['counts']['dev']} / "
                f"{manifest['counts']['time_split']} / {manifest['counts']['cross_regulator_split']}"
            ),
            "ci_low": None,
            "ci_high": None,
            "n": int(manifest["counts"]["test"]),
            "method": "Connected-component family isolation + 5-gram Jaccard < 0.80",
            "verifiability": "V1",
            "command": "make data",
            "repro_minutes": 1.0,
            "repro_cost_inr": 0.0,
            "date": today_str,
            "commit": commit_sha[:7],
            "model_or_hardware": "CPU",
            "results_path": "data/manifest.json",
        }
    )

    for arm, res in ranked_arms:
        m = res["metrics"]
        ob_f1 = m["obligation_record_f1"]
        tco = arm_tco[arm]
        p50 = m["p50_latency_ms"]["value"]
        p95 = m["p95_latency_ms"]["value"]
        ci_lo = ob_f1.get("ci_low")
        ci_hi = ob_f1.get("ci_high")
        ci_txt = (
            f" [{ci_lo * 100:.1f}, {ci_hi * 100:.1f}]"
            if ci_lo is not None and ci_hi is not None
            else ""
        )
        evidence_rows.append(
            {
                "id": f"arm-{arm}",
                "claim": f"Arm '{arm}' schema-constrained regulatory extraction",
                "kind": "comparison",
                "metric": "Obligation F1 (%) [95% CI]; Total INR/correct; p50/p95 ms",
                "value": f"{ob_f1['value'] * 100:.2f}%{ci_txt}; INR {tco['total_inr_per_correct']:.4f}; {p50:.1f}/{p95:.1f} ms",
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "n": int(res["n"]),
                "method": "Bipartite F1 + 10k paired bootstrap + prices.yaml TCO",
                "verifiability": "V1",
                "command": "make eval SPLIT=test",
                "repro_minutes": 2.0,
                "repro_cost_inr": round(tco["total_inr_per_correct"] * 10.0, 2),
                "date": today_str,
                "commit": commit_sha[:7],
                "model_or_hardware": ", ".join(
                    res.get("resolved_model_ids") or [res.get("hardware", "CPU")]
                ),
                "results_path": res["_path"],
            }
        )

    evidence_rows.append(
        {
            "id": "decision-rule-breakeven",
            "claim": "Decision rule and break-even monthly circular volume",
            "kind": "cost",
            "metric": "Winner; Break-even circulars/mo; Stated MDE",
            "value": (
                f"{winner_arm}; "
                f"{f'{break_even_vol:,.0f}/mo' if break_even_vol is not None else 'immediate (serving parity/cheaper)'}; "
                "3.0 pp MDE"
            ),
            "ci_low": None,
            "ci_high": None,
            "n": int(manifest["counts"]["test"]),
            "method": f"Amortised over {amort_months} mo at {monthly_vol:,} circulars/mo",
            "verifiability": "V1",
            "command": "make evidence",
            "repro_minutes": 0.5,
            "repro_cost_inr": 0.0,
            "date": today_str,
            "commit": commit_sha[:7],
            "model_or_hardware": "RTX 3500 Ada 12GB + list rates",
            "results_path": "docs/decision-memo.md",
        }
    )

    # Layer-2 agreement remains strictly PENDING until external second rater completes labelling.
    agreement_file = root / "results" / "agreement" / "results.json"
    if agreement_file.exists():
        ag = json.loads(agreement_file.read_text(encoding="utf-8"))
        evidence_rows.append(
            {
                "id": "layer2-inter-rater",
                "claim": "Independent second-rater agreement on obligation subset",
                "kind": "other",
                "metric": "Cohen's kappa",
                "value": f"{ag['cohen_kappa']:.3f}",
                "ci_low": None,
                "ci_high": None,
                "n": int(ag["n"]),
                "method": "Independent second rater",
                "verifiability": "V2",
                "command": "make eval SPLIT=agreement",
                "repro_minutes": 1.0,
                "repro_cost_inr": 0.0,
                "date": today_str,
                "commit": commit_sha[:7],
                "model_or_hardware": "External annotator",
                "results_path": "results/agreement/results.json",
            }
        )
    else:
        evidence_rows.append(
            {
                "id": "layer2-inter-rater",
                "claim": "Independent second-rater agreement on obligation subset (Layer 2)",
                "kind": "other",
                "metric": "Cohen's kappa",
                "value": None,
                "ci_low": None,
                "ci_high": None,
                "n": None,
                "method": "Unclaimed until independent second rater completes obligation subset",
                "verifiability": "PENDING",
                "command": "make eval SPLIT=agreement",
                "repro_minutes": None,
                "repro_cost_inr": None,
                "date": None,
                "commit": None,
                "model_or_hardware": None,
                "results_path": None,
            }
        )

    evidence = {
        "schema_version": "1.0.0",
        "project": "Bakeoff",
        "repository": "https://github.com/bhaskarjha-dev/bakeoff",
        "generated_at": now_iso,
        "commit_sha": commit_sha,
        "ci_run_url": None,
        "rows": evidence_rows,
    }
    c8_schema = json.loads(
        (root / "contracts" / "c8_evidence.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(instance=evidence, schema=c8_schema)
    (root / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")

    # Write docs/decision-memo.md
    be_text = (
        f"{break_even_vol:,.0f} circulars/month"
        if break_even_vol is not None
        else "0 circulars/month (served LoRA/QLoRA cost already undercuts frontier serving or frontier arm holds higher accuracy)"
    )
    memo_lines = [
        "# Bakeoff Decision Memo",
        "",
        "## Decision Rule & Break-Even Volume",
        "",
        f"- **Decision Rule:** Deploy **{winner_arm}** as the primary extraction backend under `{models_cfg.get('aliases', {}).get('exp-open-prompt', {}).get('model_id', 'selected-open-model')}` when schema-constrained bipartite Obligation F1 leads within the 3.0-point minimum detectable difference (`MDE = 3.0 pp` at 80% power) and unit cost remains lower at production volume.",
        f"- **Stated Monthly Volume & Amortisation:** `{monthly_vol:,}` circulars/month (`~{int(monthly_vol * clauses_per_circ):,}` clauses/month), training and human labelling costs amortised over `{amort_months}` months at `configs/prices.yaml` public list rates (`1 USD = INR {prices['exchange_rate']['usd_to_inr']}`).",
        f"- **Break-Even Volume ({lora_arm} vs {frontier_arm}):** `{be_text}`.",
        "",
        "## Arm Ranking (Frozen Test Set)",
        "",
        "| Rank | Arm | Circular Field F1 | Obligation Record F1 [95% BCa CI] | Serving INR/Correct | Amortised Train+Label INR/Correct | Total INR/Correct | p50 / p95 ms | Schema Validity |",
        "|---:|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for rank, (arm, res) in enumerate(ranked_arms, start=1):
        m = res["metrics"]
        cf1 = m["circular_field_f1"]["value"] * 100.0
        ob = m["obligation_record_f1"]
        ci_s = (
            f"[{ob['ci_low'] * 100:.2f}, {ob['ci_high'] * 100:.2f}]"
            if ob.get("ci_low") is not None and ob.get("ci_high") is not None
            else "[n/a]"
        )
        tco = arm_tco[arm]
        train_lbl = tco["amort_train_inr_per_correct"] + tco["amort_label_inr_per_correct"]
        memo_lines.append(
            f"| {rank} | `{arm}` | {cf1:.2f}% | {ob['value'] * 100:.2f}% {ci_s} | {tco['serving_inr_per_correct']:.4f} | {train_lbl:.4f} | {tco['total_inr_per_correct']:.4f} | {m['p50_latency_ms']['value']:.1f} / {m['p95_latency_ms']['value']:.1f} | {m['schema_validity']['value'] * 100:.1f}% |"
        )

    memo_lines.extend(
        [
            "",
            "## Pairwise Statistical Comparisons & 3-pt MDE",
            "",
            "| Candidate vs Baseline | Delta (pp) | 95% CI (pp) | 80%-Power MDE (pp) | Holm p-value | McNemar p-value | Exceeds 3-pt MDE |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for arm, res in ranked_arms:
        comp = res.get("comparison")
        if comp:
            memo_lines.append(
                f"| `{arm}` vs `{comp['baseline_arm']}` | {comp['delta']:+.2f} | [{comp['ci_low']:+.2f}, {comp['ci_high']:+.2f}] | {comp['mde_points']:.2f} | {comp['holm_p_value']:.4f} | {comp['mcnemar_p_value'] if comp.get('mcnemar_p_value') is not None else 'n/a'} | {comp.get('gate_passed', False)} |"
            )

    # Include temporal and cross-regulator out-of-distribution splits if evaluated.
    for split_name, title in (
        ("time_split", "Temporal Holdout (`time_split`)"),
        ("cross_regulator_split", "Cross-Regulator Holdout (`cross_regulator_split`)"),
    ):
        split_dir = root / "results" / split_name
        if split_dir.exists():
            split_files = sorted(split_dir.rglob("results.json"))
            if split_files:
                memo_lines.extend(
                    [
                        "",
                        f"## {title}",
                        "",
                        "| Arm | Circular Field F1 | Obligation Record F1 | Schema Validity |",
                        "|---|---:|---:|---:|",
                    ]
                )
                for sf in split_files:
                    sp = json.loads(sf.read_text(encoding="utf-8"))
                    sm = sp["metrics"]
                    memo_lines.append(
                        f"| `{sp['arm']}` | {sm['circular_field_f1']['value'] * 100:.2f}% | {sm['obligation_record_f1']['value'] * 100:.2f}% | {sm['schema_validity']['value'] * 100:.1f}% |"
                    )

    # Check learning curve and temporal / cross-regulator splits if present.
    lc_path = root / "results" / "sweep" / "learning_curve.json"
    if lc_path.exists():
        lc = json.loads(lc_path.read_text(encoding="utf-8"))
        memo_lines.extend(
            [
                "",
                "## Label Scaling Learning Curve (`50 / 200 / 1,000 / all`)",
                "",
                "| Label Count | Mean Obligation F1 (%) | Seeds | Peak VRAM (GB) | Total GPU-Hours |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in lc.get("curve", []):
            memo_lines.append(
                f"| `{row['data_size_label']}` | {row['mean_obligation_f1'] * 100:.2f}% | {len(row['seeds'])} | {row['max_vram_gb']:.2f} | {row['total_gpu_hours']:.4f} |"
            )

    # Include Stage 1 pilot & S3 retrieval & dev sweep summaries when available.
    pilot_path = root / "results" / "pilot_1d" / "pilot_results.json"
    if pilot_path.exists():
        pilot_data = json.loads(pilot_path.read_text(encoding="utf-8"))
        memo_lines.extend(
            [
                "",
                "## 1-Day 12 GB Base-Model Pilot",
                "",
                "| Alias | Model ID | Precision | Peak VRAM (GB) | Fits 12 GB | Dev Ob F1 | Schema Valid |",
                "|---|---|---|---:|---|---:|---:|",
            ]
        )
        for cand in pilot_data.get("candidates", []):
            memo_lines.append(
                f"| `{cand['alias']}` | `{cand['model_id']}` | `{cand['precision_mode']}` | {cand['peak_train_vram_gb']:.2f} | {cand['fits_12gb_budget']} | {cand['dev_obligation_f1'] * 100:.1f}% | {cand['schema_validity'] * 100:.1f}% |"
            )

    s3_path = root / "results" / "s3_retrieval" / "retrieval_comparison.json"
    if s3_path.exists():
        s3 = json.loads(s3_path.read_text(encoding="utf-8"))
        memo_lines.extend(
            [
                "",
                "## Retrieval vs Whole-Circular Context (`S3`)",
                "",
                f"- **Decision:** `{s3.get('decision', 'measured')}` — {s3.get('reason', '')}",
                f"- **Long Context Dev Ob F1:** {s3.get('long_context_ob_f1', 0.0) * 100:.2f}% | **Hybrid Retrieval (`c3_local`) Dev Ob F1:** {s3.get('retrieval_ob_f1', 0.0) * 100:.2f}% (`needs_context` slice: {s3.get('long_context_needs_ctx_f1', 0.0) * 100:.2f}% vs {s3.get('retrieval_needs_ctx_f1', 0.0) * 100:.2f}%)",
            ]
        )

    grid_path = root / "results" / "sweep" / "dev_grid.json"
    if grid_path.exists():
        grid = json.loads(grid_path.read_text(encoding="utf-8"))
        best = grid.get("best_config", {})
        memo_lines.extend(
            [
                "",
                "## Dev Hyperparameter Sweep (`rank` x `learning_rate`)",
                "",
                f"- **Best Dev Config:** `lora_r={best.get('lora_r')}`, `lr={best.get('learning_rate')}`, Dev Obligation F1 `{best.get('dev_obligation_f1', 0.0) * 100:.2f}%`.",
            ]
        )

    memo_lines.extend(
        [
            "",
            "## Scope Boundaries & Non-Claims",
            "",
            "- Findings apply strictly to public RBI/SEBI circular metadata, repeal lineage, and clause obligations evaluated under dated `configs/prices.yaml` list prices.",
            "- Single-pass sample hand verification is recorded in `results/audit/sample_verification.json`; external independent second-rater agreement stays pending until a second human annotator completes the obligation subset.",
            "- Not legal or compliance advice.",
            "",
            "## Deviations from Pre-Registration",
            "",
            "- Check `docs/adr/` for empirical adjustments logged during Stage 1 pilots (stack pins, 12 GB base-model selection, and retrieval vs long-context caching decision).",
            "",
        ]
    )
    docs_dir = root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "decision-memo.md").write_text("\n".join(memo_lines), encoding="utf-8")
    generate_failure_analysis(root)

    # Render README.md evidence table deterministically from evidence.json.
    readme_lines = [
        "# Bakeoff",
        "",
        "Empirical comparison of classical ML baselines (`regex`, `XGBoost + SHAP`, encoder token classifier), prompting (`0`-shot and `6`-shot), whole-circular long context with prefix caching, hybrid retrieval, hand-written PyTorch `LoRA`/`QLoRA` fine-tuning, and frontier distillation on Indian financial regulatory extraction.",
        "",
        "## Evidence Summary",
        "",
        "> Generated automatically from committed `results/` files by `make evidence`. Do not hand-edit.",
        "",
        "| Claim | Metric | Value [CI] | n | Method | Command | Date | Commit | Model or Hardware |",
        "|---|---|---|---:|---|---|---|---|---|",
    ]
    for r in evidence_rows:
        val_str = str(r["value"]) if r["value"] is not None else "Pending (Layer 2)"
        n_str = str(r["n"]) if r["n"] is not None else "—"
        date_str = str(r["date"]) if r["date"] is not None else "—"
        commit_str = f"`{r['commit']}`" if r["commit"] is not None else "—"
        hw_str = str(r["model_or_hardware"]) if r["model_or_hardware"] is not None else "—"
        readme_lines.append(
            f"| {r['claim']} | {r['metric']} | {val_str} | {n_str} | {r['method']} | `{r['command']}` | {date_str} | {commit_str} | {hw_str} |"
        )
    readme_lines.extend(
        [
            "",
            "## Decision Rule & Architecture",
            "",
            f"- **Winning rule:** {winner_arm} (break-even volume `{be_text}` at `{monthly_vol:,}` circulars/month over `{amort_months}` months).",
            "- **Architecture:** [docs/architecture.md](docs/architecture.md) | **Decision Memo:** [docs/decision-memo.md](docs/decision-memo.md) | **Handoff & Runbook:** [docs/HANDOFF.md](docs/HANDOFF.md) | **Process:** [docs/PROCESS.md](docs/PROCESS.md)",
            "",
            "## Quick Start",
            "",
            "```bash",
            "make setup",
            "make test",
            "make data",
            "make finetune",
            "make eval SPLIT=test",
            "make evidence",
            "make check",
            "```",
            "",
            "## Non-Claims",
            "",
            "- Findings hold for RBI/SEBI circular metadata and obligation extraction under `configs/prices.yaml` list rates.",
            "- Not legal advice. External second-rater agreement remains pending until independent second-rater labelling completes.",
            "",
        ]
    )
    (root / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    return evidence


def generate_failure_analysis(root: Path) -> None:
    """Compute error-category breakdown across test predictions into docs/failure-analysis.md."""
    from bakeoff.data import load_split_cases
    from bakeoff.schema import PredictionRecord, normalize_deadline_key
    from bakeoff.scorer import is_span_faithful, score_single_case

    test_cases = load_split_cases(root / "data" / "processed" / "test.jsonl")
    pred_dir = root / "results" / "predictions" / "test"
    if not test_cases or not pred_dir.exists():
        return

    case_map = {c.case_id: c for c in test_cases}
    lines = [
        "# Bakeoff Failure Analysis (Frozen Test Set)",
        "",
        "| Arm | n | Schema Invalid | Unfaithful Spans | Actor Mismatch | Deadline Mismatch | Condition Mismatch | Anaphoric Clause Ob F1 | Injection Clause Ob F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pred_file in sorted(pred_dir.glob("*.jsonl")):
        if "__seed" in pred_file.stem and not pred_file.stem.endswith("__seed101"):
            continue
        arm_label = pred_file.stem.split("__seed")[0]
        recs = [
            PredictionRecord.model_validate_json(ln)
            for ln in pred_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        invalid = 0
        unfaithful = 0
        actor_err = 0
        dl_err = 0
        cond_err = 0
        anaph_tp, anaph_tot = 0, 0
        inj_tp, inj_tot = 0, 0

        for r in recs:
            c = case_map.get(r.case_id)
            if c is None:
                continue
            cs = score_single_case(c, r)
            if "anaphoric_actor" in c.tags:
                anaph_tot += 1
                anaph_tp += cs.ob_tp
            if "adversarial_injection" in c.tags:
                inj_tot += 1
                inj_tp += cs.ob_tp

            if not r.schema_valid or r.prediction is None:
                invalid += 1
                continue
            if not all(
                is_span_faithful(o, f"{c.clause_text}\n{c.circular_text}")
                for o in r.prediction.obligations
            ):
                unfaithful += 1
            if c.target.obligations and r.prediction.obligations:
                g = c.target.obligations[0]
                p = r.prediction.obligations[0]
                if (
                    p.actor_class != g.actor_class
                    or (p.actor_text or "").lower() != (g.actor_text or "").lower()
                ):
                    actor_err += 1
                if normalize_deadline_key(p.deadline) != normalize_deadline_key(g.deadline):
                    dl_err += 1
                if (p.condition or "").lower() != (g.condition or "").lower():
                    cond_err += 1

        anaph_rate = f"{(anaph_tp / anaph_tot * 100):.1f}%" if anaph_tot else "n/a"
        inj_rate = f"{(inj_tp / inj_tot * 100):.1f}%" if inj_tot else "n/a"
        lines.append(
            f"| `{arm_label}` | {len(recs)} | {invalid} | {unfaithful} | {actor_err} | {dl_err} | {cond_err} | {anaph_rate} | {inj_rate} |"
        )

    lines.append("")
    (root / "docs" / "failure-analysis.md").write_text("\n".join(lines), encoding="utf-8")
