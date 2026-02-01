"""Unit tests for BCa bootstrap CIs, 3-pt MDE power, McNemar test, Holm correction, and TCO math."""

from __future__ import annotations

import numpy as np
import pytest

from bakeoff.memo import compute_arm_tco, compute_break_even_volume
from bakeoff.scorer import CaseScore
from bakeoff.stats import (
    bootstrap_metric_ci,
    compute_external_agreement,
    compute_mde_and_power,
    holm_bonferroni,
    mcnemar_test,
    paired_compare_arms,
)


def _make_score(case_id: str, item_f1: float, exact: bool) -> CaseScore:
    return CaseScore(
        case_id=case_id,
        circular_tp=6,
        circular_fp=0,
        circular_fn=0,
        circular_exact=True,
        ob_tp=1 if exact else 0,
        ob_fp=0 if exact else 1,
        ob_fn=0 if exact else 1,
        det_tp=1 if exact else 0,
        det_fp=0,
        det_fn=0,
        xref_tp=0,
        xref_fp=0,
        xref_fn=0,
        faithful_count=1,
        total_pred_obligations=1,
        schema_valid=True,
        item_f1=item_f1,
        exact_match=exact,
        cost_inr=0.01,
        latency_ms=10.0,
    )


@pytest.mark.unit
def test_bootstrap_and_mde_power_on_500_items() -> None:
    rng = np.random.default_rng(7)
    diffs = rng.normal(loc=4.5, scale=12.0, size=520)
    mde, power = compute_mde_and_power(diffs, target_mde_points=3.0)
    assert mde < 3.0
    assert power > 0.80

    ci = bootstrap_metric_ci(diffs.tolist(), resamples=1000, seed=42)
    assert ci.ci_low < ci.mean < ci.ci_high


@pytest.mark.unit
def test_mcnemar_holm_and_paired_compare() -> None:
    cand = [_make_score(f"c{i}", 0.9 if i < 450 else 0.2, i < 450) for i in range(500)]
    base = [_make_score(f"c{i}", 0.7 if i < 380 else 0.2, i < 380) for i in range(500)]
    comp = paired_compare_arms("lora", cand, "regex", base, resamples=1000, seed=42)
    assert comp.delta_f1_points > 3.0
    assert comp.statistically_significant
    assert comp.exceeds_3pt_mde
    assert comp.mcnemar_p_value < 0.001

    p_mcnemar = mcnemar_test([True] * 20 + [False] * 5, [False] * 20 + [False] * 5)
    assert p_mcnemar < 0.001

    adj = holm_bonferroni([0.001, 0.04, 0.20])
    assert adj == pytest.approx([0.003, 0.08, 0.20])


@pytest.mark.unit
def test_layer2_agreement_stays_none_until_external_complete() -> None:
    assert compute_external_agreement(["a", "b"], ["a", "b"], external_completed=False) is None
    real = compute_external_agreement(["a", "b", "a"], ["a", "b", "a"], external_completed=True)
    assert real is not None and real["cohen_kappa"] == pytest.approx(1.0)


@pytest.mark.unit
def test_tco_and_break_even_volume() -> None:
    tco = compute_arm_tco(
        arm="lora_finetune",
        serving_inr_per_correct=0.05,
        training_gpu_hours=2.0,
        gpu_inr_per_hour=38.03,
        num_labelled_items=1000,
        labelling_inr_per_item=12.0,
        monthly_circular_volume=10000,
        amortisation_months=6,
        correct_rate=0.90,
        clauses_per_circular=4.0,
    )
    assert tco["total_inr_per_correct"] > 0.05
    be = compute_break_even_volume(
        upfront_fixed_inr=tco["upfront_fixed_inr"],
        finetuned_serving_inr=0.05,
        baseline_serving_inr=0.25,
        amortisation_months=6,
        clauses_per_circular=4.0,
        correct_rate=0.90,
    )
    assert be is not None and be > 0.0
