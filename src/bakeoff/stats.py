"""Statistical inference: paired BCa bootstrap CIs, 3-pt MDE power, Holm correction, and McNemar test."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import binomtest, bootstrap, norm
from sklearn.metrics import cohen_kappa_score

from bakeoff.scorer import CaseScore

DEFAULT_SEED = 20261116
DEFAULT_RESAMPLES = 10_000
STATED_MDE_POINTS = 3.0


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and 95% confidence interval."""

    mean: float
    ci_low: float
    ci_high: float
    method: str
    resamples: int


@dataclass(frozen=True)
class PairwiseComparison:
    """Paired statistical comparison between candidate arm and baseline arm."""

    candidate_arm: str
    baseline_arm: str
    delta_f1_points: float
    ci_low_points: float
    ci_high_points: float
    mde_points: float
    power_at_3pt: float
    p_value_raw: float
    p_value_holm: float
    mcnemar_p_value: float
    statistically_significant: bool
    exceeds_3pt_mde: bool


def _micro_f1_from_arrays(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> float:
    s_tp = float(np.sum(tp))
    s_fp = float(np.sum(fp))
    s_fn = float(np.sum(fn))
    denom = 2.0 * s_tp + s_fp + s_fn
    return (2.0 * s_tp / denom) if denom > 0.0 else 0.0


def bootstrap_metric_ci(
    values: list[float],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> BootstrapCI:
    """Compute 95% BCa (with percentile fallback for degenerate arrays) bootstrap CI."""
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr)) if arr.size else 0.0
    if arr.size < 2 or float(np.std(arr)) < 1e-12:
        return BootstrapCI(
            mean=mean_val,
            ci_low=mean_val,
            ci_high=mean_val,
            method="degenerate",
            resamples=resamples,
        )

    rng = np.random.default_rng(seed)
    res = bootstrap((arr,), np.mean, n_resamples=resamples, method="BCa", random_state=rng)
    lo = float(res.confidence_interval.low)
    hi = float(res.confidence_interval.high)
    if math.isnan(lo) or math.isnan(hi):
        res_p = bootstrap(
            (arr,), np.mean, n_resamples=resamples, method="percentile", random_state=rng
        )
        return BootstrapCI(
            mean=mean_val,
            ci_low=float(res_p.confidence_interval.low),
            ci_high=float(res_p.confidence_interval.high),
            method="percentile",
            resamples=resamples,
        )
    return BootstrapCI(mean=mean_val, ci_low=lo, ci_high=hi, method="BCa", resamples=resamples)


def compute_mde_and_power(
    diffs_points: np.ndarray, target_mde_points: float = STATED_MDE_POINTS
) -> tuple[float, float]:
    """Compute 80%-power minimum detectable difference (pp) and achieved power at target MDE."""
    n = len(diffs_points)
    if n < 2:
        return float("inf"), 0.0
    sd = float(np.std(diffs_points, ddof=1))
    if sd < 1e-9:
        return 0.0, 1.0
    se = sd / math.sqrt(n)
    z_alpha = float(norm.ppf(0.975))
    z_beta_80 = float(norm.ppf(0.80))
    mde_80 = (z_alpha + z_beta_80) * se
    power = float(norm.cdf((target_mde_points / se) - z_alpha))
    return mde_80, max(0.0, min(1.0, power))


def mcnemar_test(cand_exact: list[bool], base_exact: list[bool]) -> float:
    """Compute exact two-sided McNemar test p-value on discordant binary outcomes."""
    b = sum(1 for c, r in zip(cand_exact, base_exact, strict=True) if c and not r)
    c = sum(1 for c_val, r_val in zip(cand_exact, base_exact, strict=True) if not c_val and r_val)
    total = b + c
    if total == 0:
        return 1.0
    res = binomtest(k=min(b, c), n=total, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down multiplicity correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        val = min(1.0, p_val * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def average_seed_scores(seed_score_lists: list[list[CaseScore]]) -> list[CaseScore]:
    """Average per-case metrics across training seeds prior to paired bootstrap."""
    if not seed_score_lists:
        return []
    if len(seed_score_lists) == 1:
        return seed_score_lists[0]

    by_id: dict[str, list[CaseScore]] = {}
    for s_list in seed_score_lists:
        for cs in s_list:
            by_id.setdefault(cs.case_id, []).append(cs)

    averaged: list[CaseScore] = []
    for cs in seed_score_lists[0]:
        group = by_id[cs.case_id]
        k = len(group)
        averaged.append(
            CaseScore(
                case_id=cs.case_id,
                circular_tp=round(sum(x.circular_tp for x in group) / k),
                circular_fp=round(sum(x.circular_fp for x in group) / k),
                circular_fn=round(sum(x.circular_fn for x in group) / k),
                circular_exact=sum(1 for x in group if x.circular_exact) >= (k / 2),
                ob_tp=round(sum(x.ob_tp for x in group) / k),
                ob_fp=round(sum(x.ob_fp for x in group) / k),
                ob_fn=round(sum(x.ob_fn for x in group) / k),
                det_tp=round(sum(x.det_tp for x in group) / k),
                det_fp=round(sum(x.det_fp for x in group) / k),
                det_fn=round(sum(x.det_fn for x in group) / k),
                xref_tp=round(sum(x.xref_tp for x in group) / k),
                xref_fp=round(sum(x.xref_fp for x in group) / k),
                xref_fn=round(sum(x.xref_fn for x in group) / k),
                faithful_count=round(sum(x.faithful_count for x in group) / k),
                total_pred_obligations=round(sum(x.total_pred_obligations for x in group) / k),
                schema_valid=all(x.schema_valid for x in group),
                item_f1=sum(x.item_f1 for x in group) / k,
                exact_match=sum(1 for x in group if x.exact_match) >= (k / 2),
                cost_inr=sum(x.cost_inr for x in group) / k,
                latency_ms=sum(x.latency_ms for x in group) / k,
            )
        )
    return averaged


def paired_compare_arms(
    candidate_arm: str,
    candidate_scores: list[CaseScore],
    baseline_arm: str,
    baseline_scores: list[CaseScore],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> PairwiseComparison:
    """Run paired bootstrap CI, 3-pt MDE power check, and McNemar's test between two arms."""
    base_map = {s.case_id: s for s in baseline_scores}
    aligned_cand: list[CaseScore] = []
    aligned_base: list[CaseScore] = []
    for cs in candidate_scores:
        if cs.case_id in base_map:
            aligned_cand.append(cs)
            aligned_base.append(base_map[cs.case_id])

    if not aligned_cand:
        return PairwiseComparison(
            candidate_arm=candidate_arm,
            baseline_arm=baseline_arm,
            delta_f1_points=0.0,
            ci_low_points=0.0,
            ci_high_points=0.0,
            mde_points=float("inf"),
            power_at_3pt=0.0,
            p_value_raw=1.0,
            p_value_holm=1.0,
            mcnemar_p_value=1.0,
            statistically_significant=False,
            exceeds_3pt_mde=False,
        )

    cand_f1 = np.array([s.item_f1 * 100.0 for s in aligned_cand], dtype=np.float64)
    base_f1 = np.array([s.item_f1 * 100.0 for s in aligned_base], dtype=np.float64)
    diffs = cand_f1 - base_f1
    ci = bootstrap_metric_ci(diffs.tolist(), resamples=resamples, seed=seed)
    mde_80, power_3pt = compute_mde_and_power(diffs, target_mde_points=STATED_MDE_POINTS)

    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_means = np.empty(resamples, dtype=np.float64)
    for b in range(resamples):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = float(np.mean(diffs[idx]))
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    p_raw = max(1.0 / resamples, min(1.0, 2.0 * min(p_pos, p_neg)))

    mc_p = mcnemar_test(
        [s.exact_match for s in aligned_cand],
        [s.exact_match for s in aligned_base],
    )

    return PairwiseComparison(
        candidate_arm=candidate_arm,
        baseline_arm=baseline_arm,
        delta_f1_points=round(ci.mean, 3),
        ci_low_points=round(ci.ci_low, 3),
        ci_high_points=round(ci.ci_high, 3),
        mde_points=round(mde_80, 3),
        power_at_3pt=round(power_3pt, 4),
        p_value_raw=round(p_raw, 6),
        p_value_holm=round(p_raw, 6),
        mcnemar_p_value=round(mc_p, 6),
        statistically_significant=(ci.ci_low > 0.0 or ci.ci_high < 0.0),
        exceeds_3pt_mde=abs(ci.mean) >= STATED_MDE_POINTS and (ci.ci_low > 0.0 or ci.ci_high < 0.0),
    )


def compute_external_agreement(
    rater1_labels: list[str],
    rater2_labels: list[str],
    external_completed: bool = False,
) -> dict[str, Any] | None:
    """Return Layer-2 inter-rater Cohen's kappa strictly when external rater labelling is completed."""
    if not external_completed or not rater1_labels or len(rater1_labels) != len(rater2_labels):
        return None
    kappa = float(cohen_kappa_score(rater1_labels, rater2_labels))
    return {
        "n": len(rater1_labels),
        "cohen_kappa": round(kappa, 4),
        "external_second_rater_completed": True,
    }
