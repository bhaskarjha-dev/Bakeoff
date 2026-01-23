"""C2 evaluation scorer: circular metadata F1, span faithfulness, bipartite obligation F1, and Inspect AI task."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from bakeoff.schema import (
    BenchmarkCase,
    ExtractionOutput,
    Obligation,
    PredictionRecord,
    normalize_circular_number,
    normalize_deadline_key,
    normalize_token_text,
)


def token_f1(pred_text: str | None, gold_text: str | None) -> float:
    """Compute bag-of-words token F1 between two normalized text spans."""
    p_toks = normalize_token_text(pred_text).split()
    g_toks = normalize_token_text(gold_text).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    p_counts: dict[str, int] = {}
    for t in p_toks:
        p_counts[t] = p_counts.get(t, 0) + 1
    g_counts: dict[str, int] = {}
    for t in g_toks:
        g_counts[t] = g_counts.get(t, 0) + 1
    overlap = sum(min(p_counts[t], g_counts.get(t, 0)) for t in p_counts)
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def is_span_faithful(
    ob: Obligation, source_text: str, retrieved_contexts: list[str] | None = None
) -> bool:
    """Check whether action and evidence are normalized contiguous substrings of source or retrieved context."""
    haystacks = [normalize_token_text(source_text)]
    if retrieved_contexts:
        haystacks.extend(normalize_token_text(ctx) for ctx in retrieved_contexts)
    action_norm = normalize_token_text(ob.action)
    evidence_norm = normalize_token_text(ob.evidence)
    action_ok = bool(action_norm) and any(action_norm in h for h in haystacks)
    evidence_ok = bool(evidence_norm) and any(evidence_norm in h for h in haystacks)
    return action_ok and evidence_ok


def score_circular_fields(
    pred: ExtractionOutput, gold: ExtractionOutput
) -> tuple[int, int, int, bool]:
    """Compute TP, FP, FN across normalized circular metadata & repeal fields plus exact accuracy."""
    pred_fields = {
        "regulator": pred.regulator,
        "circular_number": normalize_circular_number(pred.circular_number),
        "issue_date": pred.issue_date.isoformat(),
        "effective_date": pred.effective_date.isoformat() if pred.effective_date else "",
        "entity_types": tuple(sorted(set(pred.entity_types))),
        "amended_or_replaced": tuple(
            sorted({normalize_circular_number(x) for x in pred.amended_or_replaced})
        ),
    }
    gold_fields = {
        "regulator": gold.regulator,
        "circular_number": normalize_circular_number(gold.circular_number),
        "issue_date": gold.issue_date.isoformat(),
        "effective_date": gold.effective_date.isoformat() if gold.effective_date else "",
        "entity_types": tuple(sorted(set(gold.entity_types))),
        "amended_or_replaced": tuple(
            sorted({normalize_circular_number(x) for x in gold.amended_or_replaced})
        ),
    }
    tp = sum(1 for k in gold_fields if pred_fields[k] == gold_fields[k])
    fp = len(gold_fields) - tp
    fn = len(gold_fields) - tp
    exact = tp == len(gold_fields)
    return tp, fp, fn, exact


def _strict_obligation_match(pred: Obligation, gold: Obligation) -> bool:
    if pred.type != gold.type or pred.actor_class != gold.actor_class:
        return False
    if token_f1(pred.actor_text, gold.actor_text) < 0.50:
        return False
    if token_f1(pred.condition, gold.condition) < 0.50:
        return False
    return normalize_deadline_key(pred.deadline) == normalize_deadline_key(gold.deadline)


@dataclass(frozen=True)
class CaseScore:
    """Per-item scoring vector used for micro-F1, paired bootstrap, and McNemar tests."""

    case_id: str
    circular_tp: int
    circular_fp: int
    circular_fn: int
    circular_exact: bool
    ob_tp: int
    ob_fp: int
    ob_fn: int
    det_tp: int
    det_fp: int
    det_fn: int
    xref_tp: int
    xref_fp: int
    xref_fn: int
    faithful_count: int
    total_pred_obligations: int
    schema_valid: bool
    item_f1: float
    exact_match: bool
    cost_inr: float
    latency_ms: float


def score_single_case(
    case: BenchmarkCase,
    rec: PredictionRecord,
    retrieved_contexts: list[str] | None = None,
) -> CaseScore:
    """Score one prediction against gold BenchmarkCase using bipartite matching."""
    gold = case.target
    if not rec.schema_valid or rec.prediction is None:
        n_gold_obs = len(gold.obligations)
        n_xrefs = sum(len(o.cross_refs) for o in gold.obligations)
        return CaseScore(
            case_id=case.case_id,
            circular_tp=0,
            circular_fp=0,
            circular_fn=6,
            circular_exact=False,
            ob_tp=0,
            ob_fp=0,
            ob_fn=n_gold_obs,
            det_tp=0,
            det_fp=0,
            det_fn=n_gold_obs,
            xref_tp=0,
            xref_fp=0,
            xref_fn=n_xrefs,
            faithful_count=0,
            total_pred_obligations=0,
            schema_valid=False,
            item_f1=0.0,
            exact_match=False,
            cost_inr=rec.cost_inr,
            latency_ms=rec.latency_ms,
        )

    pred = rec.prediction
    c_tp, c_fp, c_fn, c_exact = score_circular_fields(pred, gold)

    source_window = f"{case.clause_text}\n{case.circular_text}"
    faithful_flags = [
        is_span_faithful(ob, source_window, retrieved_contexts) for ob in pred.obligations
    ]
    faithful_count = sum(1 for f in faithful_flags if f)

    n_p = len(pred.obligations)
    n_g = len(gold.obligations)
    ob_tp = 0
    det_tp = 0

    if n_p > 0 and n_g > 0:
        sim = np.zeros((n_p, n_g), dtype=np.float64)
        for i, p_ob in enumerate(pred.obligations):
            for j, g_ob in enumerate(gold.obligations):
                sim[i, j] = token_f1(p_ob.action, g_ob.action)
        row_ind, col_ind = linear_sum_assignment(-sim)
        for i, j in zip(row_ind, col_ind, strict=True):
            if sim[i, j] >= 0.50 and faithful_flags[i]:
                det_tp += 1
                if _strict_obligation_match(pred.obligations[i], gold.obligations[j]):
                    ob_tp += 1

    ob_fp = n_p - ob_tp
    ob_fn = n_g - ob_tp
    det_fp = n_p - det_tp
    det_fn = n_g - det_tp

    pred_xrefs = {normalize_circular_number(x) for o in pred.obligations for x in o.cross_refs}
    gold_xrefs = {normalize_circular_number(x) for o in gold.obligations for x in o.cross_refs}
    x_tp = len(pred_xrefs & gold_xrefs)
    x_fp = len(pred_xrefs - gold_xrefs)
    x_fn = len(gold_xrefs - pred_xrefs)

    denom = 2 * ob_tp + ob_fp + ob_fn
    item_f1 = (2.0 * ob_tp / denom) if denom > 0 else (1.0 if n_p == 0 and n_g == 0 else 0.0)
    exact_match = c_exact and (ob_tp == n_g) and (ob_fp == 0)

    return CaseScore(
        case_id=case.case_id,
        circular_tp=c_tp,
        circular_fp=c_fp,
        circular_fn=c_fn,
        circular_exact=c_exact,
        ob_tp=ob_tp,
        ob_fp=ob_fp,
        ob_fn=ob_fn,
        det_tp=det_tp,
        det_fp=det_fp,
        det_fn=det_fn,
        xref_tp=x_tp,
        xref_fp=x_fp,
        xref_fn=x_fn,
        faithful_count=faithful_count,
        total_pred_obligations=n_p,
        schema_valid=True,
        item_f1=item_f1,
        exact_match=exact_match,
        cost_inr=rec.cost_inr,
        latency_ms=rec.latency_ms,
    )


def _micro_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def aggregate_case_scores(scores: list[CaseScore]) -> dict[str, float]:
    """Compute aggregate micro-F1, faithfulness, schema validity, latency percentiles, and unit cost."""
    if not scores:
        return {
            "circular_field_f1": 0.0,
            "circular_exact_accuracy": 0.0,
            "obligation_record_f1": 0.0,
            "detection_f1": 0.0,
            "cross_refs_f1": 0.0,
            "span_faithfulness": 0.0,
            "schema_validity": 0.0,
            "cost_per_correct_inr": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
        }

    c_tp = sum(s.circular_tp for s in scores)
    c_fp = sum(s.circular_fp for s in scores)
    c_fn = sum(s.circular_fn for s in scores)
    o_tp = sum(s.ob_tp for s in scores)
    o_fp = sum(s.ob_fp for s in scores)
    o_fn = sum(s.ob_fn for s in scores)
    d_tp = sum(s.det_tp for s in scores)
    d_fp = sum(s.det_fp for s in scores)
    d_fn = sum(s.det_fn for s in scores)
    x_tp = sum(s.xref_tp for s in scores)
    x_fp = sum(s.xref_fp for s in scores)
    x_fn = sum(s.xref_fn for s in scores)

    total_obs = sum(s.total_pred_obligations for s in scores)
    faithful = sum(s.faithful_count for s in scores)
    total_cost = sum(s.cost_inr for s in scores)
    latencies = np.array([s.latency_ms for s in scores], dtype=np.float64)

    return {
        "circular_field_f1": _micro_f1(c_tp, c_fp, c_fn),
        "circular_exact_accuracy": sum(1 for s in scores if s.circular_exact) / len(scores),
        "obligation_record_f1": _micro_f1(o_tp, o_fp, o_fn),
        "detection_f1": _micro_f1(d_tp, d_fp, d_fn),
        "cross_refs_f1": _micro_f1(x_tp, x_fp, x_fn),
        "span_faithfulness": (faithful / total_obs) if total_obs > 0 else 1.0,
        "schema_validity": sum(1 for s in scores if s.schema_valid) / len(scores),
        "cost_per_correct_inr": (total_cost / o_tp) if o_tp > 0 else float("inf"),
        "p50_latency_ms": float(np.percentile(latencies, 50)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
    }


def score_predictions(
    cases: list[BenchmarkCase],
    predictions: list[PredictionRecord],
    context_map: dict[str, list[str]] | None = None,
) -> tuple[list[CaseScore], dict[str, float]]:
    """Score aligned predictions against ground-truth cases."""
    pred_by_id = {p.case_id: p for p in predictions}
    case_scores: list[CaseScore] = []
    for case in cases:
        rec = pred_by_id.get(
            case.case_id,
            PredictionRecord(case_id=case.case_id, split=case.split, arm="missing"),
        )
        ctxs = context_map.get(case.case_id) if context_map else None
        case_scores.append(score_single_case(case, rec, ctxs))
    return case_scores, aggregate_case_scores(case_scores)


def build_inspect_task(cases: list[BenchmarkCase]) -> Any:
    """Create an Inspect AI Task over Bakeoff BenchmarkCase items."""
    from inspect_ai import Task
    from inspect_ai.dataset import MemoryDataset, Sample

    samples = [
        Sample(
            id=c.case_id,
            input=f"{c.circular_text}\n\nTarget clause:\n{c.clause_text}",
            target=c.target.model_dump_json(),
            metadata={"split": c.split, "regulator": c.regulator, "family_id": c.family_id},
        )
        for c in cases
    ]
    return Task(dataset=MemoryDataset(samples=samples))
