"""Standalone RL extraction environment (reset, step, score) for downstream post-training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bakeoff.schema import BenchmarkCase, PredictionRecord, parse_extraction_json
from bakeoff.scorer import is_span_faithful, score_circular_fields, score_single_case


@dataclass(frozen=True)
class StepResult:
    """Outcome returned by BakeoffExtractionEnv.step()."""

    case_id: str
    reward: float
    done: bool
    schema_valid: bool
    span_faithful: bool
    obligation_f1: float
    circular_f1: float
    info: dict[str, Any]


class BakeoffExtractionEnv:
    """Deterministic regulatory extraction RL environment exposing (reset, step, score)."""

    def __init__(self, cases: list[BenchmarkCase]) -> None:
        if not cases:
            raise ValueError("BakeoffExtractionEnv requires at least one BenchmarkCase.")
        self._cases = cases
        self._cursor = 0
        self._current: BenchmarkCase | None = None

    def reset(self, index: int | None = None) -> dict[str, Any]:
        """Reset episode state to the next or specified case and return observation payload."""
        if index is not None:
            self._cursor = index % len(self._cases)
        case = self._cases[self._cursor]
        self._current = case
        self._cursor = (self._cursor + 1) % len(self._cases)
        return {
            "case_id": case.case_id,
            "regulator": case.regulator,
            "circular_text": case.circular_text,
            "clause_text": case.clause_text,
        }

    def score(self, case: BenchmarkCase, raw_response: str) -> StepResult:
        """Score a candidate JSON extraction response against case ground truth."""
        parsed, err = parse_extraction_json(raw_response)
        rec = PredictionRecord(
            case_id=case.case_id,
            split=case.split,
            arm="rl_policy",
            prediction=parsed,
            raw_response=raw_response,
            schema_valid=parsed is not None,
            error=err,
        )
        cs = score_single_case(case, rec)
        if not cs.schema_valid or parsed is None:
            return StepResult(
                case_id=case.case_id,
                reward=-1.0,
                done=True,
                schema_valid=False,
                span_faithful=False,
                obligation_f1=0.0,
                circular_f1=0.0,
                info={"error": err or "invalid_schema"},
            )

        c_tp, c_fp, c_fn, _ = score_circular_fields(parsed, case.target)
        circ_f1 = (2.0 * c_tp) / max(1, 2 * c_tp + c_fp + c_fn)
        faithful_all = all(
            is_span_faithful(ob, f"{case.clause_text}\n{case.circular_text}")
            for ob in parsed.obligations
        )
        # Anti-gaming: unfaithful hallucinated spans penalize reward even if metadata matches.
        faith_bonus = 0.2 if faithful_all else -0.4
        reward = (
            0.2 + 0.5 * cs.item_f1 + 0.3 * circ_f1 + faith_bonus - 1.0
            if not faithful_all
            else (0.2 + 0.5 * cs.item_f1 + 0.3 * circ_f1)
        )
        return StepResult(
            case_id=case.case_id,
            reward=round(max(-1.0, min(1.0, reward)), 4),
            done=True,
            schema_valid=True,
            span_faithful=faithful_all,
            obligation_f1=round(cs.item_f1, 4),
            circular_f1=round(circ_f1, 4),
            info={"exact_match": cs.exact_match, "ob_tp": cs.ob_tp},
        )

    def step(self, action_json: str) -> StepResult:
        """Evaluate model action JSON against the active episode case."""
        if self._current is None:
            raise RuntimeError("Call reset() before step().")
        return self.score(self._current, action_json)
