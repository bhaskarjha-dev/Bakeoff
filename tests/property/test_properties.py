"""Property-based Hypothesis tests for normalisers, Jaccard similarity, token F1, and Holm correction."""

from __future__ import annotations

from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bakeoff.data import jaccard_5gram
from bakeoff.schema import Deadline, ExtractionOutput, Obligation, normalize_circular_number
from bakeoff.scorer import token_f1
from bakeoff.stats import holm_bonferroni


@pytest.mark.property
@given(st.text(min_size=1, max_size=60))
def test_normalize_circular_number_is_idempotent(raw: str) -> None:
    once = normalize_circular_number(raw)
    twice = normalize_circular_number(once)
    assert once == twice


@pytest.mark.property
@given(
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=80),
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=80),
)
def test_token_f1_symmetry_and_bounds(a: str, b: str) -> None:
    val = token_f1(a, b)
    assert 0.0 <= val <= 1.0
    assert val == pytest.approx(token_f1(b, a))
    if a.strip():
        assert token_f1(a, a) == pytest.approx(1.0)


@pytest.mark.property
@given(st.lists(st.floats(min_value=0.0, max_value=1.0), min_size=1, max_size=15))
def test_holm_bonferroni_dominance_and_bounds(ps: list[float]) -> None:
    adj = holm_bonferroni(ps)
    assert len(adj) == len(ps)
    for raw, cor in zip(ps, adj, strict=True):
        assert raw - 1e-12 <= cor <= 1.0 + 1e-12


@pytest.mark.property
@given(st.lists(st.text(alphabet="abcdefghij", min_size=2, max_size=8), min_size=5, max_size=25))
def test_jaccard_5gram_self_similarity_is_one(words: list[str]) -> None:
    sentence = " ".join(words)
    assert jaccard_5gram(sentence, sentence) == pytest.approx(1.0)


@pytest.mark.property
@given(
    st.sampled_from(["RBI", "SEBI"]),
    st.sampled_from(["obligation", "prohibition"]),
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=5, max_size=40).filter(
        lambda s: bool(s.strip())
    ),
)
def test_extraction_output_roundtrip(reg: str, ob_type: str, action: str) -> None:
    model = ExtractionOutput(
        regulator=reg,  # type: ignore[arg-type]
        circular_number=f"{reg}/2025-26/001",
        issue_date=date(2025, 5, 1),
        obligations=[
            Obligation(
                type=ob_type,  # type: ignore[arg-type]
                actor_class="commercial_bank",
                action=action.strip(),
                deadline=Deadline(kind="none"),
                evidence=action.strip(),
            )
        ],
    )
    restored = ExtractionOutput.model_validate_json(model.model_dump_json())
    assert restored == model
