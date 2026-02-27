"""Unit tests for connected-component family grouping, split freezing, and C3 hybrid retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from bakeoff.c3_local import HybridRetriever
from bakeoff.corpus import generate_seeded_corpus
from bakeoff.data import assign_connected_families, build_and_freeze_splits, load_split_cases


@pytest.mark.unit
def test_connected_families_link_amendment_references() -> None:
    clauses = generate_seeded_corpus(total_families=6, clauses_per_family=2, seed=123)
    fam_map = assign_connected_families(clauses)
    assert len(set(fam_map.values())) <= 6


@pytest.mark.unit
def test_split_freezing_creates_disjoint_splits_over_500_test(tmp_path: Path) -> None:
    manifest = build_and_freeze_splits(tmp_path, include_live=False)
    assert manifest["counts"]["test"] >= 500
    assert manifest["counts"]["train_50"] == 50
    assert manifest["counts"]["train_200"] == 200
    assert manifest["counts"]["train_1000"] == 1000
    assert manifest["family_overlap_count"] == 0
    assert manifest["inter_rater_provenance"] is None
    assert (tmp_path / "results" / "audit" / "sample_verification.json").exists()

    test_cases = load_split_cases(tmp_path / "data" / "processed" / "test.jsonl")
    hits = HybridRetriever(test_cases[:30], use_neural_embeddings=False).search(
        test_cases[0].clause_text,
        top_k=3,
        exclude_doc_ids={test_cases[0].doc_id},
        exclude_clause_ids={test_cases[0].clause_id},
        exclude_family_ids={test_cases[0].family_id},
    )
    assert all(h.clause_id != test_cases[0].clause_id for h in hits)
    assert all(h.doc_id != test_cases[0].doc_id for h in hits)
