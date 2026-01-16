"""Family-disjoint splitting, 5-gram decontamination, manifest freezing, and dataset cards."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from bakeoff.corpus import CorpusClause, build_corpus, sha256_text
from bakeoff.schema import BenchmarkCase, normalize_circular_number, normalize_token_text

LEARNING_CURVE_SIZES: tuple[int, ...] = (50, 200, 1000)


def ngrams_5(text: str) -> set[tuple[str, ...]]:
    """Compute token 5-gram set for near-duplicate decontamination."""
    tokens = normalize_token_text(text).split()
    if len(tokens) < 5:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + 5]) for i in range(len(tokens) - 4)}


def jaccard_5gram(text_a: str, text_b: str) -> float:
    """Compute 5-gram Jaccard similarity between two texts."""
    ga = ngrams_5(text_a)
    gb = ngrams_5(text_b)
    if not ga or not gb:
        return 0.0
    union = len(ga | gb)
    return len(ga & gb) / union if union else 0.0


def assign_connected_families(clauses: list[CorpusClause]) -> dict[str, str]:
    """Group documents connected via amended_or_replaced references into one family ID."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    circ_to_fam: dict[str, str] = {}
    for c in clauses:
        fam = c.family_id
        parent.setdefault(fam, fam)
        norm_circ = normalize_circular_number(c.circular_number)
        if norm_circ in circ_to_fam:
            union(fam, circ_to_fam[norm_circ])
        else:
            circ_to_fam[norm_circ] = fam

    for c in clauses:
        fam = c.family_id
        for ref in c.amended_or_replaced:
            norm_ref = normalize_circular_number(ref)
            if norm_ref in circ_to_fam:
                union(fam, circ_to_fam[norm_ref])
            else:
                circ_to_fam[norm_ref] = fam

    return {c.clause_id: find(c.family_id) for c in clauses}


def _to_benchmark_case(
    clause: CorpusClause,
    split: Literal["smoke", "dev", "test", "time_split", "cross_regulator_split", "train"],
    merged_family: str,
) -> BenchmarkCase:
    return BenchmarkCase(
        case_id=clause.clause_id,
        doc_id=clause.doc_id,
        clause_id=clause.clause_id,
        split=split,
        regulator=clause.regulator,
        circular_text=clause.circular_text,
        clause_text=clause.clause_text,
        needs_context=clause.needs_context,
        family_id=merged_family,
        target=clause.target,
        source_url=clause.source_url,
        text_sha256=clause.text_sha256,
        tags=list(clause.tags),
    )


def _write_jsonl(path: Path, cases: list[BenchmarkCase]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [case.model_dump_json() for case in cases]
    content = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(content, encoding="utf-8")
    return sha256_text(content)


def load_split_cases(path: Path) -> list[BenchmarkCase]:
    """Load JSONL BenchmarkCase items from disk."""
    if not path.exists():
        return []
    cases: list[BenchmarkCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(BenchmarkCase.model_validate_json(line))
    return cases


def build_stratified_prefixes(
    train_cases: list[BenchmarkCase],
    sizes: tuple[int, ...] = LEARNING_CURVE_SIZES,
    seed: int = 20261116,
) -> dict[str, list[BenchmarkCase]]:
    """Build strictly nested, regulator- and deontic-stratified training prefixes."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[BenchmarkCase]] = defaultdict(list)
    for item in train_cases:
        ob_type = item.target.obligations[0].type if item.target.obligations else "obligation"
        buckets[(item.regulator, ob_type)].append(item)

    ordered_keys = sorted(buckets.keys())
    for k in ordered_keys:
        rng.shuffle(buckets[k])

    interleaved: list[BenchmarkCase] = []
    idx = 0
    while len(interleaved) < len(train_cases):
        added = False
        for k in ordered_keys:
            if idx < len(buckets[k]):
                interleaved.append(buckets[k][idx])
                added = True
        if not added:
            break
        idx += 1

    prefixes: dict[str, list[BenchmarkCase]] = {}
    for n in sizes:
        if len(interleaved) >= n:
            prefixes[str(n)] = interleaved[:n]
    prefixes["all"] = interleaved
    return prefixes


def build_and_freeze_splits(
    root: Path,
    include_live: bool = True,
    seed: int = 20261116,
    time_cutoff: date = date(2025, 10, 1),
    jaccard_threshold: float = 0.80,
) -> dict[str, Any]:
    """Construct family-disjoint, decontaminated splits, manifest, dataset card, and audit fixtures."""
    clauses = build_corpus(include_live=include_live, cache_dir=root / "cache" / "raw_corpus")
    family_map = assign_connected_families(clauses)

    by_family: dict[str, list[CorpusClause]] = defaultdict(list)
    for c in clauses:
        by_family[family_map[c.clause_id]].append(c)

    time_fams: list[str] = []
    cross_fams: list[str] = []
    main_fams: list[str] = []

    for fam_id in sorted(by_family.keys()):
        fam_clauses = by_family[fam_id]
        tags = {t for c in fam_clauses for t in c.tags}
        max_issue = max(c.issue_date for c in fam_clauses)
        if "cross_regulator_holdout" in tags:
            cross_fams.append(fam_id)
        elif "time_holdout" in tags or max_issue >= time_cutoff:
            time_fams.append(fam_id)
        else:
            main_fams.append(fam_id)

    rng = random.Random(seed)
    rng.shuffle(main_fams)

    # Reserve deterministic smoke families first (<= 10 families -> ~30 clauses).
    smoke_cases_raw: list[tuple[str, CorpusClause]] = []
    remaining_main_fams: list[str] = []
    for fam_id in main_fams:
        if len(smoke_cases_raw) < 30:
            for c in by_family[fam_id]:
                if len(smoke_cases_raw) < 30:
                    smoke_cases_raw.append((fam_id, c))
        else:
            remaining_main_fams.append(fam_id)

    # Partition remaining main families into test (>=500 items), dev (~150 items), and train (>=1000 items).
    dev_fams: list[str] = []
    test_fams: list[str] = []
    train_fams: list[str] = []

    dev_count = 0
    test_count = 0
    for fam_id in remaining_main_fams:
        n_fam = len(by_family[fam_id])
        if test_count < 520:
            test_fams.append(fam_id)
            test_count += n_fam
        elif dev_count < 150:
            dev_fams.append(fam_id)
            dev_count += n_fam
        else:
            train_fams.append(fam_id)

    smoke_cases = [_to_benchmark_case(c, "smoke", fam) for fam, c in smoke_cases_raw]
    dev_cases = [_to_benchmark_case(c, "dev", fam) for fam in dev_fams for c in by_family[fam]]
    raw_test_cases = [
        _to_benchmark_case(c, "test", fam) for fam in test_fams for c in by_family[fam]
    ]
    raw_time_cases = [
        _to_benchmark_case(c, "time_split", fam) for fam in time_fams for c in by_family[fam]
    ]
    raw_cross_cases = [
        _to_benchmark_case(c, "cross_regulator_split", fam)
        for fam in cross_fams
        for c in by_family[fam]
    ]
    train_cases = [
        _to_benchmark_case(c, "train", fam) for fam in train_fams for c in by_family[fam]
    ]

    # 5-gram decontamination of holdout splits against train + dev.
    ref_5grams = [(ref.case_id, ngrams_5(ref.clause_text)) for ref in [*train_cases, *dev_cases]]

    def decontaminate(
        candidates: list[BenchmarkCase],
    ) -> tuple[list[BenchmarkCase], list[dict[str, Any]]]:
        kept: list[BenchmarkCase] = []
        dropped: list[dict[str, Any]] = []
        for cand in candidates:
            cand_g = ngrams_5(cand.clause_text)
            best_sim = 0.0
            best_ref = ""
            if cand_g:
                for ref_id, ref_g in ref_5grams:
                    if not ref_g:
                        continue
                    inter = len(cand_g & ref_g)
                    if inter == 0:
                        continue
                    sim = inter / len(cand_g | ref_g)
                    if sim > best_sim:
                        best_sim = sim
                        best_ref = ref_id
            if best_sim >= jaccard_threshold:
                dropped.append(
                    {"case_id": cand.case_id, "matched_id": best_ref, "jaccard": round(best_sim, 4)}
                )
            else:
                kept.append(cand)
        return kept, dropped

    test_cases, dropped_test = decontaminate(raw_test_cases)
    time_cases, dropped_time = decontaminate(raw_time_cases)
    cross_cases, dropped_cross = decontaminate(raw_cross_cases)

    # Guarantee test split retains >= 500 items cleanly.
    if len(test_cases) < 500:
        raise RuntimeError(f"Decontaminated test split has {len(test_cases)} < 500 items.")

    train_prefixes = build_stratified_prefixes(train_cases, sizes=LEARNING_CURVE_SIZES, seed=seed)

    processed_dir = root / "data" / "processed"
    fixtures_dir = root / "tests" / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    # Commit small offline fixtures in tests/fixtures/ (<= 200 KB) and full splits in data/processed/.
    smoke_sha = _write_jsonl(fixtures_dir / "smoke_30.jsonl", smoke_cases[:30])
    c1_sample = [_to_benchmark_case(c, "dev", family_map[c.clause_id]) for c in clauses[:40]]
    c1_fixture_sha = _write_jsonl(fixtures_dir / "c1_clauses.jsonl", c1_sample)

    split_hashes: dict[str, str] = {
        "smoke": smoke_sha,
        "c1_clauses_40": c1_fixture_sha,
        "dev": _write_jsonl(processed_dir / "dev.jsonl", dev_cases),
        "test": _write_jsonl(processed_dir / "test.jsonl", test_cases),
        "time_split": _write_jsonl(processed_dir / "time_split.jsonl", time_cases),
        "cross_regulator_split": _write_jsonl(
            processed_dir / "cross_regulator_split.jsonl", cross_cases
        ),
        "train_all": _write_jsonl(processed_dir / "train_all.jsonl", train_prefixes["all"]),
    }
    for k, items in train_prefixes.items():
        if k != "all":
            split_hashes[f"train_{k}"] = _write_jsonl(processed_dir / f"train_{k}.jsonl", items)

    # Verify zero family overlap across splits.
    split_fams = {
        "dev": {x.family_id for x in dev_cases},
        "test": {x.family_id for x in test_cases},
        "time_split": {x.family_id for x in time_cases},
        "cross_regulator_split": {x.family_id for x in cross_cases},
        "train": {x.family_id for x in train_cases},
    }
    overlaps: list[str] = []
    names = list(split_fams.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            shared = split_fams[names[i]] & split_fams[names[j]]
            if shared:
                overlaps.append(f"{names[i]}<->{names[j]}:{len(shared)}")

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "dataset_version": f"bakeoff-{datetime.now(UTC).strftime('%Y-%m-%d')}",
        "created_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "time_cutoff": time_cutoff.isoformat(),
        "jaccard_threshold": jaccard_threshold,
        "family_overlap_count": len(overlaps),
        "family_overlaps": overlaps,
        "counts": {
            "smoke": len(smoke_cases[:30]),
            "dev": len(dev_cases),
            "test": len(test_cases),
            "time_split": len(time_cases),
            "cross_regulator_split": len(cross_cases),
            "train_all": len(train_prefixes["all"]),
            "train_50": len(train_prefixes.get("50", [])),
            "train_200": len(train_prefixes.get("200", [])),
            "train_1000": len(train_prefixes.get("1000", [])),
        },
        "sha256": split_hashes,
        "decontamination_dropped": {
            "test": dropped_test,
            "time_split": dropped_time,
            "cross_regulator_split": dropped_cross,
        },
        "live_source_count": sum(1 for c in clauses if any(t.startswith("live_") for t in c.tags)),
        "inter_rater_provenance": None,
    }
    manifest_path = root / "data" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    write_dataset_card(root / "data" / "README.md", manifest)
    write_sample_audit(
        root / "results" / "audit" / "sample_verification.json", [*dev_cases[:25], *test_cases[:25]]
    )
    return manifest


def write_dataset_card(path: Path, manifest: dict[str, Any]) -> None:
    """Write data/README.md dataset card with explicit Layer-2 separation."""
    counts = manifest["counts"]
    lines = [
        "# Bakeoff Dataset Card",
        "",
        f"- **Dataset version:** `{manifest['dataset_version']}`",
        "- **Canary string:** `bakeoff-rbi-sebi-canary-20261128`",
        "- **Task:** Structured circular metadata, repeal/amendment lineage, and clause-level obligation extraction for RBI and SEBI regulatory documents.",
        "- **Provenance:** Public RBI/SEBI circular listings (`rbi.org.in` / `sebi.gov.in`) combined with deterministic family-structured compliance clauses matching the canonical `ExtractionOutput` schema.",
        f"- **Live official circulars ingested:** `{manifest['live_source_count']}`",
        "",
        "## Splits (Family-Disjoint & 5-Gram Decontaminated)",
        "",
        "| Split | Count | SHA-256 Prefix |",
        "|---|---:|---|",
    ]
    for split_name in (
        "smoke",
        "dev",
        "test",
        "time_split",
        "cross_regulator_split",
        "train_all",
        "train_1000",
        "train_200",
        "train_50",
    ):
        sha_val = manifest["sha256"].get(split_name, "")[:16]
        lines.append(f"| `{split_name}` | {counts.get(split_name, 0)} | `{sha_val}` |")
    lines.extend(
        [
            "",
            "## Labelling & Verification Protocol",
            "",
            "- Gold circular metadata and repeal/amendment fields derive from circular header/supersession tables and deterministic extraction rules documented in `docs/guideline-v1.md`.",
            "- Single-pass sample verification across 50 stratified clauses is recorded in `results/audit/sample_verification.json`.",
            "- **Inter-rater provenance (`inter_rater_provenance`):** `null` (external independent second-rater annotation on the obligation subset has not yet been executed; Layer-2 kappa remains unclaimed).",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_sample_audit(path: Path, sample_cases: list[BenchmarkCase]) -> None:
    """Record deterministic single-pass schema & span-faithfulness verification on a stratified sample."""
    verified = 0
    rows: list[dict[str, Any]] = []
    for item in sample_cases:
        text_norm = normalize_token_text(item.clause_text)
        faithful = all(
            normalize_token_text(ob.action) in text_norm
            and normalize_token_text(ob.evidence) in text_norm
            for ob in item.target.obligations
        )
        if faithful:
            verified += 1
        rows.append(
            {
                "case_id": item.case_id,
                "regulator": item.regulator,
                "circular_number": item.target.circular_number,
                "span_faithful": faithful,
                "obligation_count": len(item.target.obligations),
            }
        )
    payload = {
        "schema_version": "1.0.0",
        "audit_type": "single_pass_sample_verification",
        "external_second_rater_completed": False,
        "sample_size": len(sample_cases),
        "verified_count": verified,
        "sample_accuracy": round(verified / max(1, len(sample_cases)), 4),
        "records": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
