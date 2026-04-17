"""Automated integrity, schema, ordering, and repository hygiene gates."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import jsonschema

from bakeoff.data import load_split_cases
from bakeoff.rl_env import BakeoffExtractionEnv

MAX_TRACKED_BYTES = 200 * 1024
ALLOWED_LOCKFILES = {"uv.lock"}
FORBIDDEN_TERMS = (
    "litellm",
    "modal.com",
    "langfuse",
    "kramak",
    "qwen3.5",
    "bhaskar.si",
)
BASELINE_ARMS = {
    "regex",
    "xgboost_shap",
    "encoder_classifier",
    "open_prompt_0shot",
    "frontier_0shot",
}


def run_repo_hygiene_checks(root: Path) -> list[str]:
    """Verify git exclusions, max tracked file size <= 200 KB, and forbidden dependency/text rules."""
    errors: list[str] = []
    gitignore = (
        (root / ".gitignore").read_text(encoding="utf-8") if (root / ".gitignore").exists() else ""
    )
    has_private_docs = (root / ".spec").exists() or (root / "CONTRACT.md").exists()
    exclude = (
        (root / ".git" / "info" / "exclude").read_text(encoding="utf-8")
        if (root / ".git" / "info" / "exclude").exists()
        else ""
    )
    for token in (".spec/", "CONTRACT.md"):
        if token not in gitignore:
            errors.append(f".gitignore missing exclusion '{token}'")
        if has_private_docs and token not in exclude:
            errors.append(f".git/info/exclude missing exclusion '{token}'")

    # Check tracked and non-ignored untracked files.
    res = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    tracked = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    for rel in tracked:
        if rel.startswith(".spec") or rel == "CONTRACT.md":
            errors.append(f"Forbidden private path tracked in git: {rel}")
        if rel in ALLOWED_LOCKFILES:
            continue
        fp = root / rel
        if fp.is_file() and fp.stat().st_size > MAX_TRACKED_BYTES:
            errors.append(f"Tracked file exceeds 200 KB cap ({fp.stat().st_size} B): {rel}")

    scan_dirs = [
        root / "src",
        root / "tests",
        root / "pyproject.toml",
        root / "README.md",
        root / "AGENTS.md",
    ]
    for target in scan_dirs:
        if not target.exists():
            continue
        files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file()]
        for p in files:
            if p.suffix in (".jsonl", ".png", ".pyc"):
                continue
            if p.name == "checks.py":
                continue
            text = p.read_text(encoding="utf-8", errors="ignore").lower()
            for term in FORBIDDEN_TERMS:
                if term in text:
                    errors.append(f"Forbidden term '{term}' found in {p.relative_to(root)}")
    return errors


def run_manifest_checks(root: Path) -> list[str]:
    """Verify frozen dataset manifest integrity, >= 500 test items, and zero family leakage."""
    errors: list[str] = []
    manifest_path = root / "data" / "manifest.json"
    if not manifest_path.exists():
        return []

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("counts", {}).get("test", 0) < 500:
        errors.append(f"Frozen test split count < 500: {manifest.get('counts', {}).get('test')}")
    if manifest.get("family_overlap_count", 1) != 0:
        errors.append(
            f"Cross-split document family leakage detected: {manifest.get('family_overlaps')}"
        )
    if (
        manifest.get("inter_rater_provenance") is not None
        and not (root / "results" / "agreement" / "results.json").exists()
    ):
        errors.append("inter_rater_provenance set without results/agreement/results.json")
    return errors


def run_results_and_contract_checks(root: Path) -> list[str]:
    """Validate C2 results, baseline-first ordering, MDE power, >=99% schema validity, and C8 evidence."""
    errors: list[str] = []
    c2_schema_path = root / "contracts" / "c2_results.schema.json"
    c8_schema_path = root / "contracts" / "c8_evidence.schema.json"
    c2_schema = json.loads(c2_schema_path.read_text(encoding="utf-8"))
    c8_schema = json.loads(c8_schema_path.read_text(encoding="utf-8"))

    test_results_dir = root / "results" / "test"
    manifest_path = root / "data" / "manifest.json"
    expected_test_sha = (
        json.loads(manifest_path.read_text(encoding="utf-8")).get("sha256", {}).get("test")
        if manifest_path.exists()
        else None
    )

    if test_results_dir.exists():
        for res_file in test_results_dir.rglob("results.json"):
            payload = json.loads(res_file.read_text(encoding="utf-8"))
            try:
                jsonschema.validate(instance=payload, schema=c2_schema)
            except jsonschema.ValidationError as exc:
                errors.append(f"C2 schema violation in {res_file.relative_to(root)}: {exc.message}")
            if expected_test_sha and payload.get("dataset_sha256") != expected_test_sha:
                errors.append(f"Test dataset SHA mismatch in {res_file.relative_to(root)}")
            sv = float(payload.get("metrics", {}).get("schema_validity", {}).get("value", 0.0))
            if sv < 0.99:
                errors.append(
                    f"Schema validity below 99% ({sv:.3%}) in {res_file.relative_to(root)}"
                )
            comp = payload.get("comparison")
            if comp and float(comp.get("mde_points", 99.0)) > 3.0:
                errors.append(f"Comparison MDE exceeds 3.0 points in {res_file.relative_to(root)}")

    # Check baseline-first ordering via runs_ledger.csv if fine-tune runs exist.
    ledger_path = root / "runs_ledger.csv"
    if ledger_path.exists():
        import csv

        rows = list(csv.DictReader(ledger_path.open("r", encoding="utf-8")))
        ft_times = [
            r["started_at"] for r in rows if r.get("kind") == "finetune" and r.get("started_at")
        ]
        base_times = [
            r["started_at"] for r in rows if r.get("kind") == "baseline" and r.get("started_at")
        ]
        if ft_times and not base_times:
            errors.append("Fine-tuning logged in runs_ledger.csv without prior baseline entries.")
        elif ft_times and base_times and min(ft_times) < min(base_times):
            errors.append("Fine-tuning timestamp precedes earliest baseline timestamp.")

    evidence_path = root / "evidence.json"
    if evidence_path.exists():
        ev = json.loads(evidence_path.read_text(encoding="utf-8"))
        try:
            jsonschema.validate(instance=ev, schema=c8_schema)
        except jsonschema.ValidationError as exc:
            errors.append(f"C8 schema violation in evidence.json: {exc.message}")

    # Smoke-check RL environment API on smoke_30 fixture if present.
    smoke_path = root / "tests" / "fixtures" / "smoke_30.jsonl"
    if smoke_path.exists():
        cases = load_split_cases(smoke_path)
        if cases:
            env = BakeoffExtractionEnv(cases)
            obs = env.reset(0)
            res = env.step(cases[0].target.model_dump_json())
            if res.reward <= 0.0 or obs["case_id"] != cases[0].case_id:
                errors.append("RL env smoke check failed on gold response.")

    parity_path = root / "results" / "handoff" / "engineroom_parity_50.jsonl"
    if parity_path.exists():
        lines = [ln for ln in parity_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != 50:
            errors.append(f"engineroom_parity_50.jsonl expected 50 rows, found {len(lines)}")
    return errors


def run_all_checks(root: Path, ci_mode: bool = False) -> tuple[bool, list[str]]:
    """Run all automated integrity gates."""
    errors = []
    errors.extend(run_repo_hygiene_checks(root))
    errors.extend(run_manifest_checks(root))
    errors.extend(run_results_and_contract_checks(root))
    _ = ci_mode
    return len(errors) == 0, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Bakeoff integrity and contract checks.")
    parser.add_argument("--ci", action="store_true", help="Run CI-safe checks.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    ok, errors = run_all_checks(args.root, ci_mode=args.ci)
    if not ok:
        for err in errors:
            print(f"[CHECK FAIL] {err}", file=sys.stderr)
        return 1
    print("[CHECK PASS] All repository, contract, and integrity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
