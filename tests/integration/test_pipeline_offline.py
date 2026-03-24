"""Offline end-to-end integration test from split generation to evidence and checks."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from bakeoff.checks import run_all_checks
from bakeoff.cli import cmd_demo, cmd_eval, cmd_run_arm
from bakeoff.data import build_and_freeze_splits
from bakeoff.memo import generate_evidence_and_memo


@pytest.mark.integration
def test_end_to_end_offline_pipeline(tmp_path: Path) -> None:
    root = Path.cwd()
    for sub in ("configs", "contracts"):
        shutil.copytree(root / sub, tmp_path / sub)
    (tmp_path / ".gitignore").write_text(".spec/\nCONTRACT.md\n", encoding="utf-8")
    (tmp_path / ".git" / "info").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".git" / "info" / "exclude").write_text(".spec/\nCONTRACT.md\n", encoding="utf-8")

    manifest = build_and_freeze_splits(tmp_path, include_live=False)
    assert manifest["counts"]["test"] >= 500

    assert cmd_demo(tmp_path) == 0
    assert cmd_run_arm(tmp_path, arm="all", split="test") == 0
    assert cmd_eval(tmp_path, split="test") == 0

    ev = generate_evidence_and_memo(tmp_path)
    assert (tmp_path / "evidence.json").exists()
    assert (tmp_path / "docs" / "decision-memo.md").exists()
    assert (tmp_path / "README.md").exists()
    assert any(
        r["id"] == "layer2-inter-rater" and r["verifiability"] == "PENDING" for r in ev["rows"]
    )

    ok, errs = run_all_checks(tmp_path)
    assert ok, f"Check failures: {errs}"
