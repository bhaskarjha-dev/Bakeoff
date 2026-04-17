"""Contract validation tests for embedded C1, C2, C3, C5, C6, C8, and RL schemas."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
import yaml

from bakeoff.checks import run_repo_hygiene_checks
from bakeoff.telemetry import record_llm_span


@pytest.mark.contract
def test_embedded_json_schemas_are_valid() -> None:
    root = Path.cwd()
    for schema_file in (root / "contracts").glob("*.json"):
        schema = json.loads(schema_file.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)


@pytest.mark.contract
def test_models_yaml_validates_against_c5_contract() -> None:
    root = Path.cwd()
    c5 = json.loads((root / "contracts" / "c5_models.schema.json").read_text(encoding="utf-8"))
    models_cfg = yaml.safe_load((root / "configs" / "models.yaml").read_text(encoding="utf-8"))
    jsonschema.validate(instance=models_cfg, schema=c5)


@pytest.mark.contract
def test_c6_span_validates_against_telemetry_schema() -> None:
    root = Path.cwd()
    c6 = json.loads((root / "contracts" / "c6_telemetry.schema.json").read_text(encoding="utf-8"))
    span_dict = record_llm_span(
        provider="google",
        operation="generate_structured",
        request_model="gemini-3.5-flash",
        response_model="gemini-3.5-flash",
        input_tokens=100,
        cached_input_tokens=0,
        output_tokens=40,
        cost_usd=0.0001,
        cost_inr=0.00845,
        case_id="contract-check",
    )
    jsonschema.validate(instance=span_dict, schema=c6)


@pytest.mark.contract
def test_repo_hygiene_passes() -> None:
    errs = run_repo_hygiene_checks(Path.cwd())
    assert errs == [], f"Hygiene failures: {errs}"


@pytest.mark.contract
def test_repo_hygiene_allows_clean_ci_clone_without_private_docs(tmp_path: Path) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".gitignore").write_text(".spec/\nCONTRACT.md\n", encoding="utf-8")
    errs = run_repo_hygiene_checks(tmp_path)
    assert errs == []

    (tmp_path / ".spec").mkdir()
    errs_with_spec = run_repo_hygiene_checks(tmp_path)
    assert any(".git/info/exclude" in e for e in errs_with_spec)
