"""Unit tests for classical baselines, DirectLLMClient caching/C6 spans, and RL environment."""

from __future__ import annotations

from pathlib import Path

import pytest

from bakeoff.classical import EncoderTokenClassifier, RegexExtractor, XGBoostCategoricalExtractor
from bakeoff.corpus import generate_seeded_corpus
from bakeoff.data import _to_benchmark_case
from bakeoff.llm import DirectLLMClient
from bakeoff.rl_env import BakeoffExtractionEnv
from bakeoff.telemetry import _EXPORTER


def _mini_cases(n: int = 24) -> list:
    clauses = generate_seeded_corpus(total_families=max(6, n // 4), clauses_per_family=4, seed=99)
    return [_to_benchmark_case(c, "dev", c.family_id) for c in clauses[:n]]


@pytest.mark.unit
def test_classical_baselines_emit_schema_valid_predictions(tmp_path: Path) -> None:
    cases = _mini_cases(24)
    train_sub, eval_sub = cases[:16], cases[16:]

    regex = RegexExtractor()
    r_preds = [regex.predict_case(c) for c in eval_sub]
    assert all(p.schema_valid for p in r_preds)

    xgb = XGBoostCategoricalExtractor()
    shap_summary = xgb.fit(train_sub, shap_out_dir=tmp_path)
    assert "actor_class" in shap_summary
    assert (tmp_path / "shap_summary.json").exists()
    x_preds = xgb.predict(eval_sub)
    assert all(p.schema_valid for p in x_preds)

    enc = EncoderTokenClassifier()
    enc.fit(train_sub, use_pretrained_transformer=False)
    e_preds = enc.predict(eval_sub)
    assert all(p.schema_valid for p in e_preds)


@pytest.mark.unit
def test_direct_llm_client_caches_and_emits_c6_spans(tmp_path: Path) -> None:
    root = Path.cwd()
    client = DirectLLMClient(
        models_path=root / "configs" / "models.yaml",
        prices_path=root / "configs" / "prices.yaml",
        cache_db=tmp_path / "llm_cache.sqlite",
    )
    calls = {"count": 0}

    def fake_provider(
        model_id: str, messages: list[dict[str, str]], schema: dict
    ) -> tuple[str, int, int, int]:
        _ = model_id, messages, schema
        calls["count"] += 1
        return '{"ok": true}', 500, 100, 50

    msgs = [{"role": "user", "content": "Extract clause"}]
    r1 = client.generate_structured(
        alias="chat-default", messages=msgs, case_id="c1", mock_response_fn=fake_provider
    )
    r2 = client.generate_structured(
        alias="chat-default", messages=msgs, case_id="c1", mock_response_fn=fake_provider
    )
    assert not r1.cache_hit and r2.cache_hit
    assert calls["count"] == 1
    assert r2.cost_inr > 0.0
    assert len(_EXPORTER.records) >= 2
    last_attrs = _EXPORTER.records[-1].attributes
    assert "gen_ai.provider.name" in last_attrs
    assert "gen_ai.prompt" not in last_attrs


@pytest.mark.unit
def test_rl_env_reset_step_score() -> None:
    cases = _mini_cases(8)
    env = BakeoffExtractionEnv(cases)
    obs = env.reset(0)
    assert obs["case_id"] == cases[0].case_id

    good = env.step(cases[0].target.model_dump_json())
    assert good.schema_valid and good.span_faithful and good.reward > 0.8

    bad_json = env.step("{broken")
    assert not bad_json.schema_valid and bad_json.reward == -1.0
