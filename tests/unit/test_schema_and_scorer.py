"""Unit tests for schemas, normalisers, span faithfulness, and C2 bipartite scorer."""

from __future__ import annotations

from datetime import date

import pytest

from bakeoff.schema import (
    BenchmarkCase,
    Deadline,
    ExtractionOutput,
    Obligation,
    PredictionRecord,
    normalize_circular_number,
    parse_extraction_json,
)
from bakeoff.scorer import (
    is_span_faithful,
    score_circular_fields,
    score_predictions,
    score_single_case,
    token_f1,
)


def _sample_case() -> BenchmarkCase:
    ob = Obligation(
        type="obligation",
        actor_text="Scheduled Commercial Banks",
        actor_class="commercial_bank",
        action="submit quarterly concentration returns",
        condition="where aggregate exposure exceeds 15 percent",
        deadline=Deadline(
            text="within 15 working days", kind="relative", amount=15, unit="working_day"
        ),
        cross_refs=["RBI/2024-25/10"],
        evidence=(
            "Scheduled Commercial Banks shall submit quarterly concentration returns, "
            "where aggregate exposure exceeds 15 percent, within 15 working days."
        ),
    )
    target = ExtractionOutput(
        regulator="RBI",
        circular_number="RBI/2025-26/101/DOR.CRE",
        issue_date=date(2025, 5, 1),
        effective_date=date(2025, 5, 15),
        entity_types=["commercial_bank"],
        amended_or_replaced=["RBI/2024-25/10"],
        obligations=[ob],
    )
    return BenchmarkCase(
        case_id="case-1",
        doc_id="rbi-2025-05-01-0001",
        clause_id="rbi-2025-05-01-0001#1.1",
        split="dev",
        regulator="RBI",
        circular_text="Circular No. RBI/2025-26/101/DOR.CRE supersedes RBI/2024-25/10.",
        clause_text=(
            "Clause 1.1: Scheduled Commercial Banks shall submit quarterly concentration returns, "
            "where aggregate exposure exceeds 15 percent, within 15 working days."
        ),
        needs_context=False,
        family_id="fam-1",
        target=target,
    )


@pytest.mark.unit
def test_parse_extraction_json_handles_fenced_blocks() -> None:
    case = _sample_case()
    fenced = f"```json\n{case.target.model_dump_json()}\n```"
    parsed, err = parse_extraction_json(fenced)
    assert err is None
    assert parsed is not None
    assert normalize_circular_number(parsed.circular_number) == "RBI/2025-26/101/DOR.CRE"


@pytest.mark.unit
def test_unfaithful_span_is_disqualified_from_tp() -> None:
    case = _sample_case()
    hallucinated = case.target.model_copy(
        update={
            "obligations": [
                case.target.obligations[0].model_copy(
                    update={"action": "invented action phrase not in source text"}
                )
            ]
        }
    )
    assert not is_span_faithful(hallucinated.obligations[0], case.clause_text)
    rec = PredictionRecord(
        case_id=case.case_id,
        split="dev",
        arm="test",
        prediction=hallucinated,
        schema_valid=True,
    )
    cs = score_single_case(case, rec)
    assert cs.ob_tp == 0
    assert cs.faithful_count == 0


@pytest.mark.unit
def test_exact_match_scores_one() -> None:
    case = _sample_case()
    rec = PredictionRecord(
        case_id=case.case_id,
        split="dev",
        arm="oracle",
        prediction=case.target,
        schema_valid=True,
        latency_ms=12.5,
        cost_inr=0.05,
    )
    scores, agg = score_predictions([case], [rec])
    assert scores[0].exact_match
    assert agg["circular_field_f1"] == pytest.approx(1.0)
    assert agg["obligation_record_f1"] == pytest.approx(1.0)
    assert agg["span_faithfulness"] == pytest.approx(1.0)
    assert token_f1("submit quarterly returns", "submit quarterly returns") == pytest.approx(1.0)
    tp, fp, fn, exact = score_circular_fields(case.target, case.target)
    assert (tp, fp, fn, exact) == (6, 0, 0, True)


@pytest.mark.unit
def test_constrained_logits_processor_produces_valid_json() -> None:
    from typing import cast

    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from bakeoff.constrained import ExtractionSchemaLogitsProcessor

    pieces = [
        "<pad>",
        "<eos>",
        "{",
        "}",
        "[",
        "]",
        '"',
        ":",
        ",",
        "-",
        "_",
        "/",
        ".",
        " ",
        "null",
        "RBI",
        "SEBI",
        "commercial_bank",
        "obligation",
        "none",
        "sample",
        *list("abcdefghijklmnopqrstuvwxyz"),
        *list("0123456789"),
    ]
    vocab = {p: i for i, p in enumerate(pieces)}
    tok_obj = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tok_obj.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok_obj.decoder = decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, pad_token="<pad>", eos_token="<eos>")
    proc = ExtractionSchemaLogitsProcessor(
        tok, prompt_width=0, max_new_tokens=450, eos_token_id=vocab["<eos>"]
    )
    seq = torch.empty((1, 0), dtype=torch.long)
    for _ in range(450):
        scores = torch.zeros((1, len(tok)), dtype=torch.float32)
        scores[0, vocab['"']] = 1.0
        scores[0, vocab["sample"]] = 0.5
        masked = proc(cast(torch.LongTensor, seq), cast(torch.FloatTensor, scores))
        next_id = int(torch.argmax(masked[0]).item())
        seq = torch.cat([seq, torch.tensor([[next_id]], dtype=torch.long)], dim=1)
        if next_id == vocab["<eos>"]:
            break
    raw = str(tok.decode(seq[0], skip_special_tokens=True))
    parsed, err = parse_extraction_json(raw)
    assert proc._states[0].done
    assert err is None
    assert parsed is not None
    assert parsed.regulator in ("RBI", "SEBI")
