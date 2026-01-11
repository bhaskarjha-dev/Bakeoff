"""Canonical Pydantic v2 extraction schemas, normalisers, and JSON Schema exports."""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

ActorClass = Literal[
    "commercial_bank",
    "cooperative_bank",
    "small_finance_bank",
    "payments_bank",
    "nbfc",
    "payment_system_operator",
    "credit_information_company",
    "stock_broker",
    "mutual_fund_amc",
    "alternative_investment_fund",
    "portfolio_manager",
    "investment_adviser",
    "research_analyst",
    "listed_entity",
    "market_infrastructure_institution",
    "depository_participant",
    "regulated_entity_general",
    "other",
]

ACTOR_CLASSES: tuple[str, ...] = (
    "commercial_bank",
    "cooperative_bank",
    "small_finance_bank",
    "payments_bank",
    "nbfc",
    "payment_system_operator",
    "credit_information_company",
    "stock_broker",
    "mutual_fund_amc",
    "alternative_investment_fund",
    "portfolio_manager",
    "investment_adviser",
    "research_analyst",
    "listed_entity",
    "market_infrastructure_institution",
    "depository_participant",
    "regulated_entity_general",
    "other",
)

Regulator = Literal["RBI", "SEBI"]
DeadlineKind = Literal["none", "date", "relative", "periodic", "reference"]
DeadlineUnit = Literal["hour", "day", "working_day", "week", "month", "year"]
DeadlineEvery = Literal["daily", "weekly", "monthly", "quarterly", "half_yearly", "annually"]


class Deadline(BaseModel):
    """Structured compliance deadline specification."""

    model_config = ConfigDict(extra="forbid")

    text: str | None = None
    kind: DeadlineKind
    on: date | None = None
    amount: int | None = None
    unit: DeadlineUnit | None = None
    anchor: str | None = None
    every: DeadlineEvery | None = None


class Obligation(BaseModel):
    """Single regulatory obligation or prohibition extracted from a circular clause."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["obligation", "prohibition"]
    actor_text: str | None = None
    actor_class: ActorClass
    action: str = Field(min_length=1)
    condition: str | None = None
    deadline: Deadline
    cross_refs: list[str] = Field(default_factory=list)
    evidence: str = Field(min_length=1)


class CircularRecord(BaseModel):
    """Full circular metadata, repeal/amendment lineage, and extracted obligations."""

    model_config = ConfigDict(extra="forbid")

    circular_id: str
    regulator: Regulator
    circular_number: str
    issue_date: date
    effective_date: date | None = None
    entity_types: list[ActorClass] = Field(default_factory=list)
    amended_or_replaced: list[str] = Field(default_factory=list)
    obligations: list[Obligation] = Field(default_factory=list)


class ExtractionOutput(BaseModel):
    """Schema-constrained model output payload evaluated uniformly across all arms."""

    model_config = ConfigDict(extra="forbid")

    regulator: Regulator
    circular_number: str = Field(min_length=1)
    issue_date: date
    effective_date: date | None = None
    entity_types: list[ActorClass] = Field(default_factory=list)
    amended_or_replaced: list[str] = Field(default_factory=list)
    obligations: list[Obligation] = Field(default_factory=list)


class BenchmarkCase(BaseModel):
    """One evaluation item across splits with provenance and ground truth."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    doc_id: str
    clause_id: str
    split: Literal["smoke", "dev", "test", "time_split", "cross_regulator_split", "train"]
    regulator: Regulator
    circular_text: str = Field(min_length=1)
    clause_text: str = Field(min_length=1)
    needs_context: bool = False
    family_id: str
    target: ExtractionOutput
    source_url: str = ""
    text_sha256: str = ""
    tags: list[str] = Field(default_factory=list)


class PredictionRecord(BaseModel):
    """Per-item output emitted by every baseline and generative arm."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    split: str
    arm: str
    seed: int = 0
    prediction: ExtractionOutput | None = None
    raw_response: str = ""
    schema_valid: bool = False
    latency_ms: float = 0.0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    resolved_model: str = ""
    retrieved_ids: list[str] = Field(default_factory=list)
    error: str | None = None


_WS_RE = re.compile(r"\s+")
_SEP_RE = re.compile(r"[\s_\-]+")


def normalize_whitespace(text: str) -> str:
    """Collapse internal whitespace and strip surrounding whitespace."""
    return _WS_RE.sub(" ", text).strip()


def normalize_token_text(text: str | None) -> str:
    """Lowercase and whitespace-normalize optional text."""
    if text is None:
        return ""
    return normalize_whitespace(text).lower()


def normalize_circular_number(value: str) -> str:
    """Canonicalize RBI/SEBI circular identifiers for exact matching."""
    cleaned = normalize_whitespace(value).upper()
    cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    return cleaned


def normalize_deadline_key(deadline: Deadline) -> tuple[Any, ...]:
    """Produce a normalized comparison key for structured deadlines."""
    anchor = normalize_token_text(deadline.anchor) if deadline.anchor else ""
    if deadline.kind == "none":
        return ("none",)
    if deadline.kind == "date":
        return ("date", deadline.on.isoformat() if deadline.on else "")
    if deadline.kind == "relative":
        return ("relative", deadline.amount, deadline.unit or "", anchor)
    if deadline.kind == "periodic":
        return ("periodic", deadline.every or "", anchor)
    return ("reference", normalize_token_text(deadline.text), anchor)


def export_extraction_json_schema() -> dict[str, Any]:
    """Return the canonical JSON Schema enforced across all arms."""
    return ExtractionOutput.model_json_schema()


def parse_extraction_json(raw_text: str) -> tuple[ExtractionOutput | None, str | None]:
    """Parse and validate raw model JSON output against ExtractionOutput."""
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        payload = json.loads(stripped)
        return ExtractionOutput.model_validate(payload), None
    except (json.JSONDecodeError, ValidationError) as exc:
        return None, str(exc)
