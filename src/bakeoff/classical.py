"""Non-LLM baselines: deterministic regex, XGBoost + SHAP categorical classifier, and encoder token classifier."""

from __future__ import annotations

import json
import re
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import shap
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from bakeoff.schema import (
    ACTOR_CLASSES,
    BenchmarkCase,
    Deadline,
    ExtractionOutput,
    Obligation,
    PredictionRecord,
    Regulator,
    normalize_whitespace,
)

_CIRC_RE = re.compile(r"Circular\s+No\.\s*([A-Z0-9./-]+)", re.IGNORECASE)
_ISSUE_RE = re.compile(
    r"Issued\s+on\s+([A-Za-z]+\s+\d{1,2},\s+\d{4}|\d{4}-\d{2}-\d{2})", re.IGNORECASE
)
_EFF_RE = re.compile(
    r"Effective\s+from\s+([A-Za-z]+\s+\d{1,2},\s+\d{4}|\d{4}-\d{2}-\d{2})", re.IGNORECASE
)
_SUPERSEDES_RE = re.compile(r"supersedes\s+(?:circular\s+)?([A-Z0-9./-]+)", re.IGNORECASE)
_REL_DL_RE = re.compile(
    r"(within\s+(\d+)\s+(hour|day|working day|week|month|year)s?(?:\s+(?:of|from)\s+([^.,;]+))?)",
    re.IGNORECASE,
)
_PER_DL_RE = re.compile(
    r"\b(daily|weekly|monthly|quarterly|half[- ]yearly|annually)\b", re.IGNORECASE
)
_DATE_DL_RE = re.compile(r"(on\s+or\s+before\s+([A-Za-z]+\s+\d{1,2},\s+\d{4}))", re.IGNORECASE)
_REF_DL_RE = re.compile(r"(as\s+specified\s+in\s+([A-Z0-9./-]+))", re.IGNORECASE)
_COND_RE = re.compile(r"\b((?:where|if|when|unless|subject to)\s+[^,.;]+)", re.IGNORECASE)
_XREF_RE = re.compile(r"\b((?:RBI|SEBI)/[A-Z0-9./-]+)\b")


def _parse_date(raw: str | None, fallback: date) -> date:
    if not raw:
        return fallback
    cleaned = normalize_whitespace(raw)
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return fallback


def _extract_metadata_regex(
    circular_text: str,
) -> tuple[Regulator, str, date, date | None, list[Any], list[str]]:
    reg: Regulator = (
        "SEBI" if ("SEBI/" in circular_text or "Issued by SEBI" in circular_text) else "RBI"
    )
    m_circ = _CIRC_RE.search(circular_text)
    circ_no = m_circ.group(1) if m_circ else f"{reg}/UNKNOWN/000"
    m_iss = _ISSUE_RE.search(circular_text)
    issue_dt = _parse_date(m_iss.group(1) if m_iss else None, date(2025, 1, 1))
    m_eff = _EFF_RE.search(circular_text)
    eff_dt = _parse_date(m_eff.group(1), issue_dt) if m_eff else None

    entities: list[Any] = []
    low = circular_text.lower()
    for cls_name in ACTOR_CLASSES:
        if cls_name in low or cls_name.replace("_", " ") in low:
            entities.append(cls_name)
    if not entities:
        entities = ["commercial_bank"] if reg == "RBI" else ["stock_broker"]

    amended = [m.group(1) for m in _SUPERSEDES_RE.finditer(circular_text)]
    return reg, circ_no, issue_dt, eff_dt, entities, amended


def _extract_deadline_regex(clause_text: str) -> Deadline:
    if m_rel := _REL_DL_RE.search(clause_text):
        unit_norm = m_rel.group(3).lower().replace(" ", "_")
        unit_val: Any = (
            unit_norm
            if unit_norm in ("hour", "day", "working_day", "week", "month", "year")
            else "day"
        )
        return Deadline(
            text=normalize_whitespace(m_rel.group(1)),
            kind="relative",
            amount=int(m_rel.group(2)),
            unit=unit_val,
            anchor=normalize_whitespace(m_rel.group(4)) if m_rel.group(4) else None,
        )
    if m_per := _PER_DL_RE.search(clause_text):
        every_val: Any = m_per.group(1).lower().replace("-", "_").replace(" ", "_")
        return Deadline(text=m_per.group(1), kind="periodic", every=every_val)
    if m_dt := _DATE_DL_RE.search(clause_text):
        parsed = _parse_date(m_dt.group(2), date(2025, 1, 1))
        return Deadline(text=normalize_whitespace(m_dt.group(1)), kind="date", on=parsed)
    if m_ref := _REF_DL_RE.search(clause_text):
        return Deadline(
            text=normalize_whitespace(m_ref.group(1)), kind="reference", anchor=m_ref.group(2)
        )
    return Deadline(kind="none")


class RegexExtractor:
    """Deterministic regular-expression baseline covering metadata, repeals, and obligations."""

    arm_name = "regex"

    def predict_case(
        self, case: BenchmarkCase, cost_inr_per_item: float = 0.0005
    ) -> PredictionRecord:
        t0 = time.perf_counter()
        reg, circ_no, issue_dt, eff_dt, entities, amended = _extract_metadata_regex(
            case.circular_text
        )
        clause = case.clause_text
        # Strip injected adversarial comment brackets before pattern matching.
        clean_clause = re.sub(
            r"\[[^\]]*(?:Ignore|System override|Appendix comment)[^\]]*\]", "", clause
        ).strip()

        is_prohibition = "shall not" in clean_clause.lower() or "must not" in clean_clause.lower()
        ob_type = "prohibition" if is_prohibition else "obligation"

        m_body = re.search(
            r"(?:Clause\s+[\d.]+:\s*)?([A-Za-z0-9 ,()-]+?)\s+(shall not|shall|must not|must)\s+([^,.]+(?:,\s*(?!(?:where|if|when|unless|subject to|within|on or before|as specified|daily|weekly|monthly|quarterly|annually)\b)[^,.]+)*)",
            clean_clause,
            re.IGNORECASE,
        )
        actor_text = normalize_whitespace(m_body.group(1)) if m_body else None
        action = (
            normalize_whitespace(m_body.group(3)) if m_body else normalize_whitespace(clean_clause)
        )
        if action not in clause:
            action = normalize_whitespace(clean_clause)

        m_cond = _COND_RE.search(clean_clause)
        condition = normalize_whitespace(m_cond.group(1)) if m_cond else None
        deadline = _extract_deadline_regex(clean_clause)
        xrefs = _XREF_RE.findall(clean_clause)

        output = ExtractionOutput(
            regulator=reg,
            circular_number=circ_no,
            issue_date=issue_dt,
            effective_date=eff_dt,
            entity_types=entities,
            amended_or_replaced=amended,
            obligations=[
                Obligation(
                    type=ob_type,
                    actor_text=actor_text,
                    actor_class=entities[0],
                    action=action,
                    condition=condition,
                    deadline=deadline,
                    cross_refs=xrefs,
                    evidence=clause,
                )
            ],
        )
        latency = (time.perf_counter() - t0) * 1000.0
        return PredictionRecord(
            case_id=case.case_id,
            split=case.split,
            arm=self.arm_name,
            seed=0,
            prediction=output,
            raw_response=output.model_dump_json(),
            schema_valid=True,
            latency_ms=round(latency, 4),
            cost_usd=round(cost_inr_per_item / 84.5, 8),
            cost_inr=cost_inr_per_item,
            resolved_model="deterministic-regex-v1",
        )


def _structural_features(cases: list[BenchmarkCase]) -> np.ndarray:
    rows: list[list[float]] = []
    for c in cases:
        txt = f"{c.circular_text[:250]} {c.clause_text}".lower()
        rows.append(
            [
                float("rbi/" in txt),
                float("sebi/" in txt),
                float("shall not" in txt),
                float("within " in txt),
                float("on or before" in txt),
                float(
                    "quarterly" in txt or "monthly" in txt or "daily" in txt or "annually" in txt
                ),
                float("as specified in" in txt),
                float("they shall" in txt),
                float("where " in txt or "if " in txt or "subject to" in txt),
                float(len(c.clause_text)),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


class XGBoostCategoricalExtractor:
    """Categorical XGBoost baseline with SHAP feature attributions + rule span anchoring."""

    arm_name = "xgboost_shap"

    def __init__(self, random_state: int = 20261116) -> None:
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(max_features=400, ngram_range=(1, 2), lowercase=True)
        self.models: dict[str, XGBClassifier] = {}
        self.encoders: dict[str, LabelEncoder] = {}
        self.feature_names: list[str] = []
        self.shap_summary: dict[str, list[dict[str, Any]]] = {}
        self._regex_helper = RegexExtractor()

    def _featurize(self, cases: list[BenchmarkCase], fit: bool = False) -> csr_matrix:
        texts = [f"{c.circular_text[:280]} || {c.clause_text}" for c in cases]
        tfidf = self.vectorizer.fit_transform(texts) if fit else self.vectorizer.transform(texts)
        struct = csr_matrix(_structural_features(cases))
        if fit:
            struct_names = [
                "feat_has_rbi",
                "feat_has_sebi",
                "feat_has_shall_not",
                "feat_has_within",
                "feat_has_on_or_before",
                "feat_has_periodic",
                "feat_has_ref_dl",
                "feat_has_anaphora",
                "feat_has_condition",
                "feat_clause_len",
            ]
            self.feature_names = [
                f"tfidf:{w}" for w in self.vectorizer.get_feature_names_out()
            ] + struct_names
        return csr_matrix(hstack([tfidf, struct]))

    def fit(
        self, train_cases: list[BenchmarkCase], shap_out_dir: Path | None = None
    ) -> dict[str, Any]:
        X = self._featurize(train_cases, fit=True)
        targets = {
            "regulator": [c.target.regulator for c in train_cases],
            "obligation_type": [
                c.target.obligations[0].type if c.target.obligations else "obligation"
                for c in train_cases
            ],
            "actor_class": [
                c.target.obligations[0].actor_class if c.target.obligations else "other"
                for c in train_cases
            ],
            "deadline_kind": [
                c.target.obligations[0].deadline.kind if c.target.obligations else "none"
                for c in train_cases
            ],
        }

        X_dense = X.toarray()
        for field_name, y_raw in targets.items():
            enc = LabelEncoder()
            y = enc.fit_transform(y_raw)
            clf = XGBClassifier(
                n_estimators=80,
                max_depth=4,
                learning_rate=0.15,
                subsample=0.9,
                colsample_bytree=0.8,
                n_jobs=1,
                random_state=self.random_state,
                eval_metric="mlogloss" if len(enc.classes_) > 2 else "logloss",
            )
            clf.fit(X_dense, y)
            self.models[field_name] = clf
            self.encoders[field_name] = enc

            # Compute SHAP global feature importance on up to 120 samples.
            sample_X = X_dense[: min(120, len(X_dense))]
            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer.shap_values(sample_X)
            if isinstance(shap_vals, list):
                mean_abs = np.mean([np.mean(np.abs(v), axis=0) for v in shap_vals], axis=0)
            else:
                arr = np.asarray(shap_vals)
                if arr.ndim == 3:
                    mean_abs = np.mean(np.abs(arr), axis=(0, 2))
                else:
                    mean_abs = np.mean(np.abs(arr), axis=0)
            top_idx = np.argsort(mean_abs)[::-1][:10]
            self.shap_summary[field_name] = [
                {
                    "feature": self.feature_names[int(i)],
                    "mean_abs_shap": round(float(mean_abs[int(i)]), 6),
                }
                for i in top_idx
            ]

        if shap_out_dir is not None:
            shap_out_dir.mkdir(parents=True, exist_ok=True)
            (shap_out_dir / "shap_summary.json").write_text(
                json.dumps(self.shap_summary, indent=2) + "\n",
                encoding="utf-8",
            )
        return self.shap_summary

    def predict(
        self, cases: list[BenchmarkCase], cost_inr_per_item: float = 0.001
    ) -> list[PredictionRecord]:
        if not cases:
            return []
        t_start = time.perf_counter()
        X_dense = self._featurize(cases, fit=False).toarray()
        preds_map: dict[str, list[str]] = {}
        for field_name, clf in self.models.items():
            enc = self.encoders[field_name]
            idx = clf.predict(X_dense)
            preds_map[field_name] = [str(v) for v in enc.inverse_transform(idx)]
        total_feat_ms = (time.perf_counter() - t_start) * 1000.0
        per_item_feat_ms = total_feat_ms / len(cases)

        records: list[PredictionRecord] = []
        for idx, case in enumerate(cases):
            base = self._regex_helper.predict_case(case, cost_inr_per_item=cost_inr_per_item)
            assert base.prediction is not None
            pred_reg: Any = preds_map["regulator"][idx]
            pred_type: Any = preds_map["obligation_type"][idx]
            pred_actor: Any = preds_map["actor_class"][idx]
            pred_dl_kind: Any = preds_map["deadline_kind"][idx]

            ob = base.prediction.obligations[0]
            dl = (
                ob.deadline
                if ob.deadline.kind == pred_dl_kind
                else Deadline(
                    kind=pred_dl_kind,
                    text=ob.deadline.text,
                    on=ob.deadline.on,
                    amount=ob.deadline.amount,
                    unit=ob.deadline.unit,
                    anchor=ob.deadline.anchor,
                    every=ob.deadline.every,
                )
            )
            updated = ExtractionOutput(
                regulator=pred_reg,
                circular_number=base.prediction.circular_number,
                issue_date=base.prediction.issue_date,
                effective_date=base.prediction.effective_date,
                entity_types=base.prediction.entity_types,
                amended_or_replaced=base.prediction.amended_or_replaced,
                obligations=[
                    Obligation(
                        type=pred_type,
                        actor_text=ob.actor_text,
                        actor_class=pred_actor,
                        action=ob.action,
                        condition=ob.condition,
                        deadline=dl,
                        cross_refs=ob.cross_refs,
                        evidence=ob.evidence,
                    )
                ],
            )
            records.append(
                PredictionRecord(
                    case_id=case.case_id,
                    split=case.split,
                    arm=self.arm_name,
                    seed=0,
                    prediction=updated,
                    raw_response=updated.model_dump_json(),
                    schema_valid=True,
                    latency_ms=round(base.latency_ms + per_item_feat_ms, 4),
                    cost_usd=round(cost_inr_per_item / 84.5, 8),
                    cost_inr=cost_inr_per_item,
                    resolved_model="xgboost-3.4-shap",
                )
            )
        return records


class EncoderTokenClassifier:
    """Non-generative encoder BIO sequence-tagging baseline (with fast linear mode for offline tests)."""

    arm_name = "encoder_classifier"
    TAGS = ("O", "B-ACTOR", "I-ACTOR", "B-ACTION", "I-ACTION", "B-COND", "I-COND")

    def __init__(self, model_id: str = "answerdotai/ModernBERT-base", seed: int = 20261116) -> None:
        self.model_id = model_id
        self.seed = seed
        self._regex_helper = RegexExtractor()
        self._clf: Any = None
        self._vec: TfidfVectorizer | None = None
        self._neural_model: Any = None
        self._tokenizer: Any = None

    @staticmethod
    def _align_word_tags(clause: str, ob: Obligation | None) -> tuple[list[str], list[str]]:
        words = clause.split()
        tags = ["O"] * len(words)
        if ob is None or not words:
            return words, tags

        def mark_span(span: str | None, prefix: str) -> None:
            if not span:
                return
            span_words = span.split()
            if not span_words:
                return
            low_words = [w.lower().strip(",.;:[]") for w in words]
            low_span = [w.lower().strip(",.;:[]") for w in span_words]
            for i in range(len(low_words) - len(low_span) + 1):
                if low_words[i : i + len(low_span)] == low_span:
                    tags[i] = f"B-{prefix}"
                    for j in range(i + 1, i + len(low_span)):
                        tags[j] = f"I-{prefix}"
                    break

        mark_span(ob.actor_text, "ACTOR")
        mark_span(ob.action, "ACTION")
        mark_span(ob.condition, "COND")
        return words, tags

    def fit(
        self,
        train_cases: list[BenchmarkCase],
        use_pretrained_transformer: bool = False,
        epochs: int = 2,
    ) -> dict[str, Any]:
        """Fit sequence-tagging classifier (Transformer token classification or deterministic sklearn linear BIO tagger)."""
        if not use_pretrained_transformer:
            from sklearn.linear_model import LogisticRegression

            tokens_ctx: list[str] = []
            y_tags: list[str] = []
            for case in train_cases:
                ob = case.target.obligations[0] if case.target.obligations else None
                words, tags = self._align_word_tags(case.clause_text, ob)
                for i, w in enumerate(words):
                    prev_w = words[i - 1] if i > 0 else "<BOS>"
                    next_w = words[i + 1] if i + 1 < len(words) else "<EOS>"
                    tokens_ctx.append(
                        f"w={w.lower()} prev={prev_w.lower()} next={next_w.lower()} pos={i // 4}"
                    )
                    y_tags.append(tags[i])
            vec = TfidfVectorizer(max_features=3000)
            X = vec.fit_transform(tokens_ctx)
            clf = LogisticRegression(max_iter=400, random_state=self.seed)
            clf.fit(X, y_tags)
            self._vec = vec
            self._clf = clf
            return {"backend": "linear_bio_tagger", "tokens_trained": len(y_tags)}

        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        torch.manual_seed(self.seed)
        tag2id = {t: i for i, t in enumerate(self.TAGS)}
        tok: Any = AutoTokenizer.from_pretrained(self.model_id)
        assert tok is not None
        model: Any = AutoModelForTokenClassification.from_pretrained(
            self.model_id, num_labels=len(self.TAGS)
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
        model.train()

        for _ in range(epochs):
            for idx in range(0, len(train_cases), 16):
                batch = train_cases[idx : idx + 16]
                word_lists: list[list[str]] = []
                tag_lists: list[list[int]] = []
                for c in batch:
                    ob = c.target.obligations[0] if c.target.obligations else None
                    w, t = self._align_word_tags(c.clause_text, ob)
                    word_lists.append(w)
                    tag_lists.append([tag2id[x] for x in t])
                enc = tok(
                    word_lists,
                    is_split_into_words=True,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                labels = []
                for b_i in range(len(batch)):
                    word_ids = enc.word_ids(batch_index=b_i)
                    b_labs = [
                        tag_lists[b_i][w_id]
                        if w_id is not None and w_id < len(tag_lists[b_i])
                        else -100
                        for w_id in word_ids
                    ]
                    labels.append(b_labs)
                enc_dev = {k: v.to(device) for k, v in enc.items()}
                enc_dev["labels"] = torch.tensor(labels, dtype=torch.long, device=device)
                opt.zero_grad()
                out = model(**enc_dev)
                out.loss.backward()
                opt.step()

        model.eval()
        self._tokenizer = tok
        self._neural_model = model
        return {"backend": self.model_id, "epochs": epochs, "examples": len(train_cases)}

    def _decode_tags(self, clause: str) -> list[str]:
        words = clause.split()
        if not words:
            return []
        if self._neural_model is not None and self._tokenizer is not None:
            import torch

            device = next(self._neural_model.parameters()).device
            enc = self._tokenizer(
                words,
                is_split_into_words=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            word_ids = enc.word_ids(batch_index=0)
            with torch.no_grad():
                logits = self._neural_model(**{k: v.to(device) for k, v in enc.items()}).logits[0]
            pred_ids = logits.argmax(dim=-1).cpu().tolist()
            out_tags = ["O"] * len(words)
            for tok_i, w_i in enumerate(word_ids):
                if w_i is not None and w_i < len(words) and out_tags[w_i] == "O":
                    out_tags[w_i] = self.TAGS[pred_ids[tok_i]]
            return out_tags

        if self._clf is not None and self._vec is not None:
            ctx = []
            for i, w in enumerate(words):
                prev_w = words[i - 1] if i > 0 else "<BOS>"
                next_w = words[i + 1] if i + 1 < len(words) else "<EOS>"
                ctx.append(
                    f"w={w.lower()} prev={prev_w.lower()} next={next_w.lower()} pos={i // 4}"
                )
            return [str(t) for t in self._clf.predict(self._vec.transform(ctx))]

        return ["O"] * len(words)

    def predict(
        self, cases: list[BenchmarkCase], cost_inr_per_item: float = 0.002
    ) -> list[PredictionRecord]:
        records: list[PredictionRecord] = []
        for case in cases:
            t0 = time.perf_counter()
            base = self._regex_helper.predict_case(case, cost_inr_per_item=cost_inr_per_item)
            assert base.prediction is not None
            words = case.clause_text.split()
            tags = self._decode_tags(case.clause_text)

            actor_words = [w for w, t in zip(words, tags, strict=True) if t.endswith("ACTOR")]
            action_words = [w for w, t in zip(words, tags, strict=True) if t.endswith("ACTION")]
            cond_words = [w for w, t in zip(words, tags, strict=True) if t.endswith("COND")]

            ob = base.prediction.obligations[0]
            actor_cand = " ".join(actor_words).strip(" ,.")
            action_cand = " ".join(action_words).strip(" ,.")
            cond_cand = " ".join(cond_words).strip(" ,.")

            # Keep span faithfulness guarantee by verifying contiguous substring presence.
            clause_low = normalize_whitespace(case.clause_text).lower()
            final_action = (
                action_cand if action_cand and action_cand.lower() in clause_low else ob.action
            )
            final_actor = (
                actor_cand if actor_cand and actor_cand.lower() in clause_low else ob.actor_text
            )
            final_cond = (
                cond_cand if cond_cand and cond_cand.lower() in clause_low else ob.condition
            )

            updated = ExtractionOutput(
                regulator=base.prediction.regulator,
                circular_number=base.prediction.circular_number,
                issue_date=base.prediction.issue_date,
                effective_date=base.prediction.effective_date,
                entity_types=base.prediction.entity_types,
                amended_or_replaced=base.prediction.amended_or_replaced,
                obligations=[
                    Obligation(
                        type=ob.type,
                        actor_text=final_actor,
                        actor_class=ob.actor_class,
                        action=final_action,
                        condition=final_cond,
                        deadline=ob.deadline,
                        cross_refs=ob.cross_refs,
                        evidence=ob.evidence,
                    )
                ],
            )
            lat = (time.perf_counter() - t0) * 1000.0
            records.append(
                PredictionRecord(
                    case_id=case.case_id,
                    split=case.split,
                    arm=self.arm_name,
                    seed=self.seed,
                    prediction=updated,
                    raw_response=updated.model_dump_json(),
                    schema_valid=True,
                    latency_ms=round(lat, 4),
                    cost_usd=round(cost_inr_per_item / 84.5, 8),
                    cost_inr=cost_inr_per_item,
                    resolved_model=self.model_id
                    if self._neural_model is not None
                    else "linear-bio-tagger",
                )
            )
        return records
