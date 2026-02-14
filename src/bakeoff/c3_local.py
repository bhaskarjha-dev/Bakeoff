"""Standalone C3 hybrid retrieval engine (BM25 + dense embeddings + RRF k=60)."""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from rank_bm25 import BM25Okapi

from bakeoff.schema import BenchmarkCase, normalize_token_text


@dataclass(frozen=True)
class RetrievedPassage:
    """Single passage returned by C3 hybrid retrieval."""

    doc_id: str
    clause_id: str
    span: tuple[int, int]
    score: float
    snippet: str
    snapshot_tag: str


def _tokenize_lexical(text: str) -> list[str]:
    return normalize_token_text(text).replace("/", " ").replace("-", " ").split()


def _hashed_dense_fallback(texts: list[str], dim: int = 256) -> np.ndarray:
    """Deterministic lightweight projection fallback when dense encoder weights are offline."""
    vecs = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        for tok in _tokenize_lexical(text):
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vecs[row_idx, idx] += sign
        norm = float(np.linalg.norm(vecs[row_idx]))
        if norm > 0.0:
            vecs[row_idx] /= norm
    return vecs


class HybridRetriever:
    """Hybrid BM25 + dense vector retriever with RRF (k=60) and split-leakage exclusion."""

    def __init__(
        self,
        cases: list[BenchmarkCase],
        snapshot_tag: str = "corpus-2026-11-28",
        embed_model_id: str = "Qwen/Qwen3-Embedding-0.6B",
        cache_db: Path | None = None,
        use_neural_embeddings: bool = False,
    ) -> None:
        self.snapshot_tag = snapshot_tag
        self.embed_model_id = embed_model_id
        self.use_neural_embeddings = use_neural_embeddings
        self.cache_db = cache_db
        self._cases = cases
        self._corpus_tokens = [_tokenize_lexical(c.circular_text) for c in cases]
        self._bm25 = BM25Okapi(self._corpus_tokens) if cases else None
        self._encoder: Any = None
        self._tokenizer: Any = None
        self._dense_matrix = self._build_dense_matrix([c.circular_text for c in cases])

    def _load_neural_encoder(self) -> tuple[Any, Any]:
        if self._encoder is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.embed_model_id)
            self._encoder = AutoModel.from_pretrained(
                self.embed_model_id,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            if torch.cuda.is_available():
                self._encoder = self._encoder.to("cuda")
            self._encoder.eval()
        return self._tokenizer, self._encoder

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 256), dtype=np.float32)
        if not self.use_neural_embeddings:
            return _hashed_dense_fallback(texts)
        import torch

        tok, model = self._load_neural_encoder()
        device = next(model.parameters()).device
        vecs: list[np.ndarray] = []
        batch_size = 16
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = tok(
                    batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
                ).to(device)
                out = model(**encoded)
                hidden = out.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vecs.append(normed.cpu().numpy().astype(np.float32))
        return np.vstack(vecs)

    def _build_dense_matrix(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 256), dtype=np.float32)
        if self.cache_db is None or not self.use_neural_embeddings:
            return self._embed_texts(texts)

        self.cache_db.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.cache_db)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, dim INTEGER, vec BLOB)"
        )
        missing_idx: list[int] = []
        missing_texts: list[str] = []
        keys = [hashlib.sha256(f"{self.embed_model_id}:{t}".encode()).hexdigest() for t in texts]
        cached: dict[int, np.ndarray] = {}
        for i, key in enumerate(keys):
            row = conn.execute("SELECT dim, vec FROM embeddings WHERE key = ?", (key,)).fetchone()
            if row is not None:
                cached[i] = np.frombuffer(row[1], dtype=np.float32).copy()
            else:
                missing_idx.append(i)
                missing_texts.append(texts[i])
        if missing_texts:
            computed = self._embed_texts(missing_texts)
            for pos, i in enumerate(missing_idx):
                vec = computed[pos]
                cached[i] = vec
                conn.execute(
                    "INSERT OR REPLACE INTO embeddings (key, dim, vec) VALUES (?, ?, ?)",
                    (keys[i], int(vec.shape[0]), vec.tobytes()),
                )
            conn.commit()
        conn.close()
        return np.vstack([cached[i] for i in range(len(texts))])

    def search(
        self,
        query: str,
        top_k: int = 5,
        exclude_doc_ids: set[str] | None = None,
        exclude_clause_ids: set[str] | None = None,
        exclude_family_ids: set[str] | None = None,
    ) -> list[RetrievedPassage]:
        """Run hybrid BM25 + dense search with RRF (k=60) and leakage exclusions."""
        api_url = os.environ.get("CITERIGHT_API_URL", "").strip()
        if api_url:
            try:
                resp = httpx.post(
                    f"{api_url.rstrip('/')}/v1/search",
                    json={
                        "query": query,
                        "top_k": top_k,
                        "snapshot_tag": self.snapshot_tag,
                        "exclude_doc_ids": sorted(exclude_doc_ids or ()),
                        "exclude_clause_ids": sorted(exclude_clause_ids or ()),
                    },
                    timeout=8.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return [
                        RetrievedPassage(
                            doc_id=r["doc_id"],
                            clause_id=r["clause_id"],
                            span=(int(r["span"][0]), int(r["span"][1])),
                            score=float(r["score"]),
                            snippet=r["snippet"],
                            snapshot_tag=r.get("snapshot_tag", self.snapshot_tag),
                        )
                        for r in data.get("results", [])
                    ]
            except httpx.HTTPError:
                pass

        if not self._cases or self._bm25 is None:
            return []

        ex_docs = exclude_doc_ids or set()
        ex_clauses = exclude_clause_ids or set()
        ex_fams = exclude_family_ids or set()

        q_tokens = _tokenize_lexical(query)
        bm25_scores = self._bm25.get_scores(q_tokens)
        q_vec = self._embed_texts([query])[0]
        dense_scores = self._dense_matrix @ q_vec

        eligible = [
            i
            for i, c in enumerate(self._cases)
            if c.doc_id not in ex_docs
            and c.clause_id not in ex_clauses
            and c.family_id not in ex_fams
        ]
        bm25_ranked = sorted(eligible, key=lambda i: float(bm25_scores[i]), reverse=True)
        dense_ranked = sorted(eligible, key=lambda i: float(dense_scores[i]), reverse=True)

        rrf_scores: dict[int, float] = defaultdict(float)
        k_rrf = 60.0
        for rank, idx in enumerate(bm25_ranked[: max(top_k * 4, 20)], start=1):
            rrf_scores[idx] += 1.0 / (k_rrf + rank)
        for rank, idx in enumerate(dense_ranked[: max(top_k * 4, 20)], start=1):
            rrf_scores[idx] += 1.0 / (k_rrf + rank)

        top_indices = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        results: list[RetrievedPassage] = []
        for idx in top_indices:
            c = self._cases[idx]
            snippet = c.circular_text[:800]
            score_val = float(rrf_scores[idx])
            if math.isnan(score_val):
                score_val = 0.0
            results.append(
                RetrievedPassage(
                    doc_id=c.doc_id,
                    clause_id=c.clause_id,
                    span=(0, len(snippet)),
                    score=round(score_val, 6),
                    snippet=snippet,
                    snapshot_tag=self.snapshot_tag,
                )
            )
        return results
