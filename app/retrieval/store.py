from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Optional

from app.config import (
    CHROMA_DIR, EMBED_MODEL, COLLECTION, TOP_K, RRF_K,
    LOGS_DIR, REGION_ALIASES,
)

log = logging.getLogger(__name__)

# Module-level singletons (loaded once per process) ────────────────────────
_chroma_col  = None
_bm25        = None
_bm25_corpus: list[str]  = []
_bm25_metas:  list[dict] = []
_embed_model = None


def _col():
    global _chroma_col
    if _chroma_col is None:
        import chromadb
        from chromadb.config import Settings
        client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        _chroma_col = client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"})
    return _chroma_col


def _model():
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer(EMBED_MODEL)
    return _embed_model


def _ensure_bm25():
    global _bm25, _bm25_corpus, _bm25_metas
    if _bm25 is not None:
        return
    from rank_bm25 import BM25Okapi
    data  = _col().get(include=["documents", "metadatas"])
    docs  = data.get("documents") or []
    metas = data.get("metadatas") or []
    if not docs:
        return
    _bm25_corpus = docs
    _bm25_metas  = metas
    tokenised = [re.findall(r"\w+", d.lower()) for d in docs]
    _bm25 = BM25Okapi(tokenised)
    log.info(f"BM25 index built over {len(docs)} documents")


def resolve_query(query: str) -> str:
    """Resolve region aliases before retrieval."""
    q = query.lower()
    for alias, canonical in REGION_ALIASES.items():
        if alias in q:
            q = q.replace(alias, canonical)
            log.info(f"Alias resolved: '{alias}' → '{canonical}'")
    return q


def _rrf(lists: list[list[tuple[str, float]]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion over multiple ranked lists of (id, score)."""
    scores: dict[str, float] = defaultdict(float)
    for ranked in lists:
        for rank, (doc_id, _) in enumerate(ranked):
            scores[doc_id] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def search(query: str, top_k: int = TOP_K,
           prefer_exact: bool = False) -> list[dict]:
    """
    Hybrid BM25 + semantic search with RRF fusion.

    prefer_exact=True pushes approximate-precision chunks to the back,
    preventing the foreword's "over 7,500" from outranking §4.3's "7,351".
    """
    _ensure_bm25()
    norm = resolve_query(query)

    # Semantic retrieval
    n = _col().count()
    if n == 0:
        return []

    qvec = _model().encode([norm])[0].tolist()
    sem_res = _col().query(
        query_embeddings=[qvec],
        n_results=min(top_k * 2, n),
        include=["documents", "metadatas", "distances"],
    )
    sem_ranked: list[tuple[str, float]] = [
        (sem_res["ids"][0][i], 1 - sem_res["distances"][0][i])
        for i in range(len(sem_res["ids"][0]))
    ]
    # Build id→doc/meta maps
    id_to_doc  = {sem_res["ids"][0][i]: sem_res["documents"][0][i]
                  for i in range(len(sem_res["ids"][0]))}
    id_to_meta = {sem_res["ids"][0][i]: sem_res["metadatas"][0][i]
                  for i in range(len(sem_res["ids"][0]))}

    # BM25 retrieval
    bm25_ranked: list[tuple[str, float]] = []
    if _bm25 is not None:
        tokens = re.findall(r"\w+", norm.lower())
        scores = _bm25.get_scores(tokens)
        top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k * 2]
        for idx in top_idx:
            if scores[idx] <= 0:
                continue
            # Synthesise an id for BM25 results using first 80 chars of doc
            fake_id = re.sub(r"\W", "", _bm25_corpus[idx][:40])
            bm25_ranked.append((f"bm25_{idx}", scores[idx]))
            id_to_doc[f"bm25_{idx}"]  = _bm25_corpus[idx]
            id_to_meta[f"bm25_{idx}"] = _bm25_metas[idx] if idx < len(_bm25_metas) else {}

    # RRF fusion 
    fused = _rrf([sem_ranked, bm25_ranked])

    results = []
    for doc_id, rrf_score in fused[:top_k * 2]:
        if doc_id not in id_to_doc:
            continue
        meta = id_to_meta.get(doc_id, {})
        results.append({
            "text":      id_to_doc[doc_id],
            "metadata":  meta,
            "rrf_score": round(rrf_score, 6),
        })

    # Prefer exact-precision chunks when requested
    if prefer_exact:
        exact  = [r for r in results if r["metadata"].get("precision") == "exact"]
        approx = [r for r in results if r["metadata"].get("precision") != "exact"]
        results = exact + approx

    return results[:top_k]


def get_table(table_id: str) -> Optional[dict]:
    """Direct structured table lookup (bypasses vector search entirely)."""
    path = LOGS_DIR / "tables.json"
    if not path.exists():
        return None
    tables = json.loads(path.read_text())
    return tables.get(table_id)


def chunk_count() -> int:
    return _col().count()


def invalidate() -> None:
    """Reset singletons after re-ingestion."""
    global _chroma_col, _bm25, _bm25_corpus, _bm25_metas, _embed_model
    _chroma_col = _bm25 = _embed_model = None
    _bm25_corpus = []
    _bm25_metas  = []