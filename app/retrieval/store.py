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

# Module-level singletons (loaded once per process) 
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


def chunk_count() -> int:
    return _col().count()


def invalidate() -> None:
    """Reset singletons after re-ingestion."""
    global _chroma_col, _bm25, _bm25_corpus, _bm25_metas, _embed_model
    _chroma_col = _bm25 = _embed_model = None
    _bm25_corpus = []
    _bm25_metas  = []