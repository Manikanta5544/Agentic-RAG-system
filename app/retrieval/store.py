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


def chunk_count() -> int:
    return _col().count()