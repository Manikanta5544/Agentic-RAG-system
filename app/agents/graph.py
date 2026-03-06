from __future__ import annotations

import json
import logging
import re
import time
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from app.config import (
    GROQ_API_KEY, GROQ_MODEL, REGION_ALIASES,
    MIN_CONFIDENCE, MAX_RETRIES,
    TOTAL_JOBS, TOTAL_JOBS_PAGE, TOTAL_JOBS_SECTION, TOTAL_JOBS_VERBATIM,
    CORK_DEDICATED, CORK_TOTAL, NAT_DEDICATED, NAT_TOTAL,
    TABLE_32_PAGE, TABLE_71_PAGE,
    BASELINE_YEAR, BASELINE_EMP, TARGET_YEAR, TARGET_EMP, PROJ_YEARS,
)
from app.retrieval import store
from app.tools.calculator import cagr, regional_concentration

log = logging.getLogger(__name__)

# LLM singleton
_llm: Optional[ChatGroq] = None

def _get_llm() -> ChatGroq:
    global _llm
    if _llm is None:
        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY not set. Get a free key at https://console.groq.com")
        _llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY,
                        temperature=0.0, max_tokens=1024)
    return _llm


# State

class State(TypedDict):
    # Input
    query:      str
    verbose:    bool
    # Processing
    norm_query: str
    qtype:      Literal["factual", "comparative", "mathematical"]
    chunks:     list[dict]
    table:      Optional[dict]
    # Math
    calc:       Optional[dict]
    # Output
    draft:      str
    answer:     str
    citation:   dict
    math_detail:Optional[dict]
    confidence: float
    trace:      list[dict]
    # Control
    retries:    int
    t0:         float


# Helpers 

def _step(state: State, node: str, thought: str,
          action: str = None, obs: str = None) -> None:
    state["trace"].append({
        "step":        len(state["trace"]) + 1,
        "node":        node,
        "thought":     thought,
        "action":      action,
        "observation": obs,
        "elapsed_s":   round(time.time() - state["t0"], 3),
    })
    log.info(f"[{node}] {thought}" + (f" → {obs}" if obs else ""))


def _fmt_chunks(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        m = c["metadata"]
        parts.append(
            f"[Chunk {i} | p.{m.get('page','?')} | §{m.get('section','?')} "
            f"| precision={m.get('precision','?')} | score={c['rrf_score']:.4f}]\n"
            f"{c['text']}"
        )
    return "\n\n---\n\n".join(parts)