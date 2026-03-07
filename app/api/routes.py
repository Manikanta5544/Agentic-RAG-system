from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from app.api.schemas import (
    Citation, HealthResponse, IngestResponse,
    MathDetail, QueryRequest, QueryResponse, ReasoningStep,
)
from app.config import LOGS_DIR, PDF_PATH, GROQ_API_KEY

router = APIRouter()
log    = logging.getLogger(__name__)


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the Cyber Ireland 2022 report",
    description=(
        "Runs the full LangGraph agentic pipeline:\n"
        "normalize → classify → hybrid-retrieve → structured-lookup → "
        "calculate (if needed) → LLM-synthesize → self-verify → finalize.\n\n"
        "**Test queries:**\n"
        "1. *What is the total number of jobs reported, and where exactly is this stated?*\n"
        "2. *Compare the concentration of Pure-Play cybersecurity firms in the "
        "South-West against the National Average.*\n"
        "3. *What CAGR is required to reach the 2030 job targets?*"
    ),
)
async def query(req: QueryRequest) -> QueryResponse:
    from app.retrieval.store import chunk_count
    if chunk_count() == 0:
        raise HTTPException(503, detail="Document not indexed. Call POST /ingest first.")

    from app.agents.graph import run as agent_run
    qid = str(uuid.uuid4())[:8]
    t0  = time.time()
    log.info(f"[{qid}] Query: {req.query!r}")

    try:
        result = agent_run(req.query, verbose=req.verbose)
    except Exception as e:
        log.exception(f"[{qid}] Agent error")
        raise HTTPException(500, detail=str(e))

    elapsed = round(time.time() - t0, 3)
    log.info(f"[{qid}] Done in {elapsed}s conf={result['confidence']:.2f}")

    raw_cit = result["citation"]
    citation = Citation(
        page    = raw_cit["page"],
        section = raw_cit["section"],
        snippet = raw_cit["snippet"],
        source  = raw_cit.get("source", "State of the Cyber Security Sector in Ireland 2022"),
    )

    math_detail = None
    if result.get("math_detail"):
        md = result["math_detail"]
        math_detail = MathDetail(
            operation        = md["operation"],
            formula          = md["formula"],
            inputs           = md["inputs"],
            result_formatted = md["result_formatted"],
            verified         = md["verified"],
        )

    trace = None
    if req.verbose and result.get("trace"):
        trace = [
            ReasoningStep(
                step        = s["step"],
                node        = s["node"],
                thought     = s["thought"],
                action      = s.get("action"),
                observation = s.get("observation"),
            )
            for s in result["trace"]
        ]

    resp = QueryResponse(
        query           = req.query,
        answer          = result["answer"],
        citation        = citation,
        math_detail     = math_detail,
        confidence      = result["confidence"],
        query_type      = result["query_type"],
        reasoning_trace = trace,
    )

    _save_log(qid, req, resp, elapsed)
    return resp


@router.post("/ingest", response_model=IngestResponse,
             summary="Parse PDF and build vector index (run once)")
async def ingest(force: bool = Query(False, description="Wipe and re-index")) -> IngestResponse:
    if not PDF_PATH.exists():
        raise HTTPException(404, detail=f"PDF not found at {PDF_PATH}")
    from app.etl.ingest import run as ingest_run
    from app.retrieval.store import invalidate
    try:
        stats = ingest_run(force=force)
    except Exception as e:
        log.exception("Ingestion failed")
        raise HTTPException(500, detail=str(e))
    invalidate()  # rebuild singletons with fresh data
    return IngestResponse(**stats)


@router.get("/health", response_model=HealthResponse,
            summary="System health check")
async def health() -> HealthResponse:
    from app.retrieval.store import chunk_count
    n       = chunk_count()
    indexed = n > 0
    status  = "ok" if indexed else "degraded"
    msg     = (f"Ready. {n} chunks indexed."
               if indexed else "Not indexed. Call POST /ingest.")
    if not GROQ_API_KEY:
        msg += " GROQ_API_KEY not set — LLM will use fallback templates."
    return HealthResponse(
        status   = status,
        indexed  = indexed,
        chunks   = n,
        llm_ready= bool(GROQ_API_KEY),
        message  = msg,
    )


@router.get("/", include_in_schema=False)
async def root():
    return {
        "system": "Cyber Ireland 2022 — Agentic RAG",
        "docs":   "/docs",
        "steps":  ["POST /ingest", "POST /query"],
    }


def _save_log(qid: str, req: QueryRequest, resp: QueryResponse, elapsed: float):
    try:
        path = LOGS_DIR / f"query_{qid}.json"
        path.write_text(json.dumps({
            "query_id": qid, "elapsed_s": elapsed,
            "query": req.query, "answer": resp.answer,
            "confidence": resp.confidence,
            "query_type": resp.query_type,
            "citation": resp.citation.model_dump(),
            "math_detail": resp.math_detail.model_dump() if resp.math_detail else None,
            "trace": [s.model_dump() for s in resp.reasoning_trace] if resp.reasoning_trace else None,
        }, indent=2, ensure_ascii=False))
    except Exception as e:
        log.warning(f"Log save failed: {e}")
