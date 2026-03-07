from __future__ import annotations
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=5, examples=["What is the total number of jobs reported?"])
    verbose: bool = Field(False, description="Include reasoning trace in response")


class Citation(BaseModel):
    page:    int
    section: str
    snippet: str
    source:  str = "State of the Cyber Security Sector in Ireland 2022"


class MathDetail(BaseModel):
    operation:        str
    formula:          str
    inputs:           dict[str, Any]
    result_formatted: str
    verified:         bool


class ReasoningStep(BaseModel):
    step:        int
    node:        str
    thought:     str
    action:      Optional[str] = None
    observation: Optional[str] = None


class QueryResponse(BaseModel):
    query:              str
    answer:             str
    citation:           Citation
    math_detail:        Optional[MathDetail]
    confidence:         float = Field(..., ge=0.0, le=1.0)
    query_type:         Literal["factual", "comparative", "mathematical"]
    reasoning_trace:    Optional[list[ReasoningStep]] = None
    model:              str = "llama-3.3-70b-versatile"
    retrieval_strategy: str = "Hybrid BM25 + Semantic (RRF)"


class IngestResponse(BaseModel):
    status:       str
    chunks:       int
    tables:       int
    duration_s:   float


class HealthResponse(BaseModel):
    status:     Literal["ok", "degraded"]
    indexed:    bool
    chunks:     int
    llm_ready:  bool
    message:    str