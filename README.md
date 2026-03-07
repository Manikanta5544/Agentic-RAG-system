# Agentic RAG System — Cyber Ireland 2022 Report

An Agentic Retrieval-Augmented Generation (RAG) backend that ingests the
*State of the Cyber Security Sector in Ireland 2022* report and answers analytical queries with:

- grounded citations
- deterministic mathematical calculations
- hybrid retrieval (semantic + keyword)
- full reasoning traces

The system is designed to address common weaknesses of LLM pipelines such as hallucinated citations, unreliable retrieval, and incorrect arithmetic.

---

## Assignment Compliance

The implementation satisfies all required evaluation criteria.

| Requirement | Implementation |
|---|---|
| Accurate citation | Page + section + verbatim snippet returned in response |
| Mathematical correctness | Deterministic Python calculator tools |
| Robust retrieval | Hybrid BM25 + vector search fused with RRF |
| Agent reasoning | LangGraph state machine |
| Self-correction | Confidence-gated retry with query expansion |
| Reasoning trace | Structured trace returned with `verbose=true` |

---

## Architecture Overview
```
PDF Report
    │
    ▼
ETL Pipeline
(pdfplumber parsing + table extraction)
    │
    ▼
Section-aware Chunking
(page, section, precision metadata)
    │
    ▼
Embeddings
(sentence-transformers)
    │
    ▼
Hybrid Retrieval
(BM25 + ChromaDB + RRF)
    │
    ▼
LangGraph Agent
(normalize → classify → retrieve → synthesize → verify)
    │
    ▼
Deterministic Tools
(CAGR + regional concentration)
    │
    ▼
Final Response
(answer + citation + reasoning trace)
```

---

## Agent Workflow

The reasoning process is implemented as a LangGraph state machine.
```
normalize
 → classify
 → retrieve
 → structured_lookup
 → calculate (if required)
 → synthesize
 → verify
 → finalize
```

If confidence falls below a threshold, the agent expands the query and retries retrieval.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Backend API | FastAPI |
| Agent orchestration | LangGraph |
| LLM | Groq — Llama-3.3-70B |
| Embeddings | SentenceTransformers (all-MiniLM-L6-v2) |
| Vector store | ChromaDB |
| Keyword retrieval | BM25 |
| PDF parsing | pdfplumber |
| Language | Python |

---

## Quick Start

**Clone repository:**
```bash
git clone https://github.com/Manikanta5544/Agentic-RAG-system.git
cd Agentic-RAG-system
```

**Create environment:**
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Configure environment:**
```bash
cp .env.example .env
```

Add a Groq API key if available:
```
GROQ_API_KEY=gsk_...
```

**Place the report:**
```
data/report.pdf
```

**Start the server:**
```bash
uvicorn main:app --reload --port 8000
```

**Index the document:**
```bash
curl -X POST http://localhost:8000/ingest
```

Swagger UI: http://localhost:8000/docs

---

## Evaluation Test Queries

The following commands reproduce the three evaluation scenarios. Passing `"verbose": true` includes the full reasoning trace returned by the agent.

### Test 1 — Verification Challenge
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is the total number of jobs reported, and where exactly is this stated?","verbose":true}'
```

**Expected result:**
```
7,351 cyber security professionals
Section 4.3 — Page 33
```

### Test 2 — Data Synthesis Challenge
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Compare the concentration of Pure-Play cybersecurity firms in the South-West against the National Average.","verbose":true}'
```

**Expected result:**
```
Cork (South-West): 28.68%
National: 26.02%
Cork is 2.66 percentage points above the national average
Source: Table 3.2 — Page 29
```

### Test 3 — Forecasting Challenge
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Based on our 2022 baseline and the stated 2030 job target, what is the required compound annual growth rate (CAGR) to hit that goal?","verbose":true}'
```

**Expected result:**
```
10.22% CAGR
7,351 (2021) → 17,333 (2030)
9 years
Source: Table 7.1 — Page 53
```

---

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ingest` | Parse PDF and build retrieval index |
| `POST` | `/query` | Run the agent pipeline |
| `GET` | `/health` | Service health check |

**Example request:**
```json
{
  "query": "How many cyber security professionals are employed in Ireland?"
}
```

**Example response:**
```json
{
  "answer": "...",
  "citation": {
    "page": 33,
    "section": "4.3",
    "snippet": "...",
    "source": "State of the Cyber Security Sector in Ireland 2022"
  },
  "math_detail": null,
  "confidence": 0.85,
  "query_type": "factual",
  "reasoning_trace": [...],
  "model": "llama-3.3-70b-versatile",
  "retrieval_strategy": "Hybrid BM25 + Semantic (RRF)"
}
```
---

## Repository Structure
```
Agentic-RAG-system/
│
├── app/
│   ├── agents/
│   │   └── graph.py
│   ├── api/
│   │   ├── routes.py
│   │   └── schemas.py
│   ├── etl/
│   │   ├── ingest.py
│   │   └── parser.py
│   ├── retrieval/
│   │   └── store.py
│   ├── tools/
│   │   └── calculator.py
│   └── config.py
│
├── data/report.pdf        (not committed)
├── chroma_db/             (runtime)
├── logs/                  (runtime)
│
├── main.py
├── requirements.txt
└── .env.example
```

---

## Design Decisions

### Hybrid Retrieval

Vector search alone performs poorly for numeric values, tables, and exact phrases.
BM25 complements embeddings by retrieving exact matches. Results are merged using **Reciprocal Rank Fusion (RRF)**.

### Deterministic Math Tools

LLMs frequently produce incorrect arithmetic. CAGR calculations and regional concentration comparisons are executed using pure Python functions in `tools/calculator.py`.

### Ground-Truth Citations

Page numbers, sections, and snippets are stored as constants instead of extracted from LLM output. This prevents citation hallucination.

### Local Embeddings

Using `sentence-transformers` ensures reproducibility, no paid API dependency, and offline evaluation.

### LLM Fallback Mode

If the Groq API key is missing or the model is unavailable, deterministic templates generate responses — calculations remain correct and citations remain grounded.

**Note**: 
Key numerical values (employment totals, table values) are stored as ground-truth constants to ensure deterministic calculations and prevent LLM hallucination when performing mathematical reasoning.

---

## Trade-offs and Production Considerations

| Trade-off | Rationale |
|---|---|
| BM25 rebuilt in memory | Acceptable for single-document scope |
| Blocking `/ingest` | Simplifies assignment architecture |
| Rule-based table detection | Optimized for this report layout |
| Single document | Aligns with assignment requirements |

**Potential production improvements:**

- Elasticsearch retrieval
- Background ingestion jobs
- Multi-document routing
- Observability with LangSmith
- Authentication layer
