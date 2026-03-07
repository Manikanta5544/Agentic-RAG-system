from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.config import LOGS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOGS_DIR / "server.log"),
    ],
)
log = logging.getLogger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.retrieval.store import chunk_count
    n = chunk_count()
    if n:
        log.info(f"Ready — {n} chunks indexed")
    else:
        log.warning("Not indexed. Call POST /ingest before querying.")
    yield
    log.info("Shutdown")


app = FastAPI(
    title="Cyber Ireland 2022 — Agentic RAG",
    description=(
        "Answers questions about the *State of the Cyber Security Sector in Ireland 2022* "
        "report using a LangGraph agent, hybrid BM25 + semantic retrieval, "
        "and a Python calculator for verified arithmetic."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.time()
    response = await call_next(request)
    response.headers["X-Process-Time"] = f"{time.time() - t:.4f}s"
    return response


@app.exception_handler(Exception)
async def global_error(request: Request, exc: Exception):
    log.exception(f"Unhandled error on {request.url}")
    return JSONResponse(status_code=500, content={"error": str(exc)})


app.include_router(router)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)