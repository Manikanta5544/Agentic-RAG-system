from __future__ import annotations

import uvicorn
from fastapi import FastAPI

app = FastAPI(
    title="Cyber Ireland 2022 — Agentic RAG",
    version="1.0.0",
)


@app.get("/", include_in_schema=False)
async def root():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)