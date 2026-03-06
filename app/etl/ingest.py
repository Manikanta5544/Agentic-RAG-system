from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from app.config import PDF_PATH, LOGS_DIR, CHROMA_DIR, EMBED_MODEL, COLLECTION
from app.etl.parser import parse_pdf

log = logging.getLogger(__name__)


def run(force: bool = False) -> dict:
    # Deferred imports — heavy packages loaded only when ingesting
    import chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )

    col = client.get_or_create_collection(
        COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    if col.count() > 0 and not force:
        log.info(f"Already indexed ({col.count()} chunks). Pass force=True to re-run.")
        tables_path = LOGS_DIR / "tables.json"
        tables = json.loads(tables_path.read_text()) if tables_path.exists() else {}
        return {"status": "already_indexed", "chunks": col.count(),
                "tables": len(tables), "duration_s": 0}

    if force:
        client.delete_collection(COLLECTION)
        col = client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"})

    log.info("Parsing PDF…")
    chunks, tables = parse_pdf(PDF_PATH)
    log.info(f"Parsed {len(chunks)} chunks, {len(tables)} tables")

    log.info(f"Embedding with {EMBED_MODEL}…")
    model = SentenceTransformer(EMBED_MODEL)
    texts = [c.text for c in chunks]
    embeddings = model.encode(texts, batch_size=32,
                              show_progress_bar=False).tolist()

    # Upsert in batches to avoid memory issues with large datasets
    BATCH = 100
    for i in range(0, len(chunks), BATCH):
        batch_c = chunks[i:i+BATCH]
        batch_e = embeddings[i:i+BATCH]
        col.upsert(
            ids=[c.chunk_id for c in batch_c],
            documents=[c.text for c in batch_c],
            embeddings=batch_e,
            metadatas=[c.metadata for c in batch_c],
        )

    # Persist structured tables
    tables_path = LOGS_DIR / "tables.json"
    tables_path.write_text(json.dumps(tables, indent=2, ensure_ascii=False))

    duration = round(time.time() - t0, 2)
    log.info(f"Ingestion done in {duration}s — {col.count()} chunks stored")
    return {"status": "ok", "chunks": col.count(),
            "tables": len(tables), "duration_s": duration}


if __name__ == "__main__":
    import argparse, sys
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    result = run(force=args.force)
    print(json.dumps(result, indent=2))