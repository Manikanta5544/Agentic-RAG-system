## Quick Start
```bash
pip install -r requirements.txt
cp .env.example .env          # add GROQ_API_KEY
uvicorn main:app --reload --port 8000
# then POST /ingest, then POST /query
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/ingest` | Parse PDF and build vector index (run once) |
| POST | `/query` | Ask a question |
| GET | `/health` | System health check |