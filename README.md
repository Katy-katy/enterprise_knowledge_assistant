# Enterprise Knowledge Assistant

A local RAG (retrieval-augmented generation) service. It answers questions over an
ingested PDF knowledge base using a FastAPI HTTP API, with all model inference running
locally through [Ollama](https://ollama.com) — no cloud LLM dependency.

- **Generation:** `phi`
- **Embeddings:** `nomic-embed-text`
- **Vector index:** a single in-memory JSON file (`vector_store.json`), searched by
  brute-force cosine similarity.

## How it works

```
question
   │
   ▼
embed (nomic-embed-text)
   │
   ▼
retrieve  ──►  brute-force cosine search over vector_store.json (top-k)
   │
   ▼
rerank    ──►  LLM picks the most relevant chunks
   │
   ▼
generate  ──►  phi answers from the assembled context
   │
   ▼
answer + citations  (Page N, chunk page_N_chunk_i)
```

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) running locally at `http://localhost:11434`

## Setup

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Start Ollama and pull the models
ollama serve
ollama pull phi
ollama pull nomic-embed-text

# 3. Build the vector index from sample.pdf (run from the repo root)
#    This reads sample.pdf and writes/overwrites vector_store.json
python ingest_pdf.py
```

## Running the API

```bash
uvicorn app.main:app --reload
```

The service listens on `http://localhost:8000` by default.

### Endpoints

| Method | Path                       | Description                                          |
| ------ | -------------------------- | ---------------------------------------------------- |
| `POST` | `/ask`                     | Returns a full JSON answer with citations and timing |
| `POST` | `/ask-stream` (`/ask_stream`) | Streams the answer as newline-delimited JSON         |
| `GET`  | `/health`                  | Health check                                         |

**Request body** (both `/ask` endpoints):

```json
{ "question": "What does the document say about ...?" }
```

**`/ask` response:**

```json
{
  "answer": "...",
  "citations": ["Page 3 (chunk page_3_chunk_1)"],
  "confidence": 0.0,
  "latency_ms": 1234.5,
  "model": "phi"
}
```

**`/ask-stream`** emits one JSON object per line:

```json
{"type": "token", "content": "..."}
{"type": "citations", "content": ["Page 3 (chunk page_3_chunk_1)"]}
{"type": "done"}
```

### Examples

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is described in the document?"}'

curl -N -X POST http://localhost:8000/ask-stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What is described in the document?"}'
```

## Project layout

```
app/
  main.py                  FastAPI app and endpoints
  core/orchestrator.py     retrieve → rerank → generate pipeline
  llm/
    base.py                LLMClient interface (swap providers here)
    ollama_client.py       Ollama implementation
  retrieval/
    pdf_loader.py          page-aware PDF text extraction
    chunker.py             section + sentence chunking
    embeddings.py          embedding client (Ollama)
    vector_store.py        in-memory cosine-similarity index
  models/schemas.py        Pydantic request/response models
ingest_pdf.py              builds vector_store.json from sample.pdf
test_embeddings.py         embedding smoke test
```

## Notes

- Ollama base URLs and model names are currently hardcoded in `app/main.py` and
  `ingest_pdf.py`.
- `confidence` in the `/ask` response is not yet computed and is always `0.0`.
