# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A local RAG (retrieval-augmented generation) service: a FastAPI app that answers
questions over an ingested PDF knowledge base. All model inference is local via an
**Ollama server expected at `http://localhost:11434`** — `phi` for generation and
`nomic-embed-text` for embeddings. There is no hosted/cloud LLM dependency.

## Commands

```bash
# Install deps (numpy/pypdf are unpinned — pip resolves latest)
pip install -r requirements.txt

# Prerequisite: Ollama must be running with both models pulled
ollama serve
ollama pull phi
ollama pull nomic-embed-text

# Ingest sample.pdf -> writes/overwrites vector_store.json (run from repo root)
python ingest_pdf.py

# Run the API (reload for dev)
uvicorn app.main:app --reload

# Smoke-test embeddings against a live Ollama
python test_embeddings.py
```

There is no test runner configured. `test_embeddings.py` is a script, not a suite —
its real `unittest` class (mocking `requests.post`) is commented out inside a triple-quoted
string at the bottom of the file; uncomment it to run with `python -m unittest test_embeddings`.

## Architecture

Request flow for `/ask` and `/ask-stream` (the two query endpoints, plus `/health`):

1. **Embed** the question — `EmbeddingClient.embed` → Ollama `/api/embeddings`.
2. **Retrieve** — `VectorStore.search` does brute-force cosine similarity over all
   in-memory embeddings, returns `top_k` candidates (20 for `/ask`, 15 in the streaming path).
3. **Rerank** — `Orchestrator.rerank` asks the LLM to return the indices of the top-3 most
   relevant chunks. Note: it `eval()`s the model's text response to parse the index list and
   falls back to the first-k docs on any parse failure.
4. **Generate** — builds a `Context:/Question:/Answer:` prompt and calls the LLM.
   `/ask` runs `generate` in an executor (sync client in async handler); `/ask-stream`
   yields newline-delimited JSON objects (`{"type":"token"|"citations"|"done"}`).
5. **Respond** — citations are formatted as `Page N (chunk page_N_chunk_i)`.

### Key boundaries

- `app/llm/base.py` — `LLMClient` ABC (`model_name`, `generate`, `generate_stream`).
  `OllamaClient` is the only implementation; swap providers by implementing this interface.
  Generation options (`num_predict=150`, `num_ctx=1024`, `temperature=0.2`, etc.) are
  hardcoded in `OllamaClient`.
- `app/core/orchestrator.py` — wires embedding + vector store + LLM together. Owns the
  retrieval→rerank→generate pipeline. Top-k constants live here (`TOP_K_RETRIEVAL`,
  `TOP_K_RERANKING`); the streaming endpoint in `main.py` re-implements the same pipeline
  inline rather than calling the orchestrator, so changes to the pipeline must be made in
  **both** places.
- `app/retrieval/` — `pdf_loader` (pypdf, page-aware), `chunker` (section-split then
  sentence-pack to ~200 tokens with 2-sentence overlap), `embeddings`, `vector_store`.
- `app/models/schemas.py` — Pydantic `AskRequest`/`AskResponse`. `confidence` is always 0.0
  (not yet computed).

### Vector store

`vector_store.json` is the entire persisted index (documents + embeddings as JSON arrays),
loaded fully into memory on `VectorStore()` construction and searched linearly — there is no
external vector DB. Re-running `ingest_pdf.py` rebuilds it from `sample.pdf`. Both the
ingestion and the app instantiate `VectorStore()` with the default path, so the file must
exist (or be regenerated) for queries to return results.

## Gotchas

- `numpy` and `pypdf` are required at runtime but unpinned in `requirements.txt` (every
  other dep is pinned).
- Clients hardcode `http://localhost:11434` and model names in `main.py` / `ingest_pdf.py`;
  there is no config/env loading despite `python-dotenv` being installed and an empty
  `app/config.py`.
