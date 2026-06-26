# RAG Project Structure for Job Matching

## Overview
This scaffold reflects a production-ready Retrieval Augmented Generation (RAG) flow for job match search + answer generation.

### Core phases
1. Ingestion & Search Stack
2. Generation, Safety & Delivery

## Directory Layout

src/
  ingestion/
    api_client.py          # fetch jobs from Remotive API or other sources
    cleaner.py             # strip HTML, normalize text, parse job metadata
    chunker.py             # recursive chunking and metadata inheritance
    pipeline.py            # ingestion loop orchestration and persistence

  search/
    filters.py             # hard filtering (experience, remote, salary)
    embeddings.py          # query + chunk embedding logic
    semantic_search.py     # FAISS vector search and top-K retrieval
    keyword_search.py      # BM25 / regex / token matching search
    reranker.py            # hybrid rank fusion and final chunk scoring
    datastore.py           # vector store / metadata index management

  generation/
    prompt_templates.py    # prompt glue, templates, and input shaping
    llm_client.py          # Google GenAI / Gemini API wrapper
    response_builder.py    # assemble final answer from top chunks
    retry_policy.py        # retry / backoff logic for LLM calls

  safety/
    input_guard.py         # prompt injection / PII / security checks
    output_guard.py        # hallucination checks and schema validation
    schema.py              # Pydantic schemas for answers and chunk data
    logging_middleware.py  # LangSmith decision tree / score logging

  delivery/
    ui.py                  # Streamlit UI composition and display logic
    api.py                 # optional HTTP endpoint layer for frontend
    response_format.py     # user-facing response formatting
    metrics.py             # response timings, coverage, user signals

  common/
    config.py              # shared env loading, constants, settings
    models.py              # shared pydantic models and types
    utils.py               # reusable helpers

## Flow Diagram

1. `ingestion.pipeline` loads job data from `ingestion.api_client`
2. `cleaner` strips HTML, normalizes text, and preserves metadata
3. `chunker` splits each job posting into ~800-char chunks
4. Chunks are stored with metadata in `search.datastore`
5. User query enters `safety.input_guard`
   - reject malicious/PII queries
6. `search.filters` applies metadata hard filters
7. `search.embeddings` encodes query for semantic search
8. `search.semantic_search` uses FAISS to retrieve top 20 chunks
9. `search.keyword_search` runs BM25/regex keyword matching top 20
10. `search.reranker` fuses semantic + keyword ranks
11. Top 5 chunks are selected for generation
12. `generation.prompt_templates` builds prompt with query + chunks
13. `generation.llm_client` calls Gemini / Google GenAI
14. `safety.output_guard` validates structure and flags hallucination
15. `safety.logging_middleware` logs decision tree to LangSmith
16. `delivery.ui` renders verified matches via Streamlit

## Recommended Production Components

- Data ingestion: scheduled ETL / cron job
- Vector store: FAISS + persistence or managed vector DB
- Embeddings: `text-embedding-3-small`
- Search: hybrid semantic + BM25 keyword ranking
- LLM orchestration: prompt glue + schema validation
- Safety: pre-query guard + post-generation output guard
- Monitoring: LangSmith logs, user telemetry, error alerts

## Files to add next
- `.env` for keys/config
- `requirements.txt` updates for `faiss-cpu`, `langchain`, `pydantic`, `streamlit`, `google-generativeai`
- `src/main.py` as app entrypoint
- `src/ingestion/README.md` with ingestion contract
- `src/search/README.md` with search/rank rules
- `src/generation/README.md` with prompt guard rules
- `src/safety/README.md` with safety flow
- `src/delivery/README.md` with UI storytelling
