# BioMed AI Studio v1.0-rc1

Local biomedical literature research workspace | 本地医学科研助手

Research prototype, not a clinical decision system. Citation/quote matching is not scientific entailment. Agent drafts are unverified. No public network deployment is supported in this release candidate (no integrated authentication or TLS).

## Architecture

Streamlit → FastAPI → Retrieval (BM25, E5, RRF, MiniLM) / RAG / Agent → read-only SQLite, local Ollama Qwen3-4B; MCP stdio supports count and PMID detail. Query rewriting is optional. Evaluation code is included, not research data or evaluation labels.

## Run (existing project, Windows PowerShell)

Activate the existing `llm` environment and run from the release folder:

```powershell
python launch_studio.py --data-dir "D:\LLM\BioMed-AI-Studio\data"
```

Stop any old studio first (Ctrl+C in its terminal); ports 8014 and 8505 must be free. Open http://127.0.0.1:8505; API docs http://127.0.0.1:8014/docs. Ctrl+C stops owned services. No data writes to the source database; retrieval cache is in `.runtime/`.

## Reproduce without private data

Python 3.11 recommended, in a separate environment: `pip install -r requirements.txt` (direct dependencies from the development environment; platform-specific Torch setup may be required). Install Ollama separately and prepare `qwen3:4b` locally. Prepare cached `intfloat/multilingual-e5-small` and `cross-encoder/ms-marco-MiniLM-L6-v2` if using dense or rerank modes. No model is automatically downloaded.

```bash
python make_demo_data.py
python launch_studio.py --data-dir demo_data
python -m pytest -q
```

Demo records and identifiers are fictional. Do not follow demo PMID links as citations or use demo model answers for research. The demo database is never included in the distributed archive. To use real data supply a compatible `papers` table (`pmid,title,abstract,journal,year,doi,url,updated_at`) in `biomed.db`, and optionally an existing compatible embedding index under `embeddings/literature_index.npz`.

## API

- GET `/health`, `/ready`, `/api/v1/literature/search`
- GET `/api/v1/retrieval/search` (q, mode, top_k, rewrite)
- POST `/api/v1/rag/answer` (question, mode, top_k, rewrite)
- POST `/api/v1/agent/run` (question, backend: direct or mcp)

## Evaluation

`evaluation/biomed_eval06.py` is the previous benchmark implementation. Use the Lesson 1.6 notebook for repeated requests, latency, candidate-pool relevance labels, quote checks and Agent tool evaluation. Manual relevance, entailment and scientific accuracy are not inferred from HTTP 200. No production-level clinical claims.

## Release gates

Review RELEASE_CHECKLIST.md. Source manifest records origin and hashes; final bundle is a release candidate pending local/manual evaluation. Verify local models and all UI pages before v1.0. Review code, data and third-party licenses before public upload; no license is assigned automatically.
