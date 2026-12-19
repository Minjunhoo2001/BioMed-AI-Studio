<div align="center">
  <img src="docs/assets/banner.svg" alt="BioMed AI Studio — From literature to evidence" width="100%">
  <p><b>Biomedical literature discovery, evidence-grounded research and epidemiological data extraction.</b></p>
  <p><code>v1.0-rc8.2</code> · <code>Python</code> · <code>FastAPI</code> · <code>Streamlit</code> · <code>Ollama</code></p>
  <a href="README_CN.md">简体中文</a> · <a href="#product-preview">Product preview</a> · <a href="#features">Features</a> · <a href="#architecture">Architecture</a> · <a href="#quick-start">Quick start</a> · <a href="#evaluation-and-limitations">Evaluation</a>
</div>

## Overview

Research prototype, v1.0-rc8.2 maintenance candidate (not a stable or clinical product).

BioMed AI Studio integrates literature discovery, retrieval, evidence-grounded question answering, bounded research agents and structured epidemiological data extraction. It runs on a local workstation with SQLite, FastAPI, Streamlit and Ollama. PubMed queries and requested PMID records are sent to NCBI; the local library and model prompts otherwise stay on the workstation. The application is intended for a single user on loopback only, with no integrated authentication or public deployment support.

## Product preview

<div align="center">
  <img src="docs/screenshots/workspace.webp" width="100%" alt="Actual running biomedical research workspace with a 298-paper local library">
  <p><b>Research workspace</b> · Local library status and unified navigation across nine workspaces</p>
</div>

<table>
<tr><td width="50%" align="center"><a href="docs/screenshots/pubmed.webp"><img src="docs/screenshots/pubmed.webp" width="100%" alt="Actual PubMed search results"></a><b>PubMed discovery</b><br>Live query and result preview</td><td width="50%" align="center"><a href="docs/screenshots/library.webp"><img src="docs/screenshots/library.webp" width="100%" alt="Actual personal library browser"></a><b>Personal library</b><br>Local browsing and filters</td></tr>
<tr><td align="center"><a href="docs/screenshots/research-qa.webp"><img src="docs/screenshots/research-qa.webp" width="100%" alt="Research question form before submission"></a><b>Research Q&amp;A</b><br>Answer and sources layout, before submission</td><td align="center"><a href="docs/screenshots/extraction.webp"><img src="docs/screenshots/extraction.webp" width="100%" alt="Extraction input form before submission"></a><b>Data extraction</b><br>PMID or pasted text input, before submission</td></tr>
</table>

[Research Agent interface](docs/screenshots/agent.webp) · [Backend health and API contract](docs/screenshots/system-status.webp)

Screenshots were captured from the developer's running local application. Library counts and PubMed hits are session-specific observations, not benchmarks. Q&A, Agent and extraction screenshots show input states; they do not establish end-to-end model validation.

## Features

- PubMed ESearch/EFetch, preview, selective import and PMID deduplication into an explicitly writable SQLite snapshot.
- BM25, multilingual E5 dense retrieval, reciprocal rank fusion, optional MiniLM cross-encoder reranking; Han queries automatically rewritten to English for lexical modes, original text retained for dense retrieval.
- Persistent incremental embedding cache with per-document fingerprints, model identity and atomic replacement. Initial indexing is full; later changes encode only new/changed documents. Exact vector search, not an ANN database.
- Evidence-constrained RAG with PMID and case-sensitive normalized quote presence checks; abstention and rejected outputs. Quote presence does not establish entailment or scientific truth.
- Bounded tool-calling Agent and local MCP stdio count/detail tools; generated final answers remain unverified drafts.
- Hybrid HR/OR/RR and adjacent 95% CI extraction plus optional LLM field attribution; candidates require manual review. Unverified fields may be empty, not automatically imputed. Forest plots do not pool effects. No PDF/table ingestion or meta-analysis calculation.
- Nine research workspaces, session-only favorites, historical evaluation viewer and local exports.

## Architecture

<img src="docs/assets/architecture.svg" width="100%" alt="Logical architecture of BioMed AI Studio RC8.2">

<details>
<summary>Detailed component relationships</summary>

```mermaid
flowchart TD
    UI[Streamlit workspace] --> API[FastAPI loopback API]
    API --> PUB[PubMed discovery and import]
    PUB --> NCBI[NCBI E-utilities]
    PUB --> DB[(SQLite working library)]
    API --> RET[BM25 / E5 / RRF / rerank]
    RET --> DB
    RET --> IDX[Incremental vector cache]
    API --> RAG[Evidence-constrained RAG]
    RAG --> RET
    RAG --> Q[Local Ollama Qwen3-4B]
    API --> AG[Bounded agent]
    AG --> RET
    AG --> RAG
    AG --> MCP[MCP stdio count and detail]
    MCP --> DB
    AG --> Q
    API --> EX[Hybrid extraction]
    EX --> DB
    EX --> Q
    EX --> PARSE[Deterministic numeric parser]
    EX --> REV[Human review and export]
```

</details>

## Workspaces

| Discover & organize | Research & verify | Evaluate & monitor |
| --- | --- | --- |
| Research workspace | Research Q&A | Evaluation center |
| Literature retrieval | Research Agent | System status |
| PubMed online discovery | Research data extraction | |
| Personal library | | |

The updated interface includes the navigation, search forms and a two-column answer/source view. See the actual local UI captures above.

## Quick start

Existing compatible Python 3.11 environment recommended. The requirements file is inherited from the development environment; fresh installation is not certified. For a new environment, install a compatible PyTorch build from the official PyTorch installation instructions first (the inherited file pins a CUDA build with `+cu128`; it may need a platform-specific index), then install the remaining dependencies with `python -m pip install -r requirements.txt`. Do not overwrite your existing environment. Run `python -m pip check` and `python -m pytest -q`.

Install Ollama separately; prepare `qwen3:4b`. Cache `intfloat/multilingual-e5-small` and `cross-encoder/ms-marco-MiniLM-L6-v2` locally before starting if dense/rerank are required. Model download and setup are separate from the application's offline runtime. Review each model's terms. See `docs/REPRODUCIBILITY.md`.

For fictional demo data:

```bash
python make_demo_data.py
python launch_studio.py --data-dir demo_data
```

Open http://127.0.0.1:8505; API documentation at http://127.0.0.1:8014/docs. Stop with Ctrl+C. Demo identifiers are fictional and must not be cited. For real data, provide a compatible `biomed.db` with `papers(pmid,title,abstract,journal,year,doi,url,updated_at)`. A normal source DB is read-only; to enable PubMed imports, create a separate snapshot (`pubmed_live.snapshot(source_path, target_path)`). Do not share either database. Set `NCBI_EMAIL` to your contact email for service identification and review NCBI policy before use; do not submit private queries. Only one backend process per library; concurrent external edits are unsupported.

## Evaluation and limitations

The code includes deterministic regression tests and a final local pilot benchmark. Retrieval contract success is not relevance. RAG quote matching is not scientific correctness. Numeric extraction fixtures are not real-paper validation. See `docs/EVALUATION.md`. The release workflow exports private, editable human annotation files; they and all model responses remain outside the distributed source package. No stable release is approved by automatic tests alone.

## Release and licensing

Review `RELEASE_CHECKLIST.md`, third-party dependencies and model licenses before distribution. No open-source license has been assigned automatically; do not imply that public visibility grants reuse rights. No actual research data, abstracts, evaluation labels, runtime cache, credentials or model weights are shipped. See `SOURCE_MANIFEST.json` for source hashes.


## RC8.2 maintenance candidate
See [release hardening](docs/HARDENING.md). Historical metrics refer to earlier runs, not this candidate.
