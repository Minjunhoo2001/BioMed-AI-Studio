# Portfolio and interview notes

**BioMed AI Studio | Local Biomedical Research Assistant**

- Designed and integrated a local biomedical literature platform using Python, FastAPI, Streamlit, SQLite, Ollama and MCP, with PubMed discovery and validated, deduplicated ingestion.
- Implemented multilingual hybrid retrieval, optional reranking and content-fingerprint-based incremental embedding updates to reuse unchanged document vectors.
- Built source-traceable RAG, bounded tool-calling agents and a hybrid epidemiological effect-size extractor combining deterministic numeric parsing with optional LLM field attribution and human review.
- Established automated regression tests, local benchmark workflows and versioned source-only release packaging with database isolation and provenance checks.

Only add measured numbers after checking the final report; report denominators, test conditions and limitations. Do not claim clinical deployment, external validation, semantic accuracy or that the application performs meta-analysis. Be ready to explain: why BM25 plus dense; why quote matching is not entailment; why a regex can outperform an LLM for exact numeric parsing; how content hashes invalidate vectors; how you prevent mixed-model effect attribution; how to separate engineering tests from scientific evaluation. Distinguish what you personally implemented, adapted or verified with AI assistance.
