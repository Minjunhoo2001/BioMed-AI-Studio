# RC8.2 UI preview

This is a source-only UI review package based on the extracted RC8.2 portfolio source archive. It retains the existing version and API; no new stable release is claimed.

## Changes
- One navy/teal presentation theme across existing Streamlit pages.
- Branded collapsible sidebar, compact home navigation and a responsive container.
- Research Q&A and agent RAG output show claim/quote pairs beside retrieved-source metadata.
- The demo view suppresses outbound fictional PMID links.
- English and Chinese README, plus original documentation-brand SVGs.
- Existing backend, model providers, API client, retrieval, database, extraction and agent logic are unchanged.
- Source manifest refreshed to reflect the presentation changes.

## Verification performed
- All Python source files parsed with Python AST.
- A lightweight Streamlit call simulation navigated all nine workspaces and exercised six submit/check paths with synthetic in-memory API fixtures; RAG and Agent evidence output and synthetic PMID link suppression checked. Run `python tests/ui_preview_smoke.py` (requires the project's httpx dependency). This is not a real Streamlit AppTest, real API check, visual render, or scientific model validation.
- SVG assets parsed and the banner/architecture visually inspected after rendering.
- All original tracked source hashes matched before changes; backend files compared byte-for-byte after changes.
- In this environment Streamlit, pytest, Chromium, Torch and model dependencies are unavailable; the full test suite and browser end-to-end visual test could not be executed.

## Developer-side UI smoke check (December 18, 2026)

The developer supplied actual local screenshots of all nine workspaces. The home and library show 298 records and a read-only source database. PubMed returned an online search and a preview of results; the status page reported a healthy backend and presence of expected API routes. Other screenshots show the UI and inputs before model execution or file import: local retrieval completion, RAG generation, Agent execution, extraction, write-enabled library import and historical report loading have not been confirmed by the screenshots. These are not scientific or performance results. A selection of the real screenshots is included in the READMEs.

## Local verification (Windows)
1. Extract this package separately from your current project. Keep your existing project, environment, and knowledge base intact.
2. Activate the existing `llm` environment. Open PowerShell in the extracted folder.
3. Run `python -m pytest -q` in the existing environment.
4. Run `python make_demo_data.py` and `python launch_studio.py --data-dir demo_data`.
5. Check all nine pages, inspect Research Q&A, and verify both source and claim panels. Demo records are fictional; the UI does not make them research evidence. Dense and rerank modes require the cached models; the language model requires Ollama.
6. Stop with Ctrl+C. To use your own compatible DB, relaunch using the absolute directory that contains your existing `biomed.db`. Do not move or overwrite the database. Writable snapshots must remain separate from the original.
7. Capture completed model-operation results if desired; do not treat demo or mock data as model performance.

No original .env, private data, model weights, log files, Git history or cache is included. Do not publish the original large training-project archive. This preview has not been pushed to GitHub.
