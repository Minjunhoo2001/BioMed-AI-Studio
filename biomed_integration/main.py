from pathlib import Path
from typing import Literal
import os
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from .repository import LiteratureRepository, DatabaseUnavailable
from .service import LiteratureService

class PaperSummary(BaseModel):
    pmid: str
    title: str
    journal: str | None = None
    year: str | None = None

class SearchResponse(BaseModel):
    query: str
    method: Literal["sqlite_literal_substring"]
    source: Literal["local_literature_db"]
    returned: int
    items: list[PaperSummary]

def create_app(db_path: Path):
    app = FastAPI(title="BioMed AI Studio Integration", version="0.1.0")
    repo = LiteratureRepository(db_path)
    service = LiteratureService(repo)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        try:
            count = repo.count()
        except DatabaseUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        return {"status": "ready", "papers": count}

    @app.get("/api/v1/literature/search", response_model=SearchResponse)
    def search(q: str = Query(min_length=2, max_length=200), limit: int = Query(default=5, ge=1, le=50)):
        try:
            return service.search(q, limit)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except DatabaseUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
    return app

def app_factory():
    # module path: project/outputs/module05_integration/biomed_integration/main.py
    default_db = Path(__file__).resolve().parents[3] / "data" / "biomed.db"
    return create_app(Path(os.environ.get("BIOMED_DB_PATH", str(default_db))))
