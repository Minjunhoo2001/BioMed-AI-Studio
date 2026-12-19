import os
from pathlib import Path
from typing import Literal
from fastapi import HTTPException, Query
from pydantic import BaseModel
from .main import create_app as create_baseline_app
from .repository import DatabaseUnavailable
from .retrieval import RetrievalService, RetrievalUnavailable

Mode=Literal["bm25","dense","hybrid","rerank"]
class RetrievalHit(BaseModel):
    rank:int
    pmid:str
    title:str
    journal:str|None=None
    year:str|None=None
    url:str|None=None
    score:float
class RetrievalResponse(BaseModel):
    query:str
    effective_sparse_query:str|None=None
    requested_mode:Mode
    actual_mode:Mode
    score_type:str
    returned:int
    eligible_papers:int
    index_status:str
    index_stats:dict|None=None
    warnings:list[str]
    items:list[RetrievalHit]

def create_app(db, original_index, workspace, service=None):
    app=create_baseline_app(db)
    app.version="0.2.0"
    engine=service if service is not None else RetrievalService(db,original_index,workspace)
    app.state.retrieval=engine
    @app.get("/api/v1/retrieval/search",response_model=RetrievalResponse,tags=["Retrieval"])
    def retrieve(q:str=Query(min_length=2,max_length=300),mode:Mode="hybrid",top_k:int=Query(5,ge=1,le=50),rewrite:bool=False):
        if len(q.strip())<2:
            raise HTTPException(422,"Query is too short after trimming.")
        try:
            return engine.search(q,mode,top_k,rewrite)
        except (DatabaseUnavailable,RetrievalUnavailable) as exc:
            raise HTTPException(503,str(exc)) from exc
    return app

def app_factory():
    # Set before loading HF modules; model paths are also explicitly local.
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    root=Path(__file__).resolve().parents[3]
    workspace=Path(__file__).resolve().parents[1]
    return create_app(root/"data"/"biomed.db",root/"data"/"embeddings"/"literature_index.npz",workspace)
