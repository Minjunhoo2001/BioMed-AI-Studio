from pathlib import Path
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
from contextlib import closing
import numpy as np
import pandas as pd
from .repository import DatabaseUnavailable

class RetrievalUnavailable(Exception):
    pass

MODEL = "intfloat/multilingual-e5-small"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
RETRACTION = r"^\s*(?:retracted\b|retraction\b|withdrawn\b|withdrawal\b|notice of retraction\b)"

def load_corpus(db):
    db = Path(db)
    if not db.is_file():
        raise DatabaseUnavailable("Literature database is missing.")
    try:
        with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro", uri=True, timeout=3)) as conn:
            conn.execute("PRAGMA query_only=ON")
            df = pd.read_sql_query("SELECT pmid,title,abstract,journal,year,url FROM papers WHERE title IS NOT NULL AND TRIM(title) != '' ORDER BY pmid", conn)
    except (sqlite3.Error, pd.errors.DatabaseError, OSError) as exc:
        raise DatabaseUnavailable("Cannot read the literature corpus.") from exc
    if df.empty or df["pmid"].isna().any():
        raise RetrievalUnavailable("Empty or invalid literature corpus.")
    df["pmid"] = df["pmid"].astype(str)
    if df["pmid"].duplicated().any():
        raise RetrievalUnavailable("Duplicate PMID in corpus.")
    df["abstract"] = df["abstract"].fillna("").astype(str)
    return df

def corpus_documents(df):
    return ("passage: " + df["title"] + "\n" + df["abstract"]).tolist()

def corpus_hash(df):
    return hashlib.sha256(json.dumps(list(zip(df["pmid"], corpus_documents(df))), ensure_ascii=False).encode("utf-8")).hexdigest()

def local_model(name):
    # No download: only resolve an existing Hugging Face cache snapshot.
    from huggingface_hub import snapshot_download
    p = Path(name)
    if p.is_dir():
        return str(p.resolve())
    return snapshot_download(repo_id=name, local_files_only=True)

def read_index(path, df, expected_hash):
    if not Path(path).is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as x:
            vec = x["embeddings"]
            ids = x["pmids"].astype(str)
            if (x["corpus_hash"].item()!=expected_hash or
                not np.array_equal(ids,df["pmid"].to_numpy(dtype=str)) or
                vec.ndim!=2 or vec.shape[0]!=len(df) or vec.shape[1]<1 or
                not np.isfinite(vec).all() or
                not np.allclose(np.linalg.norm(vec,axis=1),1,atol=0.02)):
                return None
            return vec, str(x["model"].item())
    except (OSError, ValueError, KeyError, TypeError):
        return None

def prepare_index(df, original, workspace):
    # Never write original. Keep a local-path index for the old SemanticSearch class.
    h=corpus_hash(df)
    target=Path(workspace)/"retrieval_cache"/"literature_index.npz"
    target.parent.mkdir(parents=True,exist_ok=True)
    for source, label in ((target,"workspace_reused"),(original,"original_reused")):
        cached=read_index(source,df,h)
        if cached is None:
            continue
        vectors, model_name=cached
        try:
            model_path=local_model(model_name)
        except Exception:
            continue
        if source==target and model_name==model_path:
            return target,label
        break
    else:
        model_path=local_model(MODEL)
        from sentence_transformers import SentenceTransformer
        encoder=SentenceTransformer(model_path,device="cpu",local_files_only=True)
        vectors=encoder.encode(corpus_documents(df),batch_size=8,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
        del encoder
        label="rebuilt_in_workspace"
    with tempfile.NamedTemporaryFile(dir=target.parent,suffix=".npz",delete=False) as f:
        tmp=Path(f.name)
    try:
        np.savez_compressed(tmp,embeddings=vectors,pmids=df["pmid"].to_numpy(dtype=str),model=np.array(model_path),corpus_hash=np.array(h))
        if read_index(tmp,df,h) is None:
            raise RetrievalUnavailable("Generated index failed validation.")
        os.replace(tmp,target)
    finally:
        tmp.unlink(missing_ok=True)
    return target,label

def clean_scalar(x):
    return None if pd.isna(x) else str(x)

class RetrievalService:
    def __init__(self, db, original_index, workspace, dense_factory=None, reranker_factory=None, rewriter_factory=None):
        self.db=Path(db); self.original_index=Path(original_index); self.workspace=Path(workspace)
        self.dense_factory=dense_factory; self.reranker_factory=reranker_factory; self.rewriter_factory=rewriter_factory
        self.lock=threading.RLock()
        self.df=None; self.bm25=None; self.dense=None; self.reranker=None; self.rewriter=None
        self.index_state="not_loaded"

    def _corpus(self):
        if self.df is None:
            df=load_corpus(self.db)
            eligible=df[~df["title"].str.contains(RETRACTION,case=False,regex=True,na=False)].copy().reset_index(drop=True)
            if eligible.empty:
                raise RetrievalUnavailable("No eligible papers.")
            self.df=df; self.eligible=eligible
            self.metadata=eligible.set_index("pmid").to_dict("index")

    def _bm25(self):
        if self.bm25 is None:
            from src.bm25_search import BM25Search
            self.bm25=BM25Search(self.eligible)
        return self.bm25

    def _dense(self):
        if self.dense is None:
            if self.dense_factory:
                self.dense=self.dense_factory(self.df); self.index_state="test_double"
            else:
                from src.semantic_search import SemanticSearch
                path,state=prepare_index(self.df,self.original_index,self.workspace)
                self.dense=SemanticSearch(path,device="cpu")
                self.index_state=state
        return self.dense

    def _reranker(self):
        if self.reranker is None:
            if self.reranker_factory:
                self.reranker=self.reranker_factory()
            else:
                from src.reranker import LiteratureReranker
                self.reranker=LiteratureReranker(model_name=local_model(RERANKER),device="cpu")
        return self.reranker

    def _rewriter(self):
        if self.rewriter is None:
            if self.rewriter_factory:
                self.rewriter=self.rewriter_factory()
            else:
                from src.query_rewriter import QueryRewriter
                self.rewriter=QueryRewriter(model="qwen3:4b")
        return self.rewriter

    def search(self, query, mode, top_k, rewrite=False):
        query=query.strip()
        if len(query)<2 or len(query)>300 or not 1<=top_k<=50:
            raise ValueError("Invalid query or top_k.")
        if mode not in {"bm25","dense","hybrid","rerank"}:
            raise ValueError("Unknown retrieval mode.")
        with self.lock:
            try:
                self._corpus()
                warnings=[]; actual=mode; effective=query
                chinese=bool(re.search(r"[\u4e00-\u9fff]",query))
                if mode=="bm25":
                    if rewrite:
                        try: effective=self._rewriter().rewrite(query)
                        except Exception:
                            warnings.append("Query rewriting failed; original query used.")
                    if re.search(r"[\u4e00-\u9fff]",effective):
                        warnings.append("Existing BM25 tokenizer is English-oriented; try dense or enable rewrite.")
                    frame=self._bm25().search(effective,top_k=top_k); score="bm25_score"
                elif mode=="dense":
                    engine=self._dense()
                    frame=engine.search(query,top_k=len(engine.pmids)); score="similarity"
                else:
                    from src.hybrid_search import HybridSearch
                    hybrid=HybridSearch(self._bm25(),self._dense(),self._rewriter() if rewrite else None,self.eligible)
                    candidate_k=max(50,top_k)
                    if mode=="hybrid":
                        output=hybrid.search(query,top_k=top_k,candidate_k=candidate_k)
                        frame=output["results"]; score="rrf_score"
                    else:
                        from src.reranker import AdvancedLiteratureSearch
                        advanced=AdvancedLiteratureSearch(hybrid,self._reranker())
                        output=advanced.search(query,top_k=top_k,candidate_k=candidate_k)
                        frame=output["reranked_results"]
                        if output.get("rerank_error"):
                            actual="hybrid"; score="rrf_score"; warnings.append("Reranking skipped or failed; hybrid ranking returned.")
                        else:
                            score="reranker_score"
                    effective=output["rewritten_query"]
                    if output.get("rewrite_error"):
                        warnings.append("Query rewriting failed; original query used.")
                    elif chinese and not rewrite:
                        warnings.append("Query rewriting disabled; sparse retrieval may miss Chinese terms.")
                items=[]; seen=set()
                for record in frame.to_dict("records"):
                    pmid=str(record["pmid"])
                    if pmid in seen or pmid not in self.metadata:
                        continue
                    value=float(record[score])
                    if not np.isfinite(value):
                        raise RetrievalUnavailable("Non-finite retrieval score.")
                    seen.add(pmid); meta=self.metadata[pmid]
                    items.append({"rank":len(items)+1,"pmid":pmid,"title":str(meta["title"]),"journal":clean_scalar(meta["journal"]),"year":clean_scalar(meta["year"]),"url":clean_scalar(meta["url"]),"score":value})
                    if len(items)==top_k: break
                return {"query":query,"effective_sparse_query":effective if mode!="dense" else None,"requested_mode":mode,"actual_mode":actual,"score_type":score,"returned":len(items),"eligible_papers":len(self.eligible),"index_status":self.index_state,"warnings":warnings,"items":items}
            except (DatabaseUnavailable, RetrievalUnavailable):
                raise
            except Exception as exc:
                # Keep raw exceptions out of HTTP responses; class name helps local troubleshooting.
                raise RetrievalUnavailable(f"{mode} is unavailable ({type(exc).__name__}). Check local model cache and source compatibility.") from exc
