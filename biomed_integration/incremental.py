"""RC6 local incremental vector cache. One backend process per library."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
import numpy as np
import pandas as pd

FORMAT='rc6_float32_e5_passage_v1'

def sha(data): return hashlib.sha256(data).hexdigest()
def canonical(x): return json.dumps(x,ensure_ascii=False,separators=(',',':')).encode('utf-8')
def fingerprint_model(path):
    # Hash actual local snapshot contents, including config/tokenizer and weights.
    path=Path(path).resolve()
    files=[]
    for f in sorted(path.rglob('*')):
        if f.is_file():
            h=hashlib.sha256()
            with f.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
            files.append((f.relative_to(path).as_posix(),h.hexdigest()))
    if not files:raise ValueError('Empty local model snapshot')
    versions={}
    for name in ('sentence-transformers','transformers','torch','tokenizers','numpy'):
        try:versions[name]=version(name)
        except PackageNotFoundError:versions[name]='missing'
    return sha(canonical([FORMAT,files,versions]))

def resolve_encoder():
    from .retrieval import MODEL,local_model
    from sentence_transformers import SentenceTransformer
    path=local_model(MODEL)
    identity=fingerprint_model(path)
    encoder=SentenceTransformer(path,device='cpu',local_files_only=True)
    return encoder,identity

def valid_vectors(v,n,dim):
    return v.dtype==np.float32 and v.shape==(n,dim) and np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=1),1,atol=.02,rtol=0)

def checksum(ids,hashes,v,identity):
    h=hashlib.sha256(canonical([FORMAT,identity,ids,hashes,list(v.shape)]));h.update(v.tobytes(order='C'));return h.hexdigest()

def read_cache(path,identity,dim):
    if not path.exists():return {},'missing'
    try:
        with np.load(path,allow_pickle=False) as x:
            if str(x['format'].item())!=FORMAT or str(x['identity'].item())!=identity:return {},'model_or_format_changed'
            ids=x['pmids']; hashes=x['document_hashes']; v=x['embeddings']
            if ids.ndim!=1 or hashes.ndim!=1 or ids.dtype.kind!='U' or hashes.dtype.kind!='U':raise ValueError('Invalid metadata')
            ids=ids.tolist();hashes=hashes.tolist()
            if len(ids)!=len(set(ids)) or len(hashes)!=len(ids) or not all(len(h)==64 and all(c in '0123456789abcdef' for c in h) for h in hashes):raise ValueError('Invalid keys')
            if not valid_vectors(v,len(ids),dim):raise ValueError('Invalid embeddings')
            if checksum(ids,hashes,v,identity)!=str(x['checksum'].item()):raise ValueError('Checksum mismatch')
            return {p:(h,row) for p,h,row in zip(ids,hashes,v)},'valid'
    except Exception:
        # Local cache is replaceable; a bad cache must never supply vectors.
        return {},'corrupt'

def write_cache(path,identity,ids,hashes,v,dim):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as f:tmp=Path(f.name)
    try:
        np.savez_compressed(tmp,format=np.array(FORMAT),identity=np.array(identity),pmids=np.array(ids,dtype=str),document_hashes=np.array(hashes,dtype=str),embeddings=v,checksum=np.array(checksum(ids,hashes,v,identity)))
        check,reason=read_cache(tmp,identity,dim)
        if reason!='valid' or list(check)!=ids:raise ValueError('Written index failed validation')
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

class IncrementalDense:
    def __init__(self,encoder,ids,v,stats):
        self.model=encoder;self.pmids=np.asarray(ids,dtype=str);self.embeddings=v;self.stats=stats
    def search(self,query,top_k=10):
        if not query.strip() or top_k<1:raise ValueError('Invalid query')
        q=np.asarray(self.model.encode(['query: '+query.strip()],normalize_embeddings=True,convert_to_numpy=True),dtype=np.float32)
        if not valid_vectors(q,1,self.embeddings.shape[1]):raise ValueError('Invalid query vector')
        scores=self.embeddings@q[0]; ix=np.argsort(-scores,kind='stable')[:top_k]
        return pd.DataFrame({'rank':np.arange(1,len(ix)+1),'pmid':self.pmids[ix],'similarity':scores[ix]})

def build_dense(df,workspace):
    from .retrieval import corpus_documents
    encoder,identity=resolve_encoder();dim=int(encoder.get_sentence_embedding_dimension())
    ids=df['pmid'].astype(str).tolist();docs=corpus_documents(df);hashes=[sha(x.encode('utf-8')) for x in docs]
    if not ids or len(ids)!=len(set(ids)) or dim<1:raise ValueError('Invalid corpus/model')
    target=Path(workspace)/'retrieval_cache'/'incremental_index_rc6.npz'
    old,reason=read_cache(target,identity,dim)
    missing=[i for i,(p,h) in enumerate(zip(ids,hashes)) if p not in old or old[p][0]!=h]
    v=np.empty((len(ids),dim),dtype=np.float32)
    for i,(p,h) in enumerate(zip(ids,hashes)):
        if p in old and old[p][0]==h:v[i]=old[p][1]
    if missing:
        # Batch explicitly to bound temporary encoder output; fail without replacing prior cache.
        for start in range(0,len(missing),64):
            indexes=missing[start:start+64]
            block=np.asarray(encoder.encode([docs[i] for i in indexes],batch_size=8,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False),dtype=np.float32)
            if not valid_vectors(block,len(indexes),dim):raise ValueError('Invalid document vectors')
            v[indexes]=block
    if not valid_vectors(v,len(ids),dim):raise ValueError('Invalid merged embeddings')
    removed=len(old.keys()-set(ids));updated=sum(ids[i] in old for i in missing)
    if reason!='valid' or missing or list(old)!=ids:write_cache(target,identity,ids,hashes,v,dim)
    status='incremental_updated' if reason=='valid' and (missing or removed) else ('workspace_reused' if reason=='valid' else 'rebuilt_in_workspace')
    stats={'status':status,'cache_reason':reason,'total_vectors':len(ids),'encoded_vectors':len(missing),'reused_vectors':len(ids)-len(missing),'added_vectors':len(missing)-updated if reason=='valid' else None,'updated_vectors':updated if reason=='valid' else None,'removed_vectors':removed if reason=='valid' else None,'model_fingerprint':identity,'format':FORMAT}
    return IncrementalDense(encoder,ids,v,stats),status
