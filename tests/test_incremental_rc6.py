import hashlib, numpy as np, pandas as pd, pytest, sqlite3
from contextlib import closing
from fastapi.testclient import TestClient
from biomed_integration import incremental as inc
from biomed_integration.retrieval import RetrievalService,load_corpus
from make_demo_data import create_demo
from release_api import create_app
from pubmed_live import snapshot
from test_pubmed_rc5 import mock_client,PID

class Encoder:
    def __init__(self):self.docs=[];self.fail=False
    def get_sentence_embedding_dimension(self):return 8
    def encode(self,docs,**kw):
        if self.fail:raise RuntimeError('simulated encoder failure')
        self.docs.extend(x for x in docs if x.startswith('passage: '))
        v=np.asarray([list(hashlib.sha256(x.encode()).digest()[:8]) for x in docs],dtype=np.float32)
        return v/np.linalg.norm(v,axis=1,keepdims=True)
@pytest.fixture
def engine(monkeypatch):
    enc=Encoder(); ident=['test-model-v1'];monkeypatch.setattr(inc,'resolve_encoder',lambda:(enc,ident[0]));return enc,ident
@pytest.fixture
def corpus(tmp_path):return load_corpus(create_demo(tmp_path/'demo'))
def changed(df):
    row=df.iloc[0].copy();row['pmid']=PID;row['title']='Unique zebrafish microbiome discovery';return pd.concat([df,pd.DataFrame([row])],ignore_index=True).sort_values('pmid').reset_index(drop=True)
def build(df,tmp):return inc.build_dense(df,tmp)[0]
def test_initial_then_reuse(engine,corpus,tmp_path):
    a=build(corpus,tmp_path);b=build(corpus,tmp_path);assert a.stats['encoded_vectors']==3 and b.stats['encoded_vectors']==0 and b.stats['reused_vectors']==3;np.testing.assert_array_equal(a.embeddings,b.embeddings)
def test_add_only(engine,corpus,tmp_path):
    a=build(corpus,tmp_path);b=build(changed(corpus),tmp_path);assert b.stats['encoded_vectors']==1 and b.stats['reused_vectors']==3 and b.stats['added_vectors']==1
    for p in a.pmids:np.testing.assert_array_equal(a.embeddings[list(a.pmids).index(p)],b.embeddings[list(b.pmids).index(p)])
def test_update_only(engine,corpus,tmp_path):
    build(corpus,tmp_path);corpus.loc[0,'abstract']+=' revised';b=build(corpus,tmp_path);assert b.stats['updated_vectors']==1 and b.stats['encoded_vectors']==1

def test_delete_only(engine,corpus,tmp_path):
    build(corpus,tmp_path);b=build(corpus.iloc[1:],tmp_path);assert b.stats['removed_vectors']==1 and b.stats['encoded_vectors']==0 and len(b.pmids)==2

def test_reorder(engine,corpus,tmp_path):
    a=build(corpus,tmp_path);b=build(corpus.iloc[::-1],tmp_path);assert b.stats['encoded_vectors']==0;np.testing.assert_array_equal(a.embeddings[::-1],b.embeddings)
def test_metadata_only(engine,corpus,tmp_path):
    build(corpus,tmp_path);corpus.loc[0,'journal']='other';assert build(corpus,tmp_path).stats['encoded_vectors']==0

def test_model_change(engine,corpus,tmp_path):
    build(corpus,tmp_path);engine[1][0]='test-model-v2';b=build(corpus,tmp_path);assert b.stats['encoded_vectors']==3 and b.stats['cache_reason']=='model_or_format_changed'
def test_corrupt_cache(engine,corpus,tmp_path):
    build(corpus,tmp_path);(tmp_path/'retrieval_cache/incremental_index_rc6.npz').write_bytes(b'broken');b=build(corpus,tmp_path);assert b.stats['encoded_vectors']==3 and b.stats['cache_reason']=='corrupt'
def test_tampered_vector_checksum(engine,corpus,tmp_path):
    build(corpus,tmp_path);p=tmp_path/'retrieval_cache/incremental_index_rc6.npz'
    with np.load(p,allow_pickle=False) as x:d={k:x[k] for k in x.files}
    d['embeddings'][0]=d['embeddings'][1];np.savez_compressed(p,**d);assert build(corpus,tmp_path).stats['cache_reason']=='corrupt'
def test_failed_encoding_preserves_cache(engine,corpus,tmp_path):
    build(corpus,tmp_path);p=tmp_path/'retrieval_cache/incremental_index_rc6.npz';before=p.read_bytes();engine[0].fail=True
    with pytest.raises(RuntimeError):build(changed(corpus),tmp_path)
    assert p.read_bytes()==before

def test_fresh_equivalence(engine,corpus,tmp_path):
    build(corpus,tmp_path/'incremental');new=changed(corpus);a=build(new,tmp_path/'incremental');b=build(new,tmp_path/'fresh');np.testing.assert_allclose(a.embeddings,b.embeddings);pd.testing.assert_frame_equal(a.search('oral microbiome',4),b.search('oral microbiome',4))
def test_fingerprint_content(tmp_path):
    p=tmp_path/'model';p.mkdir();(p/'config.json').write_text('aaa');a=inc.fingerprint_model(p);(p/'config.json').write_text('bbb');assert inc.fingerprint_model(p)!=a

def test_import_integration(engine,tmp_path,monkeypatch):
    import release_api
    monkeypatch.setattr(release_api,'ROOT',tmp_path/'runtime')
    original=create_demo(tmp_path/'original');before=original.read_bytes();db=snapshot(original,tmp_path/'working'/'biomed.db')
    with TestClient(create_app(db.parent,pubmed_client=mock_client())) as c:
        q={'q':'oral microbiome','mode':'dense','top_k':50};a=c.get('/api/v1/retrieval/search',params=q);assert a.status_code==200 and a.json()['index_stats']['encoded_vectors']==3
        r=c.post('/api/v1/pubmed/import',json={'pmids':[PID]});assert r.status_code==200 and r.json()['index_status']=='lazy_incremental_update'
        b=c.get('/api/v1/retrieval/search',params=q);assert b.status_code==200 and PID in [x['pmid'] for x in b.json()['items']];assert b.json()['index_stats']['encoded_vectors']==1 and b.json()['index_stats']['reused_vectors']==3
    assert original.read_bytes()==before

def test_duplicate_reuse(engine,tmp_path,monkeypatch):
    import release_api
    monkeypatch.setattr(release_api,'ROOT',tmp_path/'runtime');db=snapshot(create_demo(tmp_path/'orig'),tmp_path/'work'/'biomed.db');app=create_app(db.parent,pubmed_client=mock_client())
    with TestClient(app) as c:
        c.post('/api/v1/pubmed/import',json={'pmids':[PID]});c.get('/api/v1/retrieval/search',params={'q':'oral microbiome','mode':'dense'});old=app.state.retrieval.dense
        r=c.post('/api/v1/pubmed/import',json={'pmids':[PID]});assert r.json()['index_status']=='unchanged' and app.state.retrieval.dense is old

def test_invalid_vectors(engine,corpus,tmp_path,monkeypatch):
    monkeypatch.setattr(engine[0],'encode',lambda *a,**kw:np.zeros((len(a[0]),8),dtype=np.float32))
    with pytest.raises(ValueError):build(corpus,tmp_path)
    assert not (tmp_path/'retrieval_cache/incremental_index_rc6.npz').exists()
