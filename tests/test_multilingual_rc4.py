import json,sys,types
import pandas as pd
import pytest,httpx
from make_demo_data import create_demo
from biomed_integration.multilingual import LocalQueryRewriter,has_han,validate_english
from biomed_integration.retrieval import RetrievalService
from benchmark_multilingual_rc4 import check
class FakeDense:
    def __init__(self,df):self.pmids=df.pmid.tolist();self.queries=[]
    def search(self,q,top_k):
        self.queries.append(q);return pd.DataFrame({'pmid':self.pmids,'similarity':[.8,.6,.3]})
class FakeReranker:
    def __init__(self):self.queries=[]
    def rerank(self,q,candidates,top_k):
        self.queries.append(q);return candidates.head(top_k).assign(reranker_score=.9)
class Rewrite:
    def __init__(self,value='oral microbiome colorectal cancer'):self.value=value;self.calls=[]
    def rewrite(self,q):self.calls.append(q);return self.value
@pytest.fixture
def engines(tmp_path,monkeypatch):
    # Existing reranker module imports CrossEncoder at import time; use test double only if dependency missing.
    try:import sentence_transformers
    except ImportError:monkeypatch.setitem(sys.modules,'sentence_transformers',types.SimpleNamespace(CrossEncoder=object))
    db=create_demo(tmp_path/'demo');rw=Rewrite();rr=FakeReranker();service=RetrievalService(db,tmp_path/'missing',tmp_path/'cache',dense_factory=FakeDense,reranker_factory=lambda:rr,rewriter_factory=lambda:rw)
    return service,rw,rr,db
@pytest.mark.parametrize('mode',['bm25','hybrid','rerank'])
def test_auto_translation(engines,mode):
    s,rw,rr,db=engines;before=db.read_bytes();q='口腔微生物与结直肠癌';b=s.search(q,mode,2,False)
    assert b['query']==q and b['actual_mode']==b['requested_mode']==mode and b['effective_sparse_query']==rw.value and b['returned']==2
    assert rw.calls==[q] and db.read_bytes()==before
    if mode!='bm25':assert s.dense.queries==[q]
    if mode=='rerank':assert rr.queries==[rw.value]
def test_dense_no_rewrite(engines):
    s,rw,_,_=engines;b=s.search('口腔 microbiome','dense',2,True);assert not rw.calls and b['effective_sparse_query'] is None and b['actual_mode']=='dense'
def test_english_no_rewrite(engines):
    s,rw,_,_=engines;b=s.search('oral microbiome','bm25',2,False);assert not rw.calls and b['effective_sparse_query']=='oral microbiome'
@pytest.mark.parametrize('mode',['bm25','hybrid','rerank'])
def test_failed_translation_fallback(engines,mode):
    s,rw,rr,_=engines;rw.value='还是中文';b=s.search('口腔微生物',mode,2,False);assert b['actual_mode']=='dense' and b['requested_mode']==mode and b['effective_sparse_query'] is None and not rr.queries and b['warnings']
@pytest.mark.parametrize('q',['中文',' ', '12345','abc\ndef','x'*301])
def test_invalid_translation(q):
    with pytest.raises(ValueError):validate_english(q)
def test_local_translation_retry_and_cache():
    payloads=[]
    def handler(req):
        assert req.url.host=='127.0.0.1';payloads.append(json.loads(req.content));return httpx.Response(200,json={'done_reason':'length' if len(payloads)==1 else 'stop','message':{'content':'{"search_query":"oral microbiome"}'}})
    rw=LocalQueryRewriter(httpx.MockTransport(handler));assert rw.rewrite('口腔微生物')==rw.rewrite('口腔微生物')=='oral microbiome';assert [x['options']['num_predict'] for x in payloads]==[768,2048]
def test_han_mixed():assert has_han('CRC 口腔') and not has_han('Fusobacterium nucleatum')
def test_fallback_not_pass(engines):
    s,rw,_,_=engines;rw.value='中文';b=s.search('口腔微生物','rerank',2,False);assert not check(b,'口腔微生物','rerank',{p:{} for p in s.metadata},2)['contract_pass']
def test_rag_provider_language(monkeypatch):
    from biomed_rag.provider import OllamaProvider
    def post(url,**kw):
        p=kw['json'];assert 'never translate it' in p['messages'][0]['content'] and 'language of the question' in p['messages'][0]['content'];return httpx.Response(200,request=httpx.Request('POST',url),json={'message':{'content':'{}'}})
    monkeypatch.setattr('biomed_rag.provider.httpx.post',post);assert OllamaProvider().generate('中文问题','synthetic',{})=='{}'
