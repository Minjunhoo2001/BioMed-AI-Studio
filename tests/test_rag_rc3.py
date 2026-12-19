import json, pytest
from types import SimpleNamespace
from biomed_rag.quote_policy import verify_item, normalize_quote
from biomed_rag.service import RAGService
from biomed_rag.schemas import EvidenceQuote
from evaluation.biomed_eval06 import rag_checks
from evaluation.score_human_rc3 import score
from benchmark_rag_rc3 import replay
from fastapi.testclient import TestClient
from release_api import create_app
from make_demo_data import create_demo

ABSTRACT='The GeneX marker was increased. HR 1.25; no causal effect was established. Café samples.'
@pytest.mark.parametrize('quote,expected',[
 ('The GeneX marker was increased.',True),('The genex marker was increased.',False),
 ('The GeneX  marker\nwas increased.',True),('Cafe\u0301 samples.',True),
 ('HR 1.35; no causal effect',False),('            ',False),('HR 1.25',False),
 ('The GeneX marker was increased!',False),('The GeneX marker was decreased.',False)])
def test_policy(quote,expected):
    assert verify_item(['1'],[{'pmid':'1','quote':quote}],{'1':ABSTRACT})[1] is expected

@pytest.mark.parametrize('ids,quotes,conflict',[
 (['1','1'],[{'pmid':'1','quote':ABSTRACT}],False),(['1'],[{'pmid':'2','quote':ABSTRACT}],False),
 (['1','2'],[{'pmid':'1','quote':ABSTRACT}],False),(['1'],[{'pmid':'1','quote':ABSTRACT}],True),
 (['999'],[{'pmid':'999','quote':ABSTRACT}],False),(['x'],[{'pmid':'x','quote':ABSTRACT}],False)])
def test_bad_citations(ids,quotes,conflict):
    assert verify_item(ids,quotes,{'1':ABSTRACT,'2':ABSTRACT},require_two=conflict)[:2]==(False,False)

@pytest.mark.parametrize('quote,expected',[('The GeneX marker was increased.',True),('The genex marker was increased.',False),('HR 1.35; no causal effect',False)])
def test_cross_layer(quote,expected):
    q={'pmid':'1','quote':quote}
    ok,_=RAGService._validate_quotes(['1'],[EvidenceQuote(**q)],{'1':{'abstract_for_prompt':ABSTRACT}})
    b={'claims':[{'citation_pmids':['1'],'evidence_quotes':[q],'text':'Unverified claim'}],'conflicts':[],'retrieved_pmids':['1'],'evidence_sources':[{'pmid':'1'}],'abstained':False}
    assert ok is expected and bool(rag_checks(b,{'1':{'abstract':ABSTRACT}})['n_quote_valid']) is expected

def test_not_in_prompt_rejected():
    ok,_=RAGService._validate_quotes(['1'],[EvidenceQuote(pmid='1',quote='no causal effect was established')],{'1':{'abstract_for_prompt':'The GeneX marker was increased.'}})
    assert not ok

def test_valid_quote_does_not_prove_entailment():
    assert verify_item(['1'],[{'pmid':'1','quote':'no causal effect was established'}],{'1':ABSTRACT})[1]
    # Deliberately contradictory model claim requires human review, not a ground-truth semantic PASS.

def test_manual_missing(tmp_path):
    p=tmp_path/'x.csv';p.write_text('case,item_id,entailment,scientific_validity\nr1,c1,,\n',encoding='utf-8');r=score(p);assert r['entailment']['positive_rate_among_decided'] is None

def test_manual_scoring(tmp_path):
    p=tmp_path/'x.csv';p.write_text('case,item_id,entailment,scientific_validity\nr1,c1,supported,correct\nr1,c2,contradicted,incorrect\nr1,c3,unassessable,unassessable\nr1,c4,,\n',encoding='utf-8');r=score(p);assert r['entailment']['positive_rate_among_decided']==.5 and r['entailment']['coverage']==.75

def test_historical_replay(tmp_path):
    p=tmp_path/'old.json';p.write_text(json.dumps({'rag':{'r1':{'items':[{'item_id':'c1','quote_ok':False,'quotes':[{'pmid':'1','quote':'The genex marker was increased.'}]}]}}})); row=replay(p,{'1':{'abstract':ABSTRACT}})['items'][0]; assert row['case_only_difference'] and not row['new_policy_match']

class FakeRAG:
    model='synthetic'
    def generate(self,question,context,json_schema):
        return json.dumps({'answer_summary':'Do not show this summary','claims':[{'claim_id':'c1','text':'Synthetic claim 1','citation_pmids':['900000001'],'evidence_quotes':[{'pmid':'900000001','quote':'This is a synthetic example of oral microbiome measurements'}]},{'claim_id':'c2','text':'Rejected claim text','citation_pmids':['900000001'],'evidence_quotes':[{'pmid':'900000001','quote':'this is a synthetic example of oral microbiome measurements'}]}]})

def test_real_api_fake_provider(tmp_path):
    db=create_demo(tmp_path/'demo'); before=db.read_bytes()
    with TestClient(create_app(db.parent,provider=FakeRAG())) as c:
        r=c.post('/api/v1/rag/answer',json={'question':'oral microbiome','mode':'bm25','top_k':2}); assert r.status_code==200; b=r.json(); assert b['citation_validation_status']=='partial' and len(b['claims'])==1 and len(b['rejected_outputs'])==1 and b['claim_entailment_status']=='not_assessed'
        assert 'Rejected claim text' not in b['answer_summary'] and 'Do not show' not in b['answer_summary']
        assert c.post('/api/v1/rag/answer',json={'question':'a'*301}).status_code==422
    assert db.read_bytes()==before


def test_benchmark_summary_and_rejection_accounting(tmp_path,monkeypatch):
    import httpx, benchmark_rag_rc3 as bench
    db=create_demo(tmp_path/'demo'); out=tmp_path/'result'; out.mkdir()
    client=httpx.Client
    calls=[]
    def handler(req):
        if req.url.path=='/openapi.json': return httpx.Response(200,json={'info':{'version':'1.0.0-rc3'}})
        if req.url.path=='/ready': return httpx.Response(200,json={'papers':3})
        calls.append(json.loads(req.content)); body={'claims':[{'text':'Synthetic claim','citation_pmids':['900000001'],'evidence_quotes':[{'pmid':'900000001','quote':'This is a synthetic example of oral microbiome measurements'}]}],'conflicts':[],'retrieved_pmids':['900000001'],'evidence_sources':[{'pmid':'900000001'}],'abstained':False,'citation_validation_status':'partial','actual_mode':'hybrid','rejected_outputs':[{'item_type':'claim','item_id':'x','reason':'bad quote'}]}
        return httpx.Response(200,json=body)
    monkeypatch.setattr(bench.httpx,'Client',lambda **kw:client(transport=httpx.MockTransport(handler),**kw))
    r=bench.run('http://127.0.0.1:9999',db,out,tmp_path/'missing.json')
    assert len(calls)==3 and r['n_verified_items']==3 and r['n_rejected_items']==3 and r['returned_fraction_of_generated_items']==.5
    assert r['returned_quote_item_rate']==1 and r['n_nonempty_verified_cases']==3
    assert score(out/'rc3_human_review.csv')['entailment']['positive_rate_among_decided'] is None
