import hashlib, json, pytest
from fastapi.testclient import TestClient
from make_demo_data import create_demo
from release_api import create_app

class FakeRAG:
    model='fake-qwen'
    def generate(self,question,context,json_schema):
        return json.dumps({'answer_summary':'Synthetic example only','claims':[{'claim_id':'C1','text':'This is a synthetic teaching example.','citation_pmids':['900000001'],'evidence_quotes':[{'pmid':'900000001','quote':'This is a synthetic example of oral microbiome measurements'}]}],'conflicts':[],'limitations':[]})

class FakeAgent:
    model='fake-agent'
    def chat(self,messages,tools):
        if messages[-1]['role']=='tool': return {'role':'assistant','content':'Synthetic count: 3'}
        return {'role':'assistant','content':'','tool_calls':[{'function':{'name':'count_papers','arguments':{}}}]}

@pytest.fixture
def local(tmp_path):
    db=create_demo(tmp_path/'demo'); before=hashlib.sha256(db.read_bytes()).hexdigest()
    with TestClient(create_app(db.parent,provider=FakeRAG(),agent_provider=FakeAgent())) as c:
        yield c,db
    assert hashlib.sha256(db.read_bytes()).hexdigest()==before

def test_ready(local):
    c,_=local; assert c.get('/health').json()['status']=='ok'; assert c.get('/ready').json()['papers']==3

def test_routes(local):
    c,_=local; paths=c.get('/openapi.json').json()['paths']; assert {'/health','/ready','/api/v1/literature/search','/api/v1/retrieval/search','/api/v1/rag/answer','/api/v1/agent/run'}<=paths.keys()

def test_bm25(local):
    c,_=local; r=c.get('/api/v1/retrieval/search',params={'q':'oral microbiome','mode':'bm25','top_k':2}); assert r.status_code==200; b=r.json(); assert b['actual_mode']=='bm25'; assert b['items'][0]['pmid']=='900000001'

def test_invalid_retrieval(local):
    c,_=local; assert c.get('/api/v1/retrieval/search',params={'q':'oral','mode':'wrong'}).status_code==422

def test_rag(local):
    c,_=local; r=c.post('/api/v1/rag/answer',json={'question':'oral microbiome','mode':'bm25','top_k':2}); assert r.status_code==200; b=r.json(); assert b['citation_validation_status']=='verified_quote_presence'; assert b['claim_entailment_status']=='not_assessed'

def test_agent(local):
    c,_=local; r=c.post('/api/v1/agent/run',json={'question':'Count papers','backend':'direct','execution_mode':'llm'}); assert r.status_code==200; b=r.json(); assert b['status']=='completed'; assert b['trace'][0]['result']['paper_count']==3; assert b['answer_verification']=='not_assessed'

def test_missing_db(tmp_path):
    with pytest.raises(FileNotFoundError): create_app(tmp_path)
    assert not (tmp_path/'biomed.db').exists()

def test_demo_no_overwrite(tmp_path):
    db=create_demo(tmp_path); before=db.read_bytes()
    with pytest.raises(FileExistsError): create_demo(tmp_path)
    assert db.read_bytes()==before
