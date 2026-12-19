import json,httpx,pytest
from agent_hardening import plan,run_workflow,clean_draft
from biomed_agent04.core import AgentRequest
from extraction_provider_hardened import HardenedProvider
from hybrid_rc81 import parse_numeric
from final_benchmark import ratio_screen

@pytest.mark.parametrize('q',[ 'How many papers are in the local literature database? Use the count tool.','请统计本地文献数据库中的全部文献数量。','请使用计数工具查询本地文献总数。','Count papers'])
def test_count(q):assert plan(q)==[('count_papers',{})]
@pytest.mark.parametrize('q',['Count papers about diabetes','Search oral microbiome, then summarize papers','How many papers are in the local literature database? Also summarize them.','Search local literature for cancer. Return search results only, top 99.'])
def test_open(q):assert plan(q) is None
@pytest.mark.parametrize('backend',['direct','mcp'])
def test_chain(backend):
    class Reg:
        def execute(self,name,args,b):
            assert b==backend
            if name=='search_literature':return {'actual_mode':'hybrid','items':[{'pmid':'12345','title':'Example'}]},'retrieval_service'
            assert args=={'pmid':'12345'};return {'pmid':'12345','title':'Example','found':True},'mcp' if b=='mcp' else 'legacy_direct'
    q='Search lung cancer, then retrieve details of the first returned PMID.';r=run_workflow(AgentRequest(question=q,backend=backend),Reg(),plan(q));assert r['status']=='completed' and r['trace'][1]['arguments']=={'pmid':'12345'} and r['model_events']==[]
def test_no_backend_fallback():
    class Reg:
        def execute(self,*a):return {'paper_count':3},'legacy_direct'
    r=run_workflow(AgentRequest(question='Count papers',backend='mcp'),Reg(),plan('Count papers'));assert r['status']=='no_successful_tool'
def test_empty_search_no_detail():
    class Reg:
        def execute(self,*a):return {'actual_mode':'hybrid','items':[]},'retrieval_service'
    q='Search lung cancer, then retrieve details of the first returned PMID.';r=run_workflow(AgentRequest(question=q),Reg(),plan(q));assert len(r['trace'])==1 and r['status']!='completed'
def test_clean():assert clean_draft('analysis'*1000+'</think>\n318 papers')=='318 papers' and clean_draft('Okay, let me process this.')=='' and clean_draft('x'*4001)==''
def test_extended_numeric():
    s='The pooled odds ratio for remaining free of infection of 4.64 (95% confidence interval 2.06 to 10.45).';r=parse_numeric(s)[1];assert len(r)==1 and (r[0]['estimate'],r[0]['ci_lower'],r[0]['ci_upper'])==('4.64','2.06','10.45')
@pytest.mark.parametrize('s',['odds ratio for cancer of 4.64.','odds ratio for cancer and risk ratio of 2.0 (95% CI 1.1–3.0).','odds ratio for cancer of 2.0 (90% CI 1.1–3.0).'])
def test_extended_guard(s):assert all(not r['numeric_quote'].startswith('odds ratio for') for r in parse_numeric(s)[1])
@pytest.mark.parametrize('s,expected',[('A or B; clinical implications (CI).',False),('OR = 2.0 (95% CI 1–3).',True),('adjusted odds ratios and confidence intervals',True),('OR 2.0, citation',False),('aHR 2.0, 95% CI 1–3',True)])
def test_screen(s,expected):assert ratio_screen(s)==expected

def test_retry():
    rows=[{'done_reason':'stop','message':{'content':'private invalid'}},{'done_reason':'stop','message':{'content':'{"facts":[],"effects":[]}'}}]
    def post(*a,**kw):return httpx.Response(200,json=rows.pop(0),request=httpx.Request('POST','http://localhost'))
    p=HardenedProvider(post);assert not p.generate('private input').facts and [e['status'] for e in p.events]==['invalid_output','ok'] and 'private' not in str(p.events)
def test_bounded_truncation():
    def post(*a,**kw):return httpx.Response(200,json={'done_reason':'length'},request=httpx.Request('POST','http://localhost'))
    p=HardenedProvider(post)
    with pytest.raises(ValueError):p.generate('source')
    assert len(p.events)==2 and all(e['error_type']=='truncated' for e in p.events)
def test_api_real_workflow(tmp_path):
    from release_api import create_app
    from make_demo_data import create_demo
    from fastapi.testclient import TestClient
    class Never:
        def chat(self,*a):raise AssertionError('LLM not allowed')
    db=create_demo(tmp_path);r=TestClient(create_app(db.parent,agent_provider=Never())).post('/api/v1/agent/run',json={'question':'Count papers'}).json();assert r['execution_path']=='deterministic_workflow' and r['trace'][0]['result']['paper_count']==3
