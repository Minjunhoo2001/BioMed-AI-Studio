import json
import httpx
import pytest
from agent_provider_rc2 import DiagnosticAgent, AgentResponseError
from biomed_agent04.core import AgentService, AgentRequest, ToolRegistry

def response(reason="stop",content="ok",calls=None):
    return {"done_reason":reason,"eval_count":9,"message":{"role":"assistant","content":content,"tool_calls":calls or []}}

def make(variant, responses):
    sent=[]; it=iter(responses)
    def handler(request):
        sent.append(json.loads(request.content))
        x=next(it)
        if isinstance(x,int): return httpx.Response(x,json={"error":"private"})
        return httpx.Response(200,json=x)
    return DiagnosticAgent(variant,httpx.MockTransport(handler)),sent

def test_baseline_truncation():
    p,s=make("baseline",[response("length")]);
    with pytest.raises(AgentResponseError): p.chat([{"role":"user","content":"q"}],[])
    assert p.events[0]["done_reason"]=="length" and len(s)==1 and s[0]["options"]["num_predict"]==768

def test_candidate_retry_no_tools_executed_in_provider():
    p,s=make("candidate",[response("length"),response()]); assert p.chat([{"role":"user","content":"q"}],[])["content"]=="ok"
    assert [x["options"]["num_predict"] for x in s]==[2048,4096] and s[0]["messages"]==s[1]["messages"]
    assert [x["status"] for x in p.events]==["truncated","ok"]

def test_candidate_retry_exhausted():
    p,s=make("candidate",[response("length"),response("length")]);
    with pytest.raises(AgentResponseError): p.chat([{"role":"user","content":"q"}],[])
    assert len(s)==2

def test_http_error_no_retry_no_body_leak():
    p,s=make("candidate",[503]);
    with pytest.raises(httpx.HTTPStatusError): p.chat([{"role":"user","content":"q"}],[])
    assert p.events[0]["http_status"]==503 and len(s)==1 and "private" not in str(p.events)

def test_candidate_empty_rejected():
    p,_=make("candidate",[response(content=" ")]);
    with pytest.raises(AgentResponseError): p.chat([{"role":"user","content":"q"}],[])

def test_candidate_missing_role_normalized():
    p,_=make("candidate",[{"message":{"content":"ok"}}]); assert p.chat([{"role":"user","content":"q"}],[])["role"]=="assistant"

def test_retry_never_reexecutes_tool():
    calls=[{"function":{"name":"count_papers","arguments":{}}}]
    p,s=make("candidate",[response("length",calls=calls),response(content="",calls=calls),response(content="There are 2 papers.")]);
    class Legacy:
        n=0
        def execute(self,name,args): self.n+=1; return {"paper_count":2}
    legacy=Legacy(); body=AgentService(ToolRegistry(None,None,legacy),p).run(AgentRequest(question="Count papers"))
    assert legacy.n==1 and body["status"]=="completed" and len(body["trace"])==1
    assert s[-1]["messages"][-1]["role"]=="tool"

def test_diagnostic_no_user_text():
    p,_=make("candidate",[response(content="private response")]); p.chat([{"role":"user","content":"private question"}],[])
    assert "private" not in str(p.events)


from fastapi.testclient import TestClient
from release_api import create_app
from make_demo_data import create_demo

def test_default_release_provider_and_request_isolation(tmp_path,monkeypatch):
    made=[]
    calls=[{"function":{"name":"count_papers","arguments":{}}}]
    def factory(variant):
        p,s=make(variant,[response("length",calls=calls),response(content="",calls=calls),response(content="3 papers")]); made.append((p,s)); return p
    monkeypatch.setattr('release_api.DiagnosticAgent',factory)
    db=create_demo(tmp_path/'demo')
    with TestClient(create_app(db.parent)) as c:
        assert c.get('/openapi.json').json()['info']['version']=='1.0.0-rc8.2'
        for _ in range(2):
            r=c.post('/api/v1/agent/run',json={'question':'Count papers','backend':'direct','execution_mode':'llm'})
            assert r.status_code==200
            b=r.json(); assert b['status']=='completed' and b['trace'][0]['result']['paper_count']==3
            assert len(b['trace'])==1 and len(b['model_events'])==3 and b['model_events'][0]['turn']==1
    assert len(made)==2 and made[0][0] is not made[1][0]
    assert [x['options']['num_predict'] for x in made[0][1]]==[2048,4096,2048]

def test_release_503_diagnostics(tmp_path,monkeypatch):
    def factory(variant): return make(variant,[503])[0]
    monkeypatch.setattr('release_api.DiagnosticAgent',factory)
    db=create_demo(tmp_path/'demo')
    with TestClient(create_app(db.parent)) as c:
        r=c.post('/api/v1/agent/run',json={'question':'Count papers','execution_mode':'llm'})
        assert r.status_code==503 and r.json()['detail']['model_events'][0]['http_status']==503
        assert 'private' not in r.text
