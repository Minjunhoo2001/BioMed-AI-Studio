from pathlib import Path
import hashlib,sys,sqlite3
from contextlib import closing
import pytest
from fastapi.testclient import TestClient
from make_demo_data import create_demo
from library_rc7 import browse
from release_api import create_app

@pytest.fixture
def db(tmp_path):return create_demo(tmp_path/'demo')

def test_browse(db):
    a=browse(db,size=2);b=browse(db,page=2,size=2)
    assert a['total']==b['total']==3 and len(a['items'])==2 and len(b['items'])==1
    assert set(x['pmid'] for x in a['items']).isdisjoint(x['pmid'] for x in b['items'])

def test_literal_filter(db):
    assert browse(db,'Oral MICROBIOME')['total']==1
    assert browse(db,"' OR 1=1 --")['total']==0
    assert browse(db,'%')['total']==0

def test_year(db):
    assert browse(db,year=2025)['total']==3 and browse(db,year=2024)['total']==0

def test_no_write(db):
    before=hashlib.sha256(db.read_bytes()).hexdigest();browse(db)
    assert hashlib.sha256(db.read_bytes()).hexdigest()==before

def test_api(db):
    with TestClient(create_app(db.parent)) as c:
        assert c.get('/api/v1/library/browse').json()['total']==3
        assert c.get('/api/v1/library/browse',params={'size':51}).status_code==422
        assert c.get('/api/v1/library/browse',params={'page':0}).status_code==422
        assert c.get('/api/v1/library/browse',params={'year':0}).status_code==422
        assert c.get('/openapi.json').json()['info']['version']=='1.0.0-rc8.2'
        assert c.get('/ready').json()['papers']==3

def test_client(db):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'frontend'))
    try:
        import httpx
        from client import StudioClient
        def mock(request):
            assert request.url.path=='/api/v1/library/browse'
            assert dict(request.url.params)=={'q':'oral','page':'1','size':'20','year':'2025'}
            return httpx.Response(200,json={'items':[],'total':0,'page':1,'size':20})
        assert StudioClient(httpx.MockTransport(mock)).browse('oral',2025,1,20)['total']==0
    finally:sys.path.pop(0)

def test_streamlit_pages(monkeypatch):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'frontend'))
    import client
    class Fake:
        def ready(self):return {'papers':3}
        def pubmed_status(self):return {'writable_copy':True}
        def browse(self,q='',year=None,page=1,size=20):return {'items':[{'pmid':'900000001','title':'Synthetic example','journal':'Teaching','year':2025,'abstract':'Demo','doi':None}],'total':1,'page':1,'size':20}
    monkeypatch.setattr(client,'StudioClient',Fake)
    monkeypatch.setenv('BIOMED_DEMO_MODE','1')
    at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'frontend/studio.py'),default_timeout=20).run()
    assert not at.exception and at.title[0].value=='科研工作台'
    for page in ['文献检索','PubMed 在线发现','个人文献库','科研问答','科研 Agent','科研数据提取','评估中心','系统状态']:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page
    from workspace_rc7 import extract_metrics
    assert extract_metrics({'benchmark':{'n_passed':10,'n_planned':10}})=={'Agent 工具任务':(10,10)}
    assert extract_metrics({'benchmark':{'n_passed':11,'n_planned':10}})=={}
