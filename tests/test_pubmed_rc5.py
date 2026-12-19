import json,sqlite3
from pathlib import Path
import httpx,pytest
from fastapi.testclient import TestClient
from make_demo_data import create_demo
from release_api import create_app
from pubmed_live import PubMedClient,PubMedError,parse_articles,snapshot,writable,import_records,SearchInput,existing_ids

XML=b'''<?xml version="1.0"?><PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>12345678</PMID><Article><ArticleTitle>Unique zebrafish microbiome discovery</ArticleTitle><Abstract><AbstractText Label="RESULTS">Unique <i>zebrafish</i> observation.</AbstractText></Abstract><Journal><JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue><Title>Test journal</Title></Journal><PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList></Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1234/example</ArticleId></ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>'''
PID='12345678'

def mock_client(calls=None):
    def handler(req):
        if calls is not None:calls.append(req)
        assert req.url.host=='eutils.ncbi.nlm.nih.gov'
        if 'esearch' in req.url.path:return httpx.Response(200,json={'esearchresult':{'count':'10','idlist':[PID],'querytranslation':'zebrafish'}})
        return httpx.Response(200,content=XML)
    return PubMedClient(httpx.MockTransport(handler),interval=0)

@pytest.fixture
def copies(tmp_path):
    orig=create_demo(tmp_path/'original');db=snapshot(orig,tmp_path/'working'/'biomed.db');return orig,db

def test_xml_fields():
    r=parse_articles(XML)[PID];assert r['abstract']=='RESULTS: Unique zebrafish observation.' and r['year']==2025 and r['doi']=='10.1234/example' and r['importable']

def test_xml_no_abstract():
    r=parse_articles(XML.replace(b'<Abstract>',b'<Other>').replace(b'</Abstract>',b'</Other>'))[PID];assert not r['has_abstract'] and r['abstract']==''

def test_xml_retraction():
    assert not parse_articles(XML.replace(b'Journal Article',b'Retracted Publication'))[PID]['importable']

def test_bad_xml():
    with pytest.raises(PubMedError):parse_articles(b'<ERROR>oops</ERROR>')

def test_xml_entity_rejected():
    with pytest.raises(PubMedError):parse_articles(b'<!DOCTYPE root [<!ENTITY a "abc">]><root/>')

def test_search_contract():
    calls=[];r=mock_client(calls).search(SearchInput(query='zebrafish',years=5,limit=20));assert r['count']==10 and r['items'][0]['pmid']==PID and len(calls)==2
    assert calls[0].url.params['retmax']=='20' and calls[0].url.params['datetype']=='pdat' and calls[1].url.params['id']==PID

def test_snapshot(copies):
    orig,db=copies;assert not writable(orig) and writable(db) and existing_ids(db,['900000001'])=={'900000001'}

def test_dedup_no_original_write(copies):
    orig,db=copies;before=orig.read_bytes();records=parse_articles(XML)
    r=import_records(db,[PID],records);assert r['before']==3 and r['after']==4 and r['inserted']==[PID]
    r=import_records(db,[PID],records);assert r['duplicates']==[PID] and r['after']==4 and orig.read_bytes()==before

def test_missing_atomic(copies):
    _,db=copies
    with pytest.raises(PubMedError):import_records(db,[PID,'87654321'],parse_articles(XML))
    assert not existing_ids(db,[PID])

def test_invalid_second_rolls_back(copies):
    _,db=copies;records=parse_articles(XML);records['87654321']={**records[PID],'pmid':'87654321','title':''}
    with pytest.raises(PubMedError):import_records(db,[PID,'87654321'],records)
    assert not existing_ids(db,[PID])

def test_retracted_not_imported(copies):
    _,db=copies;r=import_records(db,[PID],parse_articles(XML.replace(b'Journal Article',b'Retracted Publication')));assert r['blocked']==[PID] and r['after']==3

def test_readonly_rejected(copies):
    orig,_=copies
    with pytest.raises(PermissionError):import_records(orig,[PID],parse_articles(XML))

def test_api_refresh(copies):
    orig,db=copies;before=orig.read_bytes();app=create_app(db.parent,pubmed_client=mock_client())
    with TestClient(app) as c:
        assert c.get('/api/v1/pubmed/status').json()['writable_copy']
        c.get('/api/v1/retrieval/search',params={'q':'oral microbiome','mode':'bm25'})
        r=c.post('/api/v1/pubmed/search',json={'query':'zebrafish'});assert r.status_code==200 and not r.json()['items'][0]['in_library']
        r=c.post('/api/v1/pubmed/import',json={'pmids':[PID]});assert r.status_code==200 and r.json()['after']==4
        assert app.state.retrieval.df is None
        r=c.get('/api/v1/retrieval/search',params={'q':'Unique zebrafish microbiome discovery','mode':'bm25'});assert r.status_code==200 and PID in [x['pmid'] for x in r.json()['items']]
        assert c.get('/ready').json()['papers']==4
        r=c.post('/api/v1/pubmed/search',json={'query':'zebrafish'});assert r.json()['items'][0]['in_library']
        assert c.post('/api/v1/pubmed/import',json={'pmids':[PID]}).json()['duplicates']==[PID]
        assert orig.read_bytes()==before

def test_api_validation(copies):
    orig,db=copies
    with TestClient(create_app(db.parent,pubmed_client=mock_client())) as c:
        assert c.post('/api/v1/pubmed/import',json={'pmids':['a']}).status_code==422
        assert c.post('/api/v1/pubmed/search',json={'query':'  '}).status_code==422
        assert c.post('/api/v1/pubmed/search',json={'query':'zebrafish','limit':501}).status_code==422
    with TestClient(create_app(orig.parent,pubmed_client=mock_client())) as c:
        assert c.post('/api/v1/pubmed/import',json={'pmids':[PID]}).status_code==403

def test_upstream_error(copies):
    _,db=copies;client=PubMedClient(httpx.MockTransport(lambda req:httpx.Response(400)),interval=0)
    with TestClient(create_app(db.parent,pubmed_client=client)) as c:
        assert c.post('/api/v1/pubmed/search',json={'query':'zebrafish'}).status_code==502
        assert c.post('/api/v1/pubmed/import',json={'pmids':[PID]}).status_code==502
        assert c.get('/ready').json()['papers']==3
