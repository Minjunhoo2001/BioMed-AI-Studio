import json, sys, time
from pathlib import Path
from fastapi.testclient import TestClient
from release_api import create_app
start=time.perf_counter()
with TestClient(create_app(Path(sys.argv[1]))) as c:
    ready=c.get('/ready'); ready.raise_for_status()
    routes=c.get('/openapi.json').json()['paths']
    r=c.get('/api/v1/retrieval/search',params={'q':'oral microbiome','mode':'bm25','top_k':5,'rewrite':'false'}); r.raise_for_status(); b=r.json()
    assert b['actual_mode']=='bm25' and b['returned']>0
    assert all(k in routes for k in ['/api/v1/rag/answer','/api/v1/agent/run'])
    print(json.dumps({'status':'passed','papers':ready.json()['papers'],'returned':b['returned'],'actual_mode':b['actual_mode'],'seconds':round(time.perf_counter()-start,3)}))
