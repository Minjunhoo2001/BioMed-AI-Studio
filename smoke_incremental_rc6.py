import json, sys, tempfile, time, hashlib, sqlite3
from pathlib import Path
from contextlib import closing
from fastapi.testclient import TestClient
import release_api
from pubmed_live import snapshot,read_only
from biomed_integration.retrieval import load_corpus

def main(source,working,live):
    def count(p):
        with closing(read_only(p)) as c:return c.execute('SELECT COUNT(*) FROM papers').fetchone()[0]
    before=hashlib.sha256(source.read_bytes()).hexdigest();n=count(source)
    result={'rc5_rows':n,'rc6_rows':count(working),'live_dense':{'status':'skipped'},'bm25':{}}
    with TestClient(release_api.create_app(working.parent)) as c:
        r=c.get('/api/v1/retrieval/search',params={'q':'oral microbiome','mode':'bm25','top_k':5});result['bm25']={'http_status':r.status_code,'returned':len(r.json().get('items',[])),'actual_mode':r.json().get('actual_mode')}
    if live:
        try:
            with tempfile.TemporaryDirectory(prefix='rc6_smoke_') as d:
                root=Path(d);db=snapshot(working,root/'data'/'biomed.db');release_api.ROOT=root
                existing=set(load_corpus(db).pmid);n_index=len(existing);pid=next(str(i) for i in range(999999999900,999999999999) if str(i) not in existing)
                title='Synthetic RC6 zebrafish index verification '+pid
                class TestClientPubMed:
                    def fetch(self,ids):return {pid:{'pmid':pid,'title':title,'abstract':'Synthetic teaching record, not real PubMed evidence.','journal':'Synthetic test only','year':2026,'doi':None,'url':'','importable':True}}
                query={'q':title,'mode':'dense','top_k':50}
                def search(c):
                    t=time.perf_counter();r=c.get('/api/v1/retrieval/search',params=query);b=r.json();return {'http_status':r.status_code,'seconds':round(time.perf_counter()-t,3),'index_stats':b.get('index_stats'),'new_pmid_in_top50':pid in [x['pmid'] for x in b.get('items',[])],'detail':b.get('detail')}
                with TestClient(release_api.create_app(db.parent,pubmed_client=TestClientPubMed())) as c:
                    initial=search(c);result['live_dense']={'status':'needs_review','initial':initial,'synthetic_test_only':True}
                    if initial['http_status']==200:
                        r=c.post('/api/v1/pubmed/import',json={'pmids':[pid]});result['live_dense']['import_http_status']=r.status_code
                        after=search(c);result['live_dense']['after_import']=after
                        r2=c.post('/api/v1/pubmed/import',json={'pmids':[pid]});result['live_dense']['duplicate_detected']=r2.status_code==200 and r2.json().get('duplicates')==[pid]
                if result['live_dense'].get('after_import',{}).get('http_status')==200:
                    with TestClient(release_api.create_app(db.parent)) as c:restart=search(c)
                    a=initial['index_stats'];b=after['index_stats'];z=restart['index_stats'];result['live_dense']['after_restart']=restart
                    ok=(a['encoded_vectors']==n_index and b['encoded_vectors']==1 and b['reused_vectors']==n_index and b['total_vectors']==n_index+1 and restart['http_status']==200 and z['encoded_vectors']==0 and z['reused_vectors']==n_index+1 and after['new_pmid_in_top50'] and result['live_dense']['duplicate_detected'] and result['live_dense']['import_http_status']==200)
                    result['live_dense']['status']='passed' if ok else 'needs_review'
        except Exception as e:result['live_dense'].update(status='error',error_type=type(e).__name__,detail=str(e)[:300])
    result.update(rc5_unchanged=hashlib.sha256(source.read_bytes()).hexdigest()==before and count(source)==n,rc6_rows_after=count(working),synthetic_record_not_in_working_library=count(working)==n)
    return result
if __name__=='__main__':
    r=main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='1');Path(sys.argv[4]).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(r,ensure_ascii=False,indent=2))
