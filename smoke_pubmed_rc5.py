from pathlib import Path
import json,sys,sqlite3,tempfile,hashlib,os
from contextlib import closing
from fastapi.testclient import TestClient
from pubmed_live import snapshot,read_only,existing_ids
from release_api import create_app

def count(db):
    with closing(read_only(db)) as c:return c.execute('SELECT COUNT(*) FROM papers').fetchone()[0]
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main(source,work,live):
    before=count(source); original_hash=sha(source);db=snapshot(source,work/'biomed.db')
    report={'original_rows':before,'working_rows':count(db),'original_db_sha256_before':original_hash,'working_copy':True,'network':{'status':'skipped'}}
    # Copy optional original index as a reusable input. Hash checking in RC4 handles staleness.
    idx=source.parent/'embeddings/literature_index.npz'
    if idx.is_file():
        import shutil
        target=work/'embeddings/literature_index.npz';target.parent.mkdir();shutil.copy2(idx,target)
    with TestClient(create_app(work)) as c:
        r=c.get('/api/v1/retrieval/search',params={'q':'oral microbiome','mode':'bm25','top_k':5});report['local_bm25']={'status_code':r.status_code,'returned':r.json().get('returned'),'actual_mode':r.json().get('actual_mode')}
        report['routes']={p:p in c.get('/openapi.json').json()['paths'] for p in ['/api/v1/pubmed/search','/api/v1/pubmed/import','/api/v1/pubmed/status']}
    if live:
        try:
            # Live test writes only a disposable third database, not the working library.
            with tempfile.TemporaryDirectory() as tmp:
                test_db=snapshot(db,Path(tmp)/'biomed.db')
                with TestClient(create_app(test_db.parent)) as c:
                    c.get('/api/v1/retrieval/search',params={'q':'oral microbiome','mode':'bm25'})
                    r=c.post('/api/v1/pubmed/search',json={'query':'oral microbiome AND (gut OR intestinal)','years':5,'limit':10})
                    if r.status_code!=200:report['network']={'status':'search_failed','http_status':r.status_code,'detail':r.json().get('detail')}
                    else:
                        data=r.json();available=[x for x in data['items'] if x['importable'] and not x['in_library'] and x['has_abstract']]
                        network={'status':'search_passed_no_new_eligible_record','count':data['count'],'preview':len(data['items']),'missing_pmids':len(data['missing_pmids'])}
                        report['network']=network
                        if available:
                            row=available[0];pid=row['pmid'];p={'pmids':[pid]}
                            first=c.post('/api/v1/pubmed/import',json=p);network['import_http_status']=first.status_code
                            if first.status_code!=200:network.update(status='import_failed',detail=first.json().get('detail'))
                            else:
                                a=first.json();second=c.post('/api/v1/pubmed/import',json=p);b=second.json();r=c.get('/api/v1/retrieval/search',params={'q':row['title'][:300],'mode':'bm25','top_k':50});
                                hit=r.status_code==200 and pid in [x['pmid'] for x in r.json().get('items',[])]
                                ok=a['inserted']==[pid] and a['after']==a['before']+1 and second.status_code==200 and b.get('duplicates')==[pid] and b.get('after')==a['after'] and hit
                                network.update(status='passed' if ok else 'needs_review',pmid=pid,inserted=a['inserted'],duplicate_http_status=second.status_code,duplicates=b.get('duplicates'),bm25_new_pmid_returned=hit,working_copy_not_written_by_test=True)
        except Exception as e:report['network']={'status':'error','error_type':type(e).__name__}
    report.update(original_rows_after=count(source),working_rows_after=count(db),original_db_sha256_unchanged=sha(source)==original_hash)
    return report
if __name__=='__main__':
    result=main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='1');Path(sys.argv[4]).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))
