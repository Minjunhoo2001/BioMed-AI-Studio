import json,sys,time,csv,math
from pathlib import Path
import httpx
from biomed_integration.multilingual import has_han
from evaluation.biomed_eval06 import read_db
from benchmark_rag_rc4 import run as rag_run
QUERIES={'q1':'oral microbiome colorectal cancer','q2':'oral gut microbial transmission strain sharing','q3':'口腔微生物与结直肠癌','q4':'口腔菌群向肠道传播与菌株共享','q5':'具核梭杆菌 Fusobacterium nucleatum 与 CRC'}
MODES=['bm25','dense','hybrid','rerank']
def check(b,q,mode,records,k=5):
    items=b.get('items',[]); ids=[str(x['pmid']) for x in items]; actual=b.get('actual_mode'); effective=b.get('effective_sparse_query')
    valid=(b.get('query')==q and b.get('requested_mode')==mode and b.get('returned')==len(items) and 0<len(items)<=k and len(ids)==len(set(ids)) and all(p in records for p in ids) and [x['rank'] for x in items]==list(range(1,len(items)+1)) and all(math.isfinite(x['score']) for x in items))
    translated=bool(has_han(q) and mode!='dense' and isinstance(effective,str) and effective and not has_han(effective))
    return {'contract_pass':bool(valid and actual==mode and (not has_han(q) or mode=='dense' or translated)), 'valid_nonempty':valid,'actual_mode':actual,'translated':translated,'effective_sparse_query':effective,'warnings':b.get('warnings',[]),'pmids':ids,'returned':len(ids)}
def run(base,db,out,old_report):
    out=Path(out); records=read_db(db); rows=[]; pool={}; result={'status':'running','version':'1.0.0-rc4','database_rows':len(records),'retrieval':rows}
    path=out/'rc4_multilingual_benchmark.json'
    def save():path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    save()
    with httpx.Client(base_url=base,timeout=httpx.Timeout(360,connect=5),trust_env=False) as c:
        assert c.get('/openapi.json').json()['info']['version']=='1.0.0-rc4'
        assert c.get('/ready').json()['papers']==len(records)
        for qid,q in QUERIES.items():
            for mode in MODES:
                for repeat in (1,2):
                    t=time.perf_counter();row={'query_id':qid,'language':'han' if has_han(q) else 'english','mode':mode,'repeat':repeat,'contract_pass':False}
                    try:
                        r=c.get('/api/v1/retrieval/search',params={'q':q,'mode':mode,'top_k':5,'rewrite':False});row['http_status']=r.status_code;r.raise_for_status();row.update(check(r.json(),q,mode,records))
                        pool.setdefault(qid,set()).update(p for p in row['pmids'] if p in records)
                    except Exception as e:row['error_type']=type(e).__name__
                    row['seconds']=round(time.perf_counter()-t,4);rows.append(row);save();print(qid,mode,repeat,row['contract_pass'],row['seconds'],flush=True)
    def group(rs):return {'passed':sum(x['contract_pass'] for x in rs),'planned':len(rs)}
    result.update(retrieval_groups={'all':group(rows),'original_q1_q3':group([x for x in rows if x['query_id'] in ('q1','q2','q3')]),'chinese_mixed':group([x for x in rows if x['language']=='han']),'original_q3':group([x for x in rows if x['query_id']=='q3'])},retrieval_quality='manual_pending')
    with (out/'rc4_retrieval_labels.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['query_id','query','pmid','title','abstract','relevance','notes'])
        for qid,ids in pool.items():
            for p in sorted(ids):w.writerow([qid,QUERIES[qid],p,records[p].get('title'),records[p].get('abstract'),'',''])
    save();rag=rag_run(base,db,out,old_report); result['rag']=rag
    case=rag['cases']['r3']; texts=[x['text'] for x in case.get('items',[])]; result['chinese_rag']={'nonempty_verified':case.get('all_returned_quotes_verified',False),'n_items':len(texts),'items_containing_han':sum(has_han(t) for t in texts),'language_fluency':'not_assessed','semantic_entailment':'not_assessed'}
    result['status']='completed';save();return result
if __name__=='__main__':run(*sys.argv[1:])
