"""Evaluation of the existing local BioMed API; no source/database writes."""
import csv, json, math, time, sqlite3, statistics, uuid
from contextlib import closing
from pathlib import Path
from collections import defaultdict
import httpx

BASE = 'http://127.0.0.1:8014'
MODES = ('bm25','dense','hybrid','rerank')
QUERIES = {'q1':'oral microbiome colorectal cancer','q2':'oral gut microbial transmission strain sharing','q3':'口腔微生物与结直肠癌'}
RAG_CASES = {'r1':'What evidence links oral microbiome composition with colorectal cancer?'}
AGENT_CASES = {'a1':('How many papers are in the local literature database? Use the count tool.','direct'),
 'a2':('Search oral microbiome colorectal cancer, then retrieve details of the first returned PMID.','direct'),
 'a3':('How many papers are in the local literature database? Use the count tool.','mcp')}
ROUTES = {'/health':'get','/ready':'get','/api/v1/retrieval/search':'get','/api/v1/rag/answer':'post','/api/v1/agent/run':'post'}

def quantile(xs,p):
    if not xs: return None
    v=sorted(xs); i=(len(v)-1)*p; a=math.floor(i); b=math.ceil(i)
    return v[a]+(v[b]-v[a])*(i-a)

def ranking_metrics(ids, grades, k=5):
    # All candidates in the judged pool must be labeled by caller; no unjudged-as-negative.
    if k<1 or len(set(ids))!=len(ids) or any(i not in grades for i in ids[:k]): raise ValueError('Incomplete or duplicate ranking')
    if any(type(g) is not int or g not in (0,1,2) for g in grades.values()): raise ValueError('Invalid relevance grade')
    ranked=ids[:k]; rel=[grades[i] for i in ranked]; hits=sum(g>0 for g in rel); nrel=sum(g>0 for g in grades.values())
    def dcg(gs): return sum((2**g-1)/math.log2(j+2) for j,g in enumerate(gs))
    ideal=dcg(sorted(grades.values(),reverse=True)[:k])
    return {'precision_at_k':hits/k,'pooled_recall_at_k':hits/nrel if nrel else None,
            'mrr_at_k':next((1/(i+1) for i,g in enumerate(rel) if g>0),0.0),
            'pooled_ndcg_at_k':dcg(rel)/ideal if ideal else None,'relevant_in_pool':nrel}

def read_db(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True,timeout=5)) as conn:
        conn.execute('PRAGMA query_only=ON'); conn.row_factory=sqlite3.Row
        return {str(x['pmid']):dict(x) for x in conn.execute('SELECT pmid,title,abstract FROM papers')}

from biomed_rag.quote_policy import normalize_quote as normalize, verify_item

def rag_checks(body, records):
    if not isinstance(body.get('claims'),list) or not isinstance(body.get('conflicts'),list) or not isinstance(body.get('retrieved_pmids'),list) or type(body.get('abstained')) is not bool: raise ValueError('Invalid RAG shape')
    retrieved=set(map(str,body['retrieved_pmids'])); sources={str(s['pmid']) for s in body.get('evidence_sources',[])}
    rows=[]
    for kind,items,idskey,textkey in [('claim',body['claims'],'citation_pmids','text'),('conflict',body['conflicts'],'pmids','description')]:
        for i,item in enumerate(items):
            ids=list(map(str,item.get(idskey,[]))); quotes=item.get('evidence_quotes',[]); qids=[str(q.get('pmid','')) for q in quotes]
            abstracts={p:records[p].get('abstract') for p in retrieved & sources & records.keys()}
            valid, quote_ok, reason = verify_item(ids, quotes, abstracts, require_two=(kind=='conflict'))
            rows.append({'item_id':f'{kind}_{i+1}','kind':kind,'text':item.get(textkey,''),'pmids':ids,'quotes':quotes,'citation_ok':valid,'quote_ok':quote_ok,'validation_reason':reason,'n_citations':len(ids),'n_quotes':len(quotes)})
    return {'items':rows,'n_items':len(rows),'n_citation_valid':sum(r['citation_ok'] for r in rows),'n_quote_valid':sum(r['quote_ok'] for r in rows),'abstained':body['abstained'],'api_validation_status':body.get('citation_validation_status'),'rejected_count':len(body.get('rejected_outputs',[])),'claim_entailment':'not_assessed'}

def agent_checks(case,body,records,backend):
    trace=body.get('trace'); status=body.get('status')
    if not isinstance(trace,list) or not isinstance(status,str): raise ValueError('Invalid Agent shape')
    names=[t.get('tool') for t in trace]; expected=['search_literature','get_paper_details'] if case=='a2' else ['count_papers']
    selection=names==expected; args_ok=False; result_ok=False
    if selection:
        if case=='a2':
            s,d=trace; query=s.get('arguments',{}).get('query',''); hits=s.get('result',{}).get('items',[])
            first=str(hits[0].get('pmid','')) if hits else ''
            args_ok=bool(first and first in records and str(d.get('arguments',{}).get('pmid',''))==first and all(w in query.lower() for w in ('oral','microbiome','colorectal','cancer')))
            result_ok=bool(first and str(d.get('result',{}).get('pmid',''))==first and d.get('result',{}).get('found') is True and d.get('source')=='legacy_direct' and s.get('source')=='retrieval_service')
        else:
            t=trace[0]; args_ok=t.get('arguments')=={}; result_ok=type(t.get('result',{}).get('paper_count')) is int and t['result']['paper_count']==len(records) and t.get('source')==('mcp' if backend=='mcp' else 'legacy_direct')
    success=bool(selection and args_ok and result_ok and all(t.get('success') is True for t in trace) and status=='completed')
    return {'tool_sequence_ok':selection,'arguments_ok':args_ok,'tool_result_ok':result_ok,'task_tool_success':success,'agent_status':status,'tool_names':names,'answer_draft_correctness':'not_assessed'}

class Recorder:
    def __init__(self,folder,transport=None):
        self.folder=Path(folder); self.folder.mkdir(parents=True,exist_ok=True); self.rows=[]; self.client=httpx.Client(base_url=BASE,trust_env=False,transport=transport)
    def close(self): self.client.close()
    def call(self,group,case,method,path,*,params=None,payload=None,timeout=60,mode=None,repeat=None):
        print(f'[{group}] {case} {mode or ""} repeat={repeat or "-"}',flush=True)
        t=time.perf_counter(); row={'group':group,'case':case,'method':method,'path':path,'mode':mode,'repeat':repeat,'http_status':None,'status':'error'}; body=None
        try:
            r=self.client.request(method,path,params=params,json=payload,timeout=httpx.Timeout(timeout,connect=5)); row['http_status']=r.status_code; r.raise_for_status(); body=r.json()
            if not isinstance(body,dict): raise ValueError('Non-object JSON')
            row['status']='ok'
        except (httpx.HTTPError,ValueError) as exc: row['error_type']=type(exc).__name__; body=None
        row['seconds']=round(time.perf_counter()-t,6); self.rows.append(row)
        with (self.folder/'requests.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n')
        if body is not None: (self.folder/f"response_{len(self.rows):03d}.json").write_text(json.dumps(body,ensure_ascii=False,indent=2),encoding='utf-8')
        return body,row

def monitoring(rows):
    groups=defaultdict(list)
    for r in rows: groups[r['group']+(':'+r['mode'] if r.get('mode') else '')].append(r)
    out={}
    for g,rs in groups.items():
        good=[r['seconds'] for r in rs if r['status']=='ok']; n=len(rs)
        out[g]={'n_requests':n,'n_http_json_ok':len(good),'error_rate':(n-len(good))/n,'p50_success_seconds':quantile(good,.5),'p95_success_seconds':quantile(good,.95),'small_sample':len(good)<20,'all_attempt_p95_seconds':quantile([r['seconds'] for r in rs],.95)}
    return out

def write_csv(path,fields,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def run_benchmark(rec,records,*,repeats=2,run_rag=True,run_agent=True,run_mcp=True):
    report={'status':'running','n_database_records':len(records),'retrieval':[],'rag':{},'agent':{},'manual_quality':'pending','monitoring':{}}
    rankings={}; pools=defaultdict(set); rag_review=[]; agent_review=[]
    for path in ('/health','/ready','/openapi.json'):
        body,_=rec.call('preflight',path,'GET',path,timeout=10)
        ok=bool(body) and (body.get('status')=='ok' if path=='/health' else body.get('status')=='ready' and body.get('papers')==len(records) if path=='/ready' else all(m in body.get('paths',{}).get(p,{}) for p,m in ROUTES.items()))
        if not ok:
            report.update(status='blocked',reason=f'Preflight failed: {path}',monitoring=monitoring(rec.rows)); return report
    for qid,q in QUERIES.items():
        for mode in MODES:
            for rep in range(1,repeats+1):
                body,row=rec.call('retrieval',qid,'GET','/api/v1/retrieval/search',params={'q':q,'mode':mode,'top_k':5,'rewrite':'false'},timeout=210,mode=mode,repeat=rep)
                item={'query_id':qid,'mode':mode,'repeat':rep,'seconds':row['seconds'],'status':'error'}
                if body is not None:
                    try:
                        ids=[str(x['pmid']) for x in body['items']]; actual=body['actual_mode']; valid=actual==mode and 0<len(ids)<=5 and len(ids)==len(set(ids)) and set(ids)<=records.keys()
                        item.update(status='passed_contract' if valid else 'needs_review',actual_mode=actual,pmids=ids,returned=len(ids),warnings=body.get('warnings',[]))
                        if valid and rep==1: rankings[f'{qid}:{mode}']=ids; pools[qid].update(ids)
                    except (KeyError,TypeError,ValueError): item['status']='invalid_response'
                report['retrieval'].append(item)
    for cid,q in RAG_CASES.items() if run_rag else []:
        body,row=rec.call('rag',cid,'POST','/api/v1/rag/answer',payload={'question':q,'mode':'hybrid','top_k':5,'rewrite':False},timeout=420)
        entry={'status':'error','seconds':row['seconds']}
        if body is not None:
            try:
                entry.update(rag_checks(body,records)); entry['status']='passed_quote_checks' if entry['n_items']>0 and entry['n_quote_valid']==entry['n_items'] and entry['rejected_count']==0 and not entry['abstained'] else 'needs_review'
                for r in entry['items']: rag_review.append({'case':cid,'item_id':r['item_id'],'text':r['text'],'pmids':';'.join(r['pmids']),'quotes':json.dumps(r['quotes'],ensure_ascii=False),'entailment':'','scientific_correctness':'','notes':''})
            except (KeyError,TypeError,ValueError): entry['status']='invalid_response'
        report['rag'][cid]=entry
    for cid,(q,backend) in AGENT_CASES.items() if run_agent else []:
        if backend=='mcp' and not run_mcp: continue
        body,row=rec.call('agent',cid,'POST','/api/v1/agent/run',payload={'question':q,'backend':backend},timeout=1100,mode=backend)
        entry={'status':'error','seconds':row['seconds'],'backend':backend}
        if body is not None:
            try:
                entry.update(agent_checks(cid,body,records,backend)); entry['status']='passed_tool_checks' if entry['task_tool_success'] else 'needs_review'; agent_review.append({'case':cid,'answer_draft':body.get('answer_draft',''),'correctness':'','notes':''})
            except (KeyError,TypeError,ValueError,AttributeError): entry['status']='invalid_response'
        report['agent'][cid]=entry
    pool_rows=[{'query_id':qid,'query':QUERIES[qid],'pmid':pmid,'title':records[pmid]['title'],'abstract':records[pmid]['abstract'],'relevance':'','notes':''} for qid in QUERIES for pmid in sorted(pools[qid])]
    write_csv(rec.folder/'retrieval_labels.csv',['query_id','query','pmid','title','abstract','relevance','notes'],pool_rows)
    write_csv(rec.folder/'rag_labels.csv',['case','item_id','text','pmids','quotes','entailment','scientific_correctness','notes'],rag_review)
    write_csv(rec.folder/'agent_labels.csv',['case','answer_draft','correctness','notes'],agent_review)
    report['rankings']=rankings; report['pool_ids']={q:sorted(p) for q,p in pools.items()}; report['monitoring']=monitoring(rec.rows); report['status']='completed'; report['rag_citation_item_rate']=ratio(sum(r.get('n_citation_valid',0) for r in report['rag'].values()),sum(r.get('n_items',0) for r in report['rag'].values())); report['agent_component_rates']={k:ratio(sum(bool(r.get(k,False)) for r in report['agent'].values()),len(report['agent'])) for k in ('tool_sequence_ok','arguments_ok','tool_result_ok')}; report['rag_quote_item_rate']=ratio(sum(r.get('n_quote_valid',0) for r in report['rag'].values()),sum(r.get('n_items',0) for r in report['rag'].values())); report['agent_task_tool_success_rate']=ratio(sum(r.get('task_tool_success',False) for r in report['agent'].values()),len(report['agent'])); report['retrieval_contract_rate']=ratio(sum(r['status']=='passed_contract' for r in report['retrieval']),len(report['retrieval'])); return report

def ratio(a,b): return a/b if b else None

def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def score_manual(folder,report):
    folder=Path(folder); result={'retrieval':{},'rag':{},'agent':{},'status':'pending'}
    if report.get('status')!='completed': return result
    rows=csv_rows(folder/'retrieval_labels.csv'); seen=set(); grades=defaultdict(dict)
    for r in rows:
        key=(r['query_id'],r['pmid']); val=r['relevance'].strip()
        if key in seen or r['pmid'] not in report['pool_ids'].get(r['query_id'],[]): raise ValueError('Unexpected/duplicate retrieval label row')
        seen.add(key)
        if val:
            if val not in ('0','1','2'): raise ValueError('Relevance must be 0/1/2 or blank')
            grades[key[0]][key[1]]=int(val)
    for key,ids in report['rankings'].items():
        qid=key.split(':')[0]; pool=report['pool_ids'][qid]
        result['retrieval'][key]=ranking_metrics(ids,grades[qid],5) if set(grades[qid])==set(pool) else {'status':'pending','judged':len(grades[qid]),'pool_size':len(pool)}
    def manual_rate(name,fields,expected,key_fields):
        rs=csv_rows(folder/name); keys=[tuple(r[k] for k in key_fields) for r in rs]
        if len(set(keys))!=len(keys) or set(keys)!=set(expected): raise ValueError('Missing/duplicate/unexpected review row: '+name)
        out={}
        for f in fields:
            values=[r[f].strip() for r in rs]
            if any(v not in ('','0','1','uncertain') for v in values): raise ValueError('Manual labels: 0/1/uncertain or blank')
            n=sum(v in ('0','1') for v in values); out[f]={'n_items':len(values),'n_decided':n,'n_uncertain':values.count('uncertain'),'n_blank':values.count(''),'rate_among_decided':ratio(values.count('1'),n)}
        return out
    result['rag']=manual_rate('rag_labels.csv',['entailment','scientific_correctness'],[(cid,r['item_id']) for cid,e in report['rag'].items() for r in e.get('items',[])],['case','item_id'])
    result['agent']=manual_rate('agent_labels.csv',['correctness'],[(cid,) for cid,e in report['agent'].items() if 'agent_status' in e],['case'])
    result['retrieval_macro_by_mode']={}
    for mode in MODES:
        scored=[v for k,v in result['retrieval'].items() if k.endswith(':'+mode) and 'precision_at_k' in v]
        result['retrieval_macro_by_mode'][mode]={'n_queries_scored':len(scored),'metrics':{k:(statistics.mean(vals) if (vals:=[v[k] for v in scored if v[k] is not None]) else None) for k in ('precision_at_k','pooled_recall_at_k','mrr_at_k','pooled_ndcg_at_k')}}
    result['status']='scored_available_labels' if any('precision_at_k' in x for x in result['retrieval'].values()) or any(x['n_decided'] for section in ('rag','agent') for x in result[section].values()) else 'pending'; return result
