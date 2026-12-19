"""Final local benchmark. Never publish the generated evaluation directory."""
import csv, json, re, time, random, hashlib, statistics, argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from contextlib import closing
import sqlite3
from evaluation.biomed_eval06 import read_db, rag_checks, ranking_metrics
from benchmark_agent_rc2 import case_specs, checks as agent_checks

QUERIES={'q1':'oral microbiome colorectal cancer','q2':'oral gut microbial transmission strain sharing','q3':'口腔微生物与结直肠癌','q4':'口腔菌群向肠道传播与菌株共享','q5':'具核梭杆菌 Fusobacterium nucleatum 与 CRC'}
QUESTIONS={'r1':'What evidence links oral microbiome composition with colorectal cancer?','r2':'What evidence supports oral to gut microbial transmission and strain sharing?','r3':'口腔微生物与结直肠癌的关联有哪些研究证据？'}
MODES=('bm25','dense','hybrid','rerank')
FIELDS=('outcome','exposure','comparison','model','subgroup','adjustment')
NUM=('measure','estimate','ci_lower','ci_upper')
FACTS=('study_design','population','sample_size','exposure','outcome','follow_up')

def write(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv_out(p,fields,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def csv_in(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ratio_screen(text):
    return bool(re.search(r'\b(?:HR|OR|RR|aHR|aOR|aRR)\b|(?i:\b(?:hazard ratios?|odds ratios?|risk ratios?|relative risks?)\b)',text) and re.search(r'\bCI\b|(?i:\bconfidence intervals?\b)',text))
def prepare(db,out,exclude=()):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # The broad screening regex is deliberately independent of the production parser.
    rng=random.Random(20261215);records=read_db(db)
    elig=[p for p in sorted(records) if p.isdigit() and len(p)<=12 and 20<=len((records[p]['abstract'] or '').strip()) and len(records[p]['abstract'] or '')<=6000 and not re.search(r'^(retract|withdraw|notice of retraction)',records[p]['title'] or '',re.I)]
    def candidate(p):return ratio_screen(records[p]['abstract'])
    elig=[p for p in elig if p not in set(exclude)]
    pools=[[p for p in elig if candidate(p)],[p for p in elig if not candidate(p)]]
    selected=[]
    for group,pool,n in zip(('ratio_screen','other'),pools,(6,4)):
        for p in rng.sample(pool,min(n,len(pool))):selected.append({'pmid':p,'stratum':group,'title':records[p]['title'],'abstract':records[p]['abstract']})
    rng.shuffle(selected)
    write(out/'extraction_sources_private.json',selected)
    write(out/'extraction_gold_private.json',[{'pmid':r['pmid'],'reviewed':False,'effects':[],'facts':[],'notes':''} for r in selected])
    write(out/'sampling.json',{'seed':20261215,'eligible':len(elig),'ratio_screen_pool':len(pools[0]),'other_pool':len(pools[1]),'sample_size':len(selected),'requested':[6,4],'database_sha256':sha(db),'scope':'stratified local abstract pilot; not independent external validation or representative of all literature'})
    return selected

def norm(x):return ' '.join(str(x).split()).casefold() if x is not None and str(x).strip() else None
def dec(x):
    if x is None or x=='':return None
    v=Decimal(str(x));
    if not v.is_finite():raise ValueError('Nonfinite number')
    return v

def numeric(row):
    measure=str(row['measure']).upper();assert measure in ('HR','OR','RR')
    est,lo,hi=(dec(row.get(k)) for k in NUM[1:]);assert est is not None and est>0
    assert (lo is None)==(hi is None) and (lo is None or 0<lo<=est<=hi)
    return (measure,est,lo,hi)

def metric(tp,fp,fn):
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
def compare(g,o):
    g,o=Counter(g),Counter(o);return metric(sum((g&o).values()),sum((o-g).values()),sum((g-o).values()))
def sum_metrics(rows):return metric(*(sum(x[k] for x in rows) for k in ('tp','fp','fn')))
def effect_scores(gold,obs):
    result={'numeric':compare(map(numeric,gold),map(numeric,obs))}
    for field in FIELDS:
        # Field must attach to the same numeric tuple; duplicate rows counted as multisets.
        result[field]=compare((numeric(x)+(norm(x.get(field)),) for x in gold if norm(x.get(field))), (numeric(x)+(norm(x.get(field)),) for x in obs if norm(x.get(field))))
    result['complete_effect_row']=compare((numeric(x)+tuple(norm(x.get(f)) for f in FIELDS) for x in gold),(numeric(x)+tuple(norm(x.get(f)) for f in FIELDS) for x in obs))
    return result

def grade_fraction(rows,key,positive,allowed):
    vals=[x.get(key,'').strip() for x in rows];assert all(v in allowed|{''} for v in vals),f'Invalid {key} label'
    decided=[x for x in vals if x not in ('','unassessable')]
    return {'n_total':len(vals),'n_decided':len(decided),'n_unassessable':vals.count('unassessable'),'coverage':len(decided)/len(vals) if vals else None,'positive_rate_among_decided':decided.count(positive)/len(decided) if decided else None}

def score(out):
    out=Path(out);raw=read(out/'benchmark_private.json');report={'status':'manual_pending','retrieval':{},'rag':{},'agent':{},'extraction':{}}
    pools=defaultdict(set); rankings={}
    for r in raw['retrieval']:
        if r.get('contract_pass') and r['repeat']==1:
            pools[r['query_id']].update(r['pmids']);rankings[(r['query_id'],r['mode'])]=r['pmids']
    labels=defaultdict(dict);expected={(q,p) for q,ps in pools.items() for p in ps};seen=set()
    for row in csv_in(out/'retrieval_labels_private.csv'):
        key=(row['query_id'],row['pmid']);assert key in expected and key not in seen;seen.add(key)
        val=row['grade'].strip();assert val in ('','0','1','2')
        if val:labels[key[0]][key[1]]=int(val)
    assert seen==expected,'Do not remove label rows'
    bymode=defaultdict(list)
    for (q,m),ids in rankings.items():
        if set(labels[q])==pools[q]:
            x=ranking_metrics(ids,labels[q],5);bymode[m].append(x);report['retrieval'][q+':'+m]=x
    report['retrieval_coverage']={'labeled':sum(map(len,labels.values())),'pool_size':len(expected),'complete_queries':sum(set(labels[q])==ps for q,ps in pools.items())}
    report['retrieval_macro']={m:{'n_queries':len(xs),**{k:statistics.mean([x[k] for x in xs if x[k] is not None]) if any(x[k] is not None for x in xs) else None for k in ('precision_at_k','pooled_recall_at_k','mrr_at_k','pooled_ndcg_at_k')}} for m,xs in bymode.items()}
    rrows=csv_in(out/'rag_labels_private.csv');arows=csv_in(out/'agent_labels_private.csv')
    assert {(x['case'],x['item_id']) for x in rrows}=={(r['id'],x['item_id']) for r in raw['rag'] for x in r.get('items',[])} and len(rrows)==sum(len(r.get('items',[])) for r in raw['rag'])
    assert {x['case'] for x in arows}=={r['id'] for r in raw['agent'] if r.get('http_status')==200} and len(arows)==sum(r.get('http_status')==200 for r in raw['agent'])
    report['rag']={'entailment':grade_fraction(rrows,'entailment','supported',{'supported','contradicted','insufficient','unassessable'}),'scientific_validity':grade_fraction(rrows,'scientific_validity','correct',{'correct','incorrect','unassessable'})}
    report['agent']=grade_fraction(arows,'correctness','correct',{'correct','incorrect','unassessable'})
    sources=read(out/'extraction_sources_private.json');gold=read(out/'extraction_gold_private.json');assert len(gold)==len(sources) and {x['pmid'] for x in gold}=={x['pmid'] for x in sources}
    preds={x['pmid']:x for x in raw['extraction']};scored=[];det_scored=[];fact_scores=[];reviewed=0;failed=0
    for g in gold:
        assert type(g['reviewed']) is bool
        if not g['reviewed']:continue
        reviewed+=1;p=preds.get(g['pmid'],{})
        # Failed requests are counted as no extracted records, not silently dropped.
        if p.get('http_status')!=200:failed+=1
        b=p.get('body',{}) if p.get('http_status')==200 else {};gs=g['effects'];obs=b.get('effects',[])
        assert isinstance(gs,list) and isinstance(g['facts'],list)
        det_scored.append(effect_scores(gs,p.get('deterministic_only',{}).get('effects',[])))
        if not raw['live']:continue
        x=effect_scores(gs,obs);scored.append(x)
        def ft(rows):return [(str(f['field']),norm(f['value'])) for f in rows if norm(f.get('value'))]
        fact_scores.append(compare(ft(g['facts']),ft(b.get('facts',[]))))
        report['extraction'][g['pmid']]=x
    report['extraction_summary']={'reviewed':reviewed,'planned':len(gold),'failed_reviewed_requests':failed if raw['live'] else None,'deterministic_numeric':sum_metrics([x['numeric'] for x in det_scored]) if det_scored else None,'metrics':{k:sum_metrics([x[k] for x in scored]) for k in ('numeric',*FIELDS,'complete_effect_row')} if scored else {},'study_facts_exact':sum_metrics(fact_scores) if scored else None,'scope':'exact normalized strings, not semantic equivalence; label before viewing predictions'}
    write(out/'manual_quality_report_private.json',report);return report

def run(data,out,live=True):
    from fastapi.testclient import TestClient
    from release_api import create_app
    from extraction_rc8 import Payload
    from hybrid_rc81 import align
    out=Path(out);db=Path(data)/'biomed.db';records=read_db(db);assert records
    assert sha(db)==read(out/'sampling.json')['database_sha256'],'Benchmark database changed since sampling'
    source=read(out/'extraction_sources_private.json');raw={'version':'1.0.0-rc8.2','status':'running','database_rows':len(records),'database_sha256':sha(db),'transport':'in_process_TestClient_with_real_local_models_when_live','live':live,'retrieval':[],'rag':[],'agent':[],'extraction':[]};p=out/'benchmark_private.json'
    def call(c,method,path,**kwargs):
        t=time.perf_counter();row={'http_status':None};body={}
        try:
            r=c.request(method,path,**kwargs);row['http_status']=r.status_code;body=r.json();assert isinstance(body,dict)
        except Exception as e:row['error_type']=type(e).__name__;body={}
        row['seconds']=round(time.perf_counter()-t,4);return row,body
    rlabels=[];alabels=[];pool=defaultdict(set)
    with TestClient(create_app(Path(data)),raise_server_exceptions=False) as c:
        assert c.get('/openapi.json').json()['info']['version']==raw['version'] and c.get('/ready').json()['papers']==len(records)
        for qid,q in QUERIES.items():
            if not live and qid not in ('q1','q2'):continue
            for m in MODES if live else ('bm25',):
                for rep in (1,2):
                    r,b=call(c,'GET','/api/v1/retrieval/search',params={'q':q,'mode':m,'top_k':5,'rewrite':False});ids=[str(x['pmid']) for x in b.get('items',[])];actual=b.get('actual_mode');ok=r['http_status']==200 and actual==m and 0<len(ids)<=5 and len(ids)==len(set(ids)) and set(ids)<=records.keys()
                    r.update(query_id=qid,mode=m,repeat=rep,pmids=ids,actual_mode=actual,contract_pass=ok,effective_sparse_query=b.get('effective_sparse_query'),index_stats=b.get('index_stats'),warnings=b.get('warnings',[]));raw['retrieval'].append(r)
                    if ok and rep==1:pool[qid].update(ids)
                    write(p,raw);print('retrieval',qid,m,rep,ok,flush=True)
        if live:
            for cid,q in QUESTIONS.items():
                r,b=call(c,'POST','/api/v1/rag/answer',json={'question':q,'mode':'hybrid','top_k':5,'rewrite':False});r['id']=cid
                if r['http_status']==200:
                    try:
                        r.update(rag_checks(b,records));r['actual_mode']=b.get('actual_mode');r['nonempty_verified']=bool(r['n_items'] and r['n_quote_valid']==r['n_items'] and r['n_citation_valid']==r['n_items'] and not r['abstained'] and r['actual_mode']=='hybrid')
                        for x in r['items']:rlabels.append({'case':cid,'item_id':x['item_id'],'entailment':'','scientific_validity':'','notes':''})
                    except Exception as e:r['error_type']=type(e).__name__
                r['body']=b;raw['rag'].append(r);write(p,raw);print('rag',cid,r.get('nonempty_verified'),flush=True)
            for spec in case_specs(records):
                r,b=call(c,'POST','/api/v1/agent/run',json={**{k:spec[k] for k in ('question','backend')},'execution_mode':'llm'});r.update(id=spec['id'],backend=spec['backend'],question=spec['question'],task_tool_success=False)
                if r['http_status']==200:
                    alabels.append({'case':spec['id'],'correctness':'','notes':''})
                    try:r.update(agent_checks(spec,b,records))
                    except Exception as e:r['error_type']=type(e).__name__
                r['body']=b;raw['agent'].append(r);write(p,raw);print('agent',spec['id'],r['task_tool_success'],flush=True)
        for x in source:
            if live:r,b=call(c,'POST','/api/v1/extraction/run',json={'pmid':x['pmid']})
            else:
                r={'http_status':None,'seconds':None};b={}
            deterministic=align(Payload(facts=[],effects=[]),x['abstract'],{},'not_called')
            raw['extraction'].append({**r,'pmid':x['pmid'],'body':b,'deterministic_only':deterministic});write(p,raw);print('extraction',x['pmid'],b.get('provider_status','skipped'),flush=True)
    # No source texts in label CSVs; read corresponding private JSON for review.
    csv_out(out/'retrieval_labels_private.csv',('query_id','query','pmid','grade','notes'),[{'query_id':q,'query':QUERIES[q],'pmid':pid,'grade':'','notes':''} for q,ids in sorted(pool.items()) for pid in sorted(ids)])
    write(out/'retrieval_pool_sources_private.json',[{'query_id':q,'pmid':pid,**records[pid]} for q,ids in sorted(pool.items()) for pid in sorted(ids)])
    write(out/'rag_sources_private.json',{pid:records[pid] for r in raw['rag'] for x in r.get('items',[]) for pid in x['pmids'] if pid in records})
    csv_out(out/'rag_labels_private.csv',('case','item_id','entailment','scientific_validity','notes'),rlabels)
    csv_out(out/'agent_labels_private.csv',('case','correctness','notes'),alabels)
    raw['status']='completed';raw['database_unchanged']=sha(db)==raw['database_sha256'];write(p,raw)
    def latency(rs):
        times=[r['seconds'] for r in rs if r['http_status']==200 and r['seconds'] is not None];return {'planned':len(rs),'http_200':len(times),'median_seconds_http_200':statistics.median(times) if times else None,'small_sample':len(times)<20}
    return {'status':'completed' if live else 'partial_software_smoke_only','version':raw['version'],'database_rows':len(records),'database_unchanged':raw['database_unchanged'],'retrieval':{'passed':sum(r['contract_pass'] for r in raw['retrieval']),'planned':40,'attempted':len(raw['retrieval']),'per_mode':{m:{**latency([r for r in raw['retrieval'] if r['mode']==m]),'contract_passed':sum(r['contract_pass'] for r in raw['retrieval'] if r['mode']==m)} for m in MODES}},'rag':{'planned':3,'attempted':len(raw['rag']),'nonempty_verified':sum(r.get('nonempty_verified',False) for r in raw['rag']),'items':sum(r.get('n_items',0) for r in raw['rag']),'verified_quotes':sum(r.get('n_quote_valid',0) for r in raw['rag']),'rejected':sum(r.get('rejected_count',0) for r in raw['rag']),**{k:v for k,v in latency(raw['rag']).items() if k!='planned'}},'agent':{'planned':10,'attempted':len(raw['agent']),'tool_success':sum(r['task_tool_success'] for r in raw['agent']),'mcp_passed':sum(r['task_tool_success'] for r in raw['agent'] if r['backend']=='mcp'),'mcp_attempted':sum(r['backend']=='mcp' for r in raw['agent']),**{k:v for k,v in latency(raw['agent']).items() if k!='planned'}},'extraction':{'sampled':len(source),'provider_ok':sum(r['body'].get('provider_status')=='ok' for r in raw['extraction']),'http_200':sum(r['http_status']==200 for r in raw['extraction']),'gold':'manual_pending'},'scientific_quality':'manual_pending','latency_scope':'in-process ASGI request elapsed time; not browser or network latency'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','score']);p.add_argument('--out',type=Path,required=True);p.add_argument('--data-dir',type=Path);p.add_argument('--no-live',action='store_true');args=p.parse_args()
    if args.action=='prepare':
        assert not (args.out/'extraction_gold_private.json').exists(),'Refusing to overwrite gold';print(len(prepare(args.data_dir/'biomed.db',args.out)))
    elif args.action=='run':
        assert not (args.out/'benchmark_private.json').exists(),'Refusing to overwrite benchmark';print(json.dumps(run(args.data_dir,args.out,not args.no_live),ensure_ascii=False))
    else:print(json.dumps(score(args.out),ensure_ascii=False))
