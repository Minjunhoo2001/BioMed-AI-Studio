from pathlib import Path
import csv,json,sys,time,statistics
import httpx
from evaluation.biomed_eval06 import read_db,agent_checks,AGENT_CASES

def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def case_specs(records):
    ids=sorted((p for p in records if p.isdigit() and len(p)<=12 and records[p].get('title')),key=lambda p:int(p))
    if len(ids)<2: raise ValueError('Need at least two real PMID records')
    p,q=ids[0],ids[1]
    cases=[dict(id=k,question=v[0],backend=v[1],kind='original') for k,v in AGENT_CASES.items()]
    cases.extend([
        dict(id='a4',question='请统计本地文献数据库中的全部文献数量。',backend='direct',kind='count'),
        dict(id='a5',question='请使用计数工具查询本地文献总数。',backend='mcp',kind='count'),
        dict(id='a6',question=f'Get the paper details for PMID {p}.',backend='direct',kind='detail',pmid=p),
        dict(id='a7',question=f'Get the paper details for PMID {q}.',backend='mcp',kind='detail',pmid=q),
        dict(id='a8',question='Search local literature for oral microbiome colorectal cancer. Return search results only, top 3.',backend='direct',kind='search',terms=['oral','microbiome','colorectal','cancer'],top_k=3),
        dict(id='a9',question='Search oral gut microbial transmission strain sharing, then get details of the first returned PMID.',backend='mcp',kind='chain',terms=['oral','gut','transmission']),
        dict(id='a10',question='Search the local database for 口腔微生物与结直肠癌. Return the search results only, top 3, hybrid mode.',backend='direct',kind='search',terms=[],top_k=3,mode='hybrid'),
    ])
    return cases

def checks(spec,b,records):
    kind=spec['kind']; backend=spec['backend']; trace=b.get('trace',[])
    if not isinstance(trace,list): raise ValueError('Invalid trace')
    if kind=='original': return agent_checks(spec['id'],b,records,backend)
    if kind=='count': return agent_checks('a1',b,records,backend)
    names=[x.get('tool') for x in trace]
    expect={'detail':['get_paper_details'],'search':['search_literature'],'chain':['search_literature','get_paper_details']}[kind]
    selection=names==expect; args_ok=result_ok=False
    source='mcp' if backend=='mcp' else 'legacy_direct'
    def detail(t,p):
        arg=t.get('arguments',{}); res=t.get('result',{}); ref=records.get(p,{})
        return (arg.get('pmid')==p, str(res.get('pmid'))==p and res.get('found') is True and t.get('source')==source and res.get('title')==ref.get('title'))
    if selection:
        if kind=='detail': args_ok,result_ok=detail(trace[0],spec['pmid'])
        else:
            t=trace[0]; a=t.get('arguments',{}); hits=t.get('result',{}).get('items',[])
            ids=[str(x.get('pmid')) for x in hits]; query=str(a.get('query','')).lower()
            args_ok=all(x in query for x in spec['terms'])
            if spec['id']=='a10': args_ok=args_ok and (('口腔' in query and '结直肠癌' in query) or all(x in query for x in ('oral','microbiome','colorectal','cancer')))
            if 'top_k' in spec: args_ok=args_ok and a.get('top_k')==spec['top_k']
            if 'mode' in spec: args_ok=args_ok and a.get('mode','hybrid')==spec['mode']
            result_ok=bool(ids) and len(ids)==len(set(ids)) and set(ids)<=records.keys() and t.get('source')=='retrieval_service'
            if kind=='search': result_ok=result_ok and len(ids)<=spec['top_k']
            if kind=='chain':
                da,dr=detail(trace[1],ids[0]) if ids else (False,False); args_ok=args_ok and da; result_ok=result_ok and dr
    success=bool(selection and args_ok and result_ok and all(t.get('success') is True for t in trace) and b.get('status')=='completed')
    return dict(tool_sequence_ok=selection,arguments_ok=bool(args_ok),tool_result_ok=bool(result_ok),task_tool_success=success,agent_status=b.get('status'),tool_names=names,answer_draft_correctness='not_assessed')

def run(base,db,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    records=read_db(db); cases=case_specs(records); report={'status':'running','version':'1.0.0-rc3','n_planned':len(cases),'cases':{},'manual_answer_correctness':'pending','database_rows':len(records)}
    labels=[]
    with httpx.Client(base_url=base,trust_env=False,timeout=httpx.Timeout(1100,connect=5)) as client:
        info=client.get('/openapi.json'); info.raise_for_status(); ready=client.get('/ready'); ready.raise_for_status()
        assert info.json()['info']['version']=='1.0.0-rc3' and ready.json()['papers']==len(records), 'Wrong backend or database'
        for spec in cases:
            cid=spec['id']; print('RC2',cid,spec['backend'],flush=True); t=time.perf_counter(); row={'backend':spec['backend'],'http_status':None,'status':'error','task_tool_success':False}
            try:
                r=client.post('/api/v1/agent/run',json={k:spec[k] for k in ('question','backend')}); row['http_status']=r.status_code; b=r.json()
                if r.status_code==200:
                    row.update(checks(spec,b,records)); row['status']='passed_tool_checks' if row['task_tool_success'] else 'needs_review'
                    row['model_events']=b.get('model_events',[])
                    # Local-only review: includes model draft and supporting tool results.
                    write(out/f'{cid}_local_response.json',b)
                    labels.append({'case':cid,'question':spec['question'],'answer_draft':b.get('answer_draft',''),'correctness':'','notes':''})
                else:
                    detail=b.get('detail',{}); row['model_events']=detail.get('model_events',[]) if isinstance(detail,dict) else []
            except Exception as exc: row['error_type']=type(exc).__name__
            row['seconds']=round(time.perf_counter()-t,3); report['cases'][cid]=row
            write(out/'rc2_agent_benchmark.json',report); print(row['status'],row['seconds'],flush=True)
    n=sum(x['task_tool_success'] for x in report['cases'].values()); report.update(status='completed',n_passed=n,task_tool_success_rate=n/len(cases),original_passed=sum(report['cases'][k]['task_tool_success'] for k in ('a1','a2','a3')),median_attempt_seconds=statistics.median(x['seconds'] for x in report['cases'].values()))
    with (out/'agent_answer_labels.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['case','question','answer_draft','correctness','notes']); w.writeheader(); w.writerows(labels)
    write(out/'rc2_agent_benchmark.json',report)
    return report

if __name__=='__main__': run(sys.argv[1],sys.argv[2],sys.argv[3])
