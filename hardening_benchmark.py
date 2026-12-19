"""Local targeted regression. Previous benchmark stays untouched. New gold before inference."""
import argparse,json,time,statistics
from pathlib import Path
from fastapi.testclient import TestClient
from release_api import create_app
from final_benchmark import read,write,read_db,sha,prepare,effect_scores,sum_metrics,compare,norm
from benchmark_agent_rc2 import case_specs,checks
from extraction_rc8 import Payload
from hybrid_rc81 import align


def call(c,path,payload):
    t=time.perf_counter();b={};status=None;error=None
    try:r=c.post(path,json=payload);status=r.status_code;b=r.json();assert isinstance(b,dict)
    except Exception as exc:error=type(exc).__name__;b={}
    return {'http_status':status,'seconds':round(time.perf_counter()-t,4),'body':b,'error_type':error}

def summarize(rows):
    return {'attempted':len(rows),'passed':sum(x.get('task_tool_success',False) for x in rows),'median_seconds':statistics.median(x['seconds'] for x in rows) if rows else None,'mcp_attempted':sum(x['backend']=='mcp' for x in rows),'mcp_passed':sum(x.get('task_tool_success',False) for x in rows if x['backend']=='mcp')}

def extraction_summary(rows):
    return {'attempted':len(rows),'http_200':sum(r['http_status']==200 for r in rows),'provider_ok':sum(r['body'].get('provider_status')=='ok' for r in rows),'provider_invalid':sum(r['body'].get('provider_status')=='invalid_output' for r in rows),'numeric_candidates':sum(len(r['body'].get('effects',[])) for r in rows),'semantic_accuracy':'not_assessed'}

def run(data,out,previous,live=True):
    data,out,previous=map(Path,(data,out,previous));db=data/'biomed.db';records=read_db(db);original=sha(db)
    old=read(previous/'benchmark_private.json');sources=read(previous/'extraction_sources_private.json');old_sources={x['pmid']:x for x in sources}
    # Compare against the same original requests rather than regenerate new detail PMIDs.
    specs={x['id']:x for x in case_specs(records)};raw={'workflow':[],'llm_replay':[],'extraction_replay':[],'live':live};p=out/'hardening_private.json'
    if live:
        with TestClient(create_app(data),raise_server_exceptions=False) as c:
            for x in old['agent']:
                spec={**specs[x['id']],'question':x['question'],'backend':x['backend']}
                if spec['kind']=='detail':spec['pmid']=x['question'].rstrip('.').split()[-1]
                for mode,key in [('auto','workflow')]+([('llm','llm_replay')] if not x.get('task_tool_success') else []):
                    r=call(c,'/api/v1/agent/run',{'question':spec['question'],'backend':spec['backend'],'execution_mode':mode});r.update(id=spec['id'],backend=spec['backend'],question=spec['question'],old_pass=x.get('task_tool_success'),task_tool_success=False,execution_path=r['body'].get('execution_path'))
                    if r['http_status']==200:
                        try:r.update(checks(spec,r['body'],records));r['task_tool_success']=r['task_tool_success'] and r['execution_path']==('deterministic_workflow' if mode=='auto' else 'llm_agent')
                        except Exception as exc:r['error_type']=type(exc).__name__
                    raw[key].append(r);write(p,raw);print(key,spec['id'],r['task_tool_success'],flush=True)
            for x in old['extraction']:
                pid=x['pmid'];src=old_sources[pid]['abstract'];r=call(c,'/api/v1/extraction/run',{'text':src});r.update(pmid=pid,old_provider_status=x['body'].get('provider_status'),old_numeric_candidates=len(x['body'].get('effects',[])));raw['extraction_replay'].append(r);write(p,raw);print('extraction_replay',pid,r['body'].get('provider_status'),flush=True)
    write(p,raw)
    return {'live':live,'database_unchanged':sha(db)==original,'workflow':summarize(raw['workflow']),'llm_failed_case_replay':summarize(raw['llm_replay']),'extraction_same_text_replay':extraction_summary(raw['extraction_replay']),'original_benchmark_sha256':sha(previous/'benchmark_private.json'),'new_gold_status':'manual_pending'}

def score_new(data,out):
    out=Path(out);data=Path(data);sources=read(out/'extraction_sources_private.json');gold=read(out/'extraction_gold_private.json');assert sources and len(gold)==len(sources) and {x['pmid'] for x in gold}=={x['pmid'] for x in sources}
    if not all(x.get('reviewed') is True for x in gold):return {'status':'manual_pending','reviewed':sum(x.get('reviewed') is True for x in gold),'planned':len(sources)}
    assert sha(data/'biomed.db')==read(out/'sampling.json')['database_sha256'],'Database changed since sampling'
    g={x['pmid']:x for x in gold};raw=[];metrics=[];det=[];facts=[]
    # Validate gold before calling model, including numeric schema and confidence interval order.
    for x in gold:effect_scores(x['effects'],x['effects'])
    gold_hash=sha(out/'extraction_gold_private.json')
    def fact_rows(rows):return [(x['field'],norm(x['value'])) for x in rows if norm(x.get('value'))]
    with TestClient(create_app(data),raise_server_exceptions=False) as c:
        for x in sources:
            r=call(c,'/api/v1/extraction/run',{'pmid':x['pmid']});r['pmid']=x['pmid'];raw.append(r);write(out/'new_predictions_private.json',raw)
            true=g[x['pmid']]['effects'];obs=r['body'].get('effects',[]);metrics.append(effect_scores(true,obs));det.append(effect_scores(true,align(Payload(facts=[],effects=[]),x['abstract'],{},'not_called')['effects']))
            facts.append(compare(fact_rows(g[x['pmid']]['facts']),fact_rows(r['body'].get('facts',[]))))
            print('new gold',x['pmid'],r['http_status'],flush=True)
    return {'status':'scored_pilot','reviewed':len(gold),'gold_sha256':gold_hash,'hybrid':{k:sum_metrics([r[k] for r in metrics]) for k in metrics[0]},'deterministic_numeric':sum_metrics([r['numeric'] for r in det]),'study_facts_exact':sum_metrics(facts),'provider':extraction_summary(raw),'scope':'local manually reviewed abstract pilot, exact normalized field matches; not external validation'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','score']);p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--previous',type=Path);p.add_argument('--no-live',action='store_true');a=p.parse_args()
    if a.command=='prepare':
        exclude={x['pmid'] for x in read(a.previous/'extraction_sources_private.json')};selected=prepare(a.data_dir/'biomed.db',a.out,exclude=exclude);meta=read(a.out/'sampling.json');meta['excluded_old_pilot_pmids']=len(exclude);write(a.out/'sampling.json',meta);print('New sample:',len(selected));raise SystemExit(0)
    r=run(a.data_dir,a.out,a.previous,not a.no_live) if a.command=='run' else score_new(a.data_dir,a.out);write(a.out/( 'hardening_metrics.json' if a.command=='run' else 'new_gold_metrics.json'),r);print(json.dumps(r,ensure_ascii=False))
