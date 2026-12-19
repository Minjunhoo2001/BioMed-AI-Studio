"""Local-only RAG benchmark. Independent database read, shared quote rule, human quality labels."""
import csv, json, sys, time
from pathlib import Path
import httpx
from evaluation.biomed_eval06 import read_db, rag_checks
from biomed_rag.quote_policy import POLICY, normalize_quote
QUESTIONS={
 'r1':'What evidence links oral microbiome composition with colorectal cancer?',
 'r2':'What evidence supports oral to gut microbial transmission and strain sharing?',
 'r3':'口腔微生物与结直肠癌的关联有哪些研究证据？',
}

def replay(old_report, records):
    items=[]
    if not Path(old_report).is_file(): return {'status':'missing_previous_report','items':items}
    old=json.loads(Path(old_report).read_text(encoding='utf-8'))
    for cid,case in old.get('rag',{}).items():
        for item in case.get('items',[]):
            if item.get('quote_ok') is not False: continue
            for q in item.get('quotes',[]):
                p=str(q['pmid']); raw=records.get(p,{}).get('abstract') or ''; quote=q['quote']
                old_exact=' '.join(quote.split()) in ' '.join(raw.split())
                old_casefold=' '.join(quote.split()).casefold() in ' '.join(raw.split()).casefold()
                normalized=normalize_quote(quote); strict=bool(len(normalized)>=12 and normalized in normalize_quote(raw))
                items.append(dict(case=cid,item_id=item['item_id'],pmid=p,record_present=p in records,old_evaluation_match=old_exact,old_service_rule_full_abstract=old_casefold,new_policy_match=strict,case_only_difference=old_casefold and not old_exact,original_prompt_context_available=False))
    return {'status':'checked_current_database','items':items,'note':'Full current abstract only; historical prompt snapshot unavailable.'}

def run(base, db, out, old_report):
    out=Path(out); records=read_db(db); rows=[]; cases={}
    report={'version':'1.0.0-rc4','status':'running','policy':POLICY,'database_rows':len(records),'historical_replay':replay(old_report,records),'cases':cases,'semantic_entailment':'manual_pending'}
    path=out/'rc4_rag_benchmark.json'
    def save(): path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    save()
    with httpx.Client(base_url=base,trust_env=False,timeout=httpx.Timeout(540,connect=5)) as c:
        assert c.get('/openapi.json').json()['info']['version']=='1.0.0-rc4'
        assert c.get('/ready').json()['papers']==len(records)
        for cid,q in QUESTIONS.items():
            t=time.perf_counter(); entry={'status':'error','http_status':None}; cases[cid]=entry
            try:
                r=c.post('/api/v1/rag/answer',json={'question':q,'mode':'hybrid','top_k':5,'rewrite':False}); entry['http_status']=r.status_code
                r.raise_for_status(); b=r.json(); checks=rag_checks(b,records)
                entry.update(checks); entry['actual_mode']=b.get('actual_mode'); entry['status']='passed_returned_quote_checks' if checks['n_items'] and checks['n_quote_valid']==checks['n_items'] and not checks['abstained'] else 'needs_review'
                entry['all_returned_quotes_verified']=bool(checks['n_items'] and checks['n_quote_valid']==checks['n_items'])
                (out/f'{cid}_local_response.json').write_text(json.dumps(b,ensure_ascii=False,indent=2),encoding='utf-8')
                for x in checks['items']:
                    sources=[{'pmid':p,'title':records.get(p,{}).get('title'),'abstract':records.get(p,{}).get('abstract')} for p in x['pmids']]
                    rows.append({'case':cid,'question':q,'item_id':x['item_id'],'claim':x['text'],'quotes':json.dumps(x['quotes'],ensure_ascii=False),'sources':json.dumps(sources,ensure_ascii=False),'quote_ok':x['quote_ok'],'entailment':'','scientific_validity':'','notes':''})
            except Exception as exc: entry['error_type']=type(exc).__name__
            entry['seconds']=round(time.perf_counter()-t,3); save(); print(cid,entry['status'],entry['seconds'],flush=True)
    n=sum(x.get('n_items',0) for x in cases.values()); valid=sum(x.get('n_quote_valid',0) for x in cases.values()); rejected=sum(x.get('rejected_count',0) for x in cases.values())
    report.update(status='completed',n_returned_items=n,n_verified_items=valid,returned_quote_item_rate=valid/n if n else None,n_rejected_items=rejected,returned_fraction_of_generated_items=n/(n+rejected) if n+rejected else None,n_nonempty_verified_cases=sum(x.get('all_returned_quotes_verified',False) for x in cases.values()),n_planned=len(QUESTIONS))
    with (out/'rc4_human_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['case','question','item_id','claim','quotes','sources','quote_ok','entailment','scientific_validity','notes']);w.writeheader();w.writerows(rows)
    save(); return report

if __name__=='__main__':run(*sys.argv[1:])
