import pytest
from final_benchmark import compare,effect_scores,grade_fraction,numeric

def row(**kw):return dict(measure='HR',estimate='1.50',ci_lower='1.1',ci_upper='2',**kw)
def test_duplicate_count():
    assert compare([1,1],[1])['fn']==1
    assert compare([1],[1,1])['fp']==1

def test_empty():assert compare([],[])['f1'] is None

def test_decimal_equivalence():assert numeric(row())==numeric(dict(measure='HR',estimate='1.5',ci_lower='1.10',ci_upper='2.0'))

def test_wrong_model():
    r=effect_scores([row(model='Model 1')],[row(model='Model 2')]);assert r['numeric']['f1']==1 and r['model']['f1']==0 and r['complete_effect_row']['f1']==0

def test_missing_field():
    r=effect_scores([row(subgroup='men')],[row()]);assert r['subgroup']['fn']==1 and r['subgroup']['fp']==0

def test_bad_ci():
    with pytest.raises(AssertionError):numeric(dict(measure='HR',estimate='1.5',ci_lower='1.6',ci_upper='2'))

def test_manual_coverage():
    r=grade_fraction([{'a':'supported'},{'a':''},{'a':'unassessable'},{'a':'insufficient'}],'a','supported',{'supported','insufficient','unassessable'});assert r['coverage']==.5 and r['positive_rate_among_decided']==.5

def test_unreviewed():assert grade_fraction([{'a':''}],'a','correct',{'correct'})['positive_rate_among_decided'] is None

def test_field_attribution_numeric():
    a=row(model='Model 1');b=dict(row(model='Model 2'),estimate='1.6');r=effect_scores([a,b],[dict(a,model='Model 2'),dict(b,model='Model 1')]);assert r['numeric']['f1']==1 and r['model']['f1']==0

def test_orchestration_and_manual_score(tmp_path,monkeypatch):
    # Simulated transport tests coverage/denominators, not scientific inference.
    import json,sqlite3,csv
    from pathlib import Path
    from make_demo_data import create_demo
    import fastapi.testclient,release_api
    import final_benchmark as fb
    from extraction_rc8 import Payload
    from hybrid_rc81 import align
    data=tmp_path/'data';db=create_demo(data)
    with sqlite3.connect(db) as c:c.execute("UPDATE papers SET abstract=? WHERE pmid=?",('Synthetic cohort reported HR = 1.5 (95% CI 1.1–2.0).','900000001'))
    out=tmp_path/'eval';sample=fb.prepare(db,out);records=fb.read_db(db)
    class R:
        def __init__(self,body,status=200):self.body=body;self.status_code=status
        def json(self):return self.body
    class C:
        def __init__(self,*a,**kw):pass
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def get(self,path):return R({'info':{'version':'1.0.0-rc8.2'}} if path=='/openapi.json' else {'papers':len(records)})
        def request(self,method,path,**kw):
            if path.endswith('/retrieval/search'):
                return R({'actual_mode':kw['params']['mode'],'items':[{'pmid':'900000001'}]})
            if path.endswith('/rag/answer'):
                p='900000001';quote=records[p]['abstract'];return R({'actual_mode':'hybrid','claims':[{'text':'A synthetic example.','citation_pmids':[p],'evidence_quotes':[{'pmid':p,'quote':quote}]}],'conflicts':[],'retrieved_pmids':[p],'evidence_sources':[{'pmid':p}],'abstained':False})
            if path.endswith('/agent/run'):
                return R({'detail':'simulated failure'},503)
            p=kw['json']['pmid'];return R(align(Payload(facts=[],effects=[]),records[p]['abstract'],{},'ok'))
    monkeypatch.setattr(fastapi.testclient,'TestClient',C);monkeypatch.setattr(release_api,'create_app',lambda *a:None)
    r=fb.run(data,out,True);assert r['retrieval']['passed']==40 and r['rag']['nonempty_verified']==3 and r['agent']['tool_success']==0 and r['agent']['attempted']==10
    assert r['extraction']['provider_ok']==len(sample)
    blank=fb.score(out);assert blank['extraction_summary']['reviewed']==0 and blank['retrieval_macro']=={}
    g=fb.read(out/'extraction_gold_private.json')
    for x in g:
        x['reviewed']=True
        if x['pmid']=='900000001':x['effects']=[row()]
    fb.write(out/'extraction_gold_private.json',g)
    p=out/'retrieval_labels_private.csv';labels=fb.csv_in(p)
    for x in labels:x['grade']='2'
    fb.csv_out(p,tuple(labels[0]),labels)
    p=out/'rag_labels_private.csv';labels=fb.csv_in(p)
    for x in labels:x.update(entailment='supported',scientific_validity='correct')
    fb.csv_out(p,tuple(labels[0]),labels)
    score=fb.score(out);assert score['retrieval_coverage']['complete_queries']==5 and score['retrieval_macro']['bm25']['precision_at_k']==.2
    assert score['extraction_summary']['metrics']['numeric']['f1']==1 and score['extraction_summary']['deterministic_numeric']['f1']==1
    assert score['rag']['entailment']['positive_rate_among_decided']==1
