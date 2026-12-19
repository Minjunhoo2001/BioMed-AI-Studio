from decimal import Decimal
from collections import Counter
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from extraction_rc8 import Payload,Effect,Fact
from hybrid_rc81 import parse_numeric,align,register_extraction
from make_demo_data import create_demo

Q1='For all-cause mortality, crude HR = 2.31 (95% CI 1.89–2.82).'
Q2='For all-cause mortality, Model 2 adjusted for age and sex: HR = 1.85 (95% CI 1.42–2.41).'
Q3='For CVD, Model 2: HR = 1.67 (95% CI 1.21–2.30).'
Q4='For hospitalization, OR = 1.40 (95% CI 1.10–1.78).'
TEXT='This prospective cohort included 12,580 participants with type 2 diabetes. '+' '.join([Q1,Q2,Q3,Q4])
def payload(*effects):return Payload(facts=[],effects=list(effects))
def row(q=Q2,**kw):
    d=dict(measure='HR',estimate='1.85',quote=q,model='Model 2',outcome='all-cause mortality',adjustment='age and sex');d.update(kw);return Effect(**d)
def numbers(t):return [(r['measure'],r['estimate'],r['ci_lower'],r['ci_upper']) for r in parse_numeric(t)[1]]
def test_original_fixture_without_llm():
    assert numbers(TEXT)==[('HR','2.31','1.89','2.82'),('HR','1.85','1.42','2.41'),('HR','1.67','1.21','2.30'),('OR','1.40','1.10','1.78')]
def test_recover_reported_ci():
    r=align(payload(row()),TEXT,{})
    e=r['effects'][1];assert (e['ci_lower'],e['ci_upper'],e['model'])==('1.42','2.41','Model 2') and 'ci_recovered_from_source' in r['llm_audit'][0]['reasons']
def test_bad_metadata_isolated():
    r=align(payload(row(adjustment='BMI')),TEXT,{})['effects'][1];assert r['adjustment'] is None and r['model']=='Model 2' and 'adjustment_unverified' in r['warnings']
def test_crosswired_ci_rejected_not_replaced():
    r=align(payload(row(ci_lower='1.89',ci_upper='2.82')),TEXT,{})
    assert r['rejected'][0]['reasons']==['ci_mismatch'] and r['effects'][1]['model'] is None and r['effects'][1]['ci_lower']=='1.42'
def test_hallucinated_quote():
    r=align(payload(row(q=Q2.replace('age','BMI'))),TEXT,{})
    assert r['rejected'][0]['reasons']==['quote_not_in_source'] and r['effects'][1]['adjustment'] is None
def test_multiple_estimates_quote():
    r=align(payload(row(q=Q1+' '+Q2)),TEXT,{})
    assert r['rejected'][0]['reasons']==['no_unique_numeric_anchor']
def test_same_sentence_two_estimates():
    q='Men HR = 1.2 (95% CI 1.0–1.4) and women HR = 1.8 (95% CI 1.5–2.1).'
    r=align(payload(row(q='Men HR = 1.2 (95% CI 1.0–1.4)',estimate='1.2',model=None,outcome=None,adjustment=None,subgroup='Men')),q,{})
    assert len(r['effects'])==2 and all(e['subgroup'] is None for e in r['effects'])
def test_identical_occurrences_not_collapsed():
    r=align(payload(row()),Q2+' '+Q2,{})
    assert len(r['effects'])==2 and r['rejected'][0]['reasons']==['ambiguous_quote_occurrence']
def test_model_conflict():
    r=align(payload(row(model='Model 2'),row(model='2')),TEXT,{})['effects'][1]
    assert r['model'] is None and 'model_conflicting' in r['warnings']
@pytest.mark.parametrize('text,expected',[
 ('Adjusted hazard ratio was 1.3 (95% confidence interval: 1.1 to 1.5).',[('HR','1.3','1.1','1.5')]),
 ('RR: 0.82, 95% CI [0.70, 0.96].',[('RR','0.82','0.70','0.96')]),
 ('OR = 1.2 (90% CI 1.1–1.3).',[('OR','1.2',None,None)]),
 ('HR = 1.2. The next model has 95% CI 1.1–1.3.',[('HR','1.2',None,None)]),
 ('HR = 1.2; unrelated 95% CI 1.1–1.3.',[('HR','1.2',None,None)]),
 ('Patients received 1 or 2 treatments; select A OR 2.',[]),
 ('HR = 1.2–1.5; RR = 2e-3; OR = 25%.',[]),
 ('HR = 1.2 (95% CI 1.3–1.5).',[]),
 ('HR = 0 (95% CI 0–1.2).',[]),
 ('HR = 1.2 (95% CI 1.0–1.4), OR = 1.5 (95% CI 1.1–2.1).',[('HR','1.2','1.0','1.4'),('OR','1.5','1.1','2.1')]),
 ('RR = 0.8 (95% CI 0.7−0.9).',[('RR','0.8','0.7','0.9')]),
 ('No numerical effect estimates were reported.',[]),
])
def test_patterns(text,expected):assert numbers(text)==expected

def test_numeric_source_offsets():
    source='  HR = 1.2\n (95% CI 1.1–1.3).';s,rows,_=parse_numeric(source);r=rows[0]
    assert s[r['normalized_start']:r['normalized_end']]==r['numeric_quote']
def test_raw_audit():
    r=align(payload(row(adjustment='wrong')),TEXT,{})
    assert r['llm_audit'][0]['candidate']['adjustment']=='wrong' and r['effects'][1]['review_status']=='pending'
def test_provider_failure_fallback(tmp_path):
    class Bad:
        def generate(self,t):raise ValueError('bad')
    app=FastAPI();register_extraction(app,create_demo(tmp_path),Bad());r=TestClient(app).post('/api/v1/extraction/run',json={'text':TEXT})
    assert r.status_code==200 and r.json()['provider_status']=='invalid_output' and len(r.json()['effects'])==4 and not r.json()['facts']
def test_no_fake_semantics():
    r=align(payload(),TEXT,{})
    assert all(e['model'] is None and e['outcome'] is None for e in r['effects']) and r['semantic_accuracy']=='not_assessed'
