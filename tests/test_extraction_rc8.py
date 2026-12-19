import hashlib
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from extraction_rc8 import *
from make_demo_data import create_demo

Q1='For all-cause mortality, crude HR = 2.31 (95% CI 1.89–2.82).'
Q2='For all-cause mortality, Model 2 adjusted for age and sex: HR = 1.85 (95% CI 1.42–2.41).'
Q3='For CVD, Model 2: HR = 1.67 (95% CI 1.21–2.30).'
Q4='For hospitalization, OR = 1.40 (95% CI 1.10–1.78).'
TEXT='This prospective cohort included 12,580 participants with type 2 diabetes. '+ ' '.join([Q1,Q2,Q3,Q4])

def row(q=Q1,**kw):
    d=dict(measure='HR',estimate='2.31',ci_lower='1.89',ci_upper='2.82',quote=q,outcome='all-cause mortality',model='crude');d.update(kw);return Effect(**d)
def check(r,source=TEXT):return effect_errors(r,source)

def test_multiple_models():
    a=row();b=row(Q2,estimate='1.85',ci_lower='1.42',ci_upper='2.41',model='Model 2',adjustment='age and sex');c=row(Q3,estimate='1.67',ci_lower='1.21',ci_upper='2.30',model='Model 2',outcome='CVD');d=row(Q4,measure='OR',estimate='1.40',ci_lower='1.10',ci_upper='1.78',model=None,outcome='hospitalization')
    r=validate(Payload(facts=[],effects=[a,b,c,d]),TEXT,{})
    assert len(r['effects'])==4 and r['review_required'] and r['semantic_accuracy']=='not_assessed'
@pytest.mark.parametrize('changes,reason',[
    ({'estimate':'2.82'},'measure_estimate_pair_not_found'),
    ({'measure':'OR'},'measure_estimate_pair_not_found'),
    ({'ci_lower':'2.00'},'explicit_95ci_pair_not_found'),
    ({'ci_lower':'3.00'},'invalid_ci_order'),
    ({'ci_upper':None},'incomplete_ci'),
    ({'model':'fully adjusted'},'model_not_in_quote'),
    ({'adjustment':'BMI'},'adjustment_not_in_quote'),
    ({'quote':Q1.lower()},'quote_not_in_source'),
    ({'quote':Q1+' '+Q2},'ambiguous_multi_estimate_quote'),
    ({'quote':' '*20},'quote_not_in_source')])
def test_invalid(changes,reason):assert reason in check(row(**changes))

def test_other_ci():
    q=Q1.replace('95%','90%');assert 'explicit_95ci_pair_not_found' in check(row(q),q)
def test_missing_ci_allowed():assert not check(row(ci_lower=None,ci_upper=None))
def test_dedup():
    r=validate(Payload(facts=[],effects=[row(),row()]),TEXT,{})
    assert len(r['effects'])==1 and r['duplicate_count']==1

def test_fact():
    q='This prospective cohort included 12,580 participants with type 2 diabetes.'
    a=Fact(field='sample_size',value='12,580',quote=q);b=Fact(field='sample_size',value='12,581',quote=q)
    r=validate(Payload(facts=[a,b],effects=[]),TEXT,{})
    assert len(r['facts'])==len(r['rejected'])==1

class Fake:
    def generate(self,text):return Payload(facts=[],effects=[row()])

def test_api(tmp_path):
    db=create_demo(tmp_path);h=hashlib.sha256(db.read_bytes()).hexdigest();app=FastAPI();register_extraction(app,db,Fake());c=TestClient(app)
    r=c.post('/api/v1/extraction/run',json={'text':TEXT});assert r.status_code==200 and len(r.json()['effects'])==1
    assert r.json()['source']['pmid'] is None and r.json()['source']['source_sha256']==hashlib.sha256(TEXT.encode()).hexdigest()
    assert c.post('/api/v1/extraction/run',json={'text':TEXT,'pmid':'1'}).status_code==422
    assert c.post('/api/v1/extraction/run',json={'pmid':'1'}).status_code==404
    r=c.post('/api/v1/extraction/run',json={'pmid':'900000001'});assert r.status_code==200 and not r.json()['effects'] and r.json()['source']['pmid']=='900000001'
    assert hashlib.sha256(db.read_bytes()).hexdigest()==h

def test_truncated(tmp_path):
    class Bad:
        def generate(self,text):raise ValueError('truncated')
    db=create_demo(tmp_path);app=FastAPI();register_extraction(app,db,Bad());assert TestClient(app).post('/api/v1/extraction/run',json={'text':TEXT}).status_code==502

def test_schema():
    with pytest.raises(ValidationError):row(estimate='nan')
    with pytest.raises(ValidationError):ExtractionRequest(text='x'*6001)


def test_or_conjunction_not_effect():
    q='Patients received 1 or 2 treatments during follow-up.'
    e=Effect(measure='OR',estimate='2',quote=q)
    assert 'measure_estimate_pair_not_found' in effect_errors(e,q)

def test_release_route(tmp_path,monkeypatch):
    from release_api import create_app
    import extraction_provider_hardened
    db=create_demo(tmp_path)
    monkeypatch.setattr(extraction_provider_hardened,'HardenedProvider',Fake)
    with TestClient(create_app(db.parent)) as c:
        r=c.post('/api/v1/extraction/run',json={'text':TEXT})
        assert r.status_code==200 and len(r.json()['effects'])==4 and r.json()['provider_status']=='ok'
