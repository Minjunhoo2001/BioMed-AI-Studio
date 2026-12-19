"""RC8.1: deterministic adjacent numeric parsing, optional aligned LLM fields.
Offsets index the NFC/whitespace-normalized source, not original bytes.
All rows are candidates, never scientific or study-attribution certification.
"""
import re, json, sqlite3, hashlib
from decimal import Decimal
from contextlib import closing
import httpx
from fastapi import HTTPException
import extraction_rc8 as legacy

N = r'\d+(?:\.\d+)?'
END = r'(?![\w%]|[.,]\d|[.][eE]|[×*/])'
TYPE = r'(?P<measure>\b(?:HR|OR|RR|(?i:hazard ratio|odds ratio|risk ratio|relative risk))\b)'
POINT = re.compile(TYPE+r'\s*(?P<connector>[:=]|(?i:of|was)\b|(?i:for (?:(?!\b(?:and|or|versus|vs|hazard ratio|odds ratio|risk ratio|relative risk|HR|OR|RR)\b)[A-Za-z -]){2,100}? of)\b)?\s*(?P<estimate>'+N+r')'+END)
CI = re.compile(r'\s*[,]?\s*[\[(]?\s*95\s*%\s*(?:CI|confidence interval)\s*[:=]?\s*[\[(]?\s*(?P<lo>'+N+r')\s*(?:[-–—−,]|\bto\b)\s*(?P<hi>'+N+r')'+END+r'\s*[\])]?',re.I)
BOUND = re.compile(r'(?<=[.!?])\s+|;\s*')
FIELDS=('outcome','exposure','comparison','model','subgroup','adjustment')

def measure(s):
    return {'hazard ratio':'HR','odds ratio':'OR','risk ratio':'RR','relative risk':'RR'}.get(s.lower(),s)

def parse_numeric(source):
    s=legacy.norm(source); found=[]; rejected=[]
    # Point and CI must be contiguous apart from permitted punctuation/whitespace.
    for m in POINT.finditer(s):
        ci=CI.match(s,m.end()); typ=measure(m['measure'])
        # Avoid ordinary uppercase OR (Boolean operator), bare counts and ambiguous bare abbreviations.
        if not m['connector'] and ci is None:continue
        connector=m['connector'] or ''
        if connector.lower().startswith('for '):
            if ci is None or m['measure'] in ('HR','OR','RR') or re.search(r'\b(?:and|or|versus|vs|hazard ratio|odds ratio|risk ratio|relative risk)\b',connector,re.I):continue
        end=ci.end() if ci else m.end(); v=Decimal(m['estimate']); lo=Decimal(ci['lo']) if ci else None; hi=Decimal(ci['hi']) if ci else None
        # Do not turn an explicit inequality, range or scientific notation into a point estimate.
        tail=s[m.end():]
        if not ci and re.match(r'\s*(?:[-–—−]\s*\d|[eE][+-]?\d|%|×|/|\*)',tail):continue
        row={'measure':typ,'estimate':m['estimate'],'ci_lower':ci['lo'] if ci else None,'ci_upper':ci['hi'] if ci else None,'numeric_quote':s[m.start():end],'normalized_start':m.start(),'normalized_end':end}
        if v<=0 or (ci and not (0<lo<=v<=hi and lo<hi)):
            rejected.append({'kind':'numeric','reasons':['invalid_numeric_order'],'candidate':row});continue
        found.append(row)
    # Retain sentence context only when it contains exactly one recognized estimate.
    spans=[(x.start(),x.end()) for x in BOUND.finditer(s)]
    for row in found:
        a,b=row['normalized_start'],row['normalized_end']
        left=max([0]+[j for i,j in spans if j<=a]);right=min([len(s)]+[i for i,j in spans if i>=b])
        peers=[r for r in found if left<=r['normalized_start']<right]
        # Include invalid/unsupported syntactically explicit other point anchors in ambiguity check.
        anchors=list(POINT.finditer(s,left,right))
        safe=len(peers)==1 and len(anchors)==1 and right-left<=1600
        row.update(context_start=left if safe else a,context_end=right if safe else b,context_safe=safe)
        row['quote']=s[row['context_start']:row['context_end']].strip()
        row['warnings']=[] if row['ci_lower'] is not None else ['no_supported_adjacent_95ci; check original']
    return s,found,rejected

def align(payload,source,metadata,provider_status='ok'):
    s,rows,rejected=parse_numeric(source); facts=[]; audit=[]; seen=set(); dup=0
    for i,f in enumerate(payload.facts,1):
        raw=f.model_dump();q=legacy.norm(f.quote)
        if not legacy.match_quote(q,s) or not legacy.norm(f.value) or legacy.norm(f.value) not in q:
            rejected.append({'kind':'fact','item_id':f'fact_{i}','reasons':['fact_value_or_quote_not_in_source'],'candidate':raw});continue
        key=json.dumps(raw,sort_keys=True)
        if key in seen:dup+=1;continue
        seen.add(key);facts.append({**raw,'item_id':f'fact_{i}','review_status':'pending'})
    for r in rows:r.update({k:None for k in FIELDS});r['field_evidence']={};r['conflicting_fields']=[]
    for i,e in enumerate(payload.effects,1):
        raw=e.model_dump();q=legacy.norm(e.quote);rec={'item_id':f'llm_effect_{i}','candidate':raw,'status':'rejected','reasons':[]}
        # Unique normalized quote location and exactly one numeric anchor inside quote.
        start=s.find(q) if q else -1
        if len(q)<12 or start<0:rec['reasons'].append('quote_not_in_source')
        elif s.find(q,start+1)>=0:rec['reasons'].append('ambiguous_quote_occurrence')
        else:
            end=start+len(q); targets=[r for r in rows if start<=r['normalized_start'] and r['normalized_end']<=end]
            if len(targets)!=1 or len(list(POINT.finditer(s,start,end)))!=1:rec['reasons'].append('no_unique_numeric_anchor')
            else:
                r=targets[0]
                if e.measure!=r['measure'] or Decimal(e.estimate)!=Decimal(r['estimate']):rec['reasons'].append('point_mismatch')
                elif any(val is not None and (r[k] is None or Decimal(val)!=Decimal(r[k])) for k,val in [('ci_lower',e.ci_lower),('ci_upper',e.ci_upper)]):rec['reasons'].append('ci_mismatch')
                else:
                    rec['status']='aligned';rec['normalized_start']=r['normalized_start']
                    if r['ci_lower'] is not None and (e.ci_lower is None or e.ci_upper is None):rec['reasons'].append('ci_recovered_from_source')
                    for k in FIELDS:
                        val=getattr(e,k);v=legacy.norm(val) if val else ''
                        if val is None:continue
                        # No attachment from cross-sentence or multi-estimate context.
                        if not r['context_safe'] or not (r['context_start']<=start and end<=r['context_end']) or not v or v not in q or v not in r['quote']:
                            rec['reasons'].append(k+'_unverified');r['warnings'].append(k+'_unverified');continue
                        if k in r['conflicting_fields']:continue
                        if r[k] is not None and r[k]!=val:
                            r[k]=None;r['field_evidence'].pop(k,None);r['conflicting_fields'].append(k);r['warnings'].append(k+'_conflicting');rec['reasons'].append(k+'_conflicting');continue
                        r[k]=val;r['field_evidence'][k]=q
        if rec['status']=='rejected':rejected.append({'kind':'effect','item_id':rec['item_id'],'reasons':rec['reasons'],'candidate':raw})
        audit.append(rec)
    for i,r in enumerate(rows,1):
        r.update(item_id=f'effect_{i}',review_status='pending',numeric_origin='deterministic_adjacent_pattern');r['warnings']=sorted(set(r['warnings']))
    return {'status':'candidates_returned' if facts or rows else 'no_valid_candidates','source':metadata,'facts':facts,'effects':rows,'rejected':rejected,'duplicate_count':dup,'generated_facts':len(payload.facts),'generated_effects':len(payload.effects),'llm_audit':audit,'provider_status':provider_status,'review_required':True,'semantic_accuracy':'not_assessed','completeness':'not_assessed','validation_scope':'explicit adjacent numeric pattern and source alignment; semantic attribution and completeness require review'}

def extract(db,req,provider):
    if req.pmid:
        with closing(legacy.read_only(db)) as c:row=c.execute('SELECT title,abstract FROM papers WHERE CAST(pmid AS TEXT)=?',(req.pmid,)).fetchone()
        if not row:raise HTTPException(404,'PMID not in local library')
        text=row[1] or '';meta={'type':'local_abstract','pmid':req.pmid,'title':row[0]}
    else:text=req.text;meta={'type':'user_text','pmid':None,'title':None}
    if not 20<=len(text.strip()) or len(text)>legacy.MAX_TEXT:raise HTTPException(422,'Source missing or exceeds extraction limit; supply one shorter section')
    meta.update(source_sha256=hashlib.sha256(text.encode()).hexdigest(),source_chars=len(text),offset_basis='NFC_whitespace_normalized')
    status='ok'
    try:payload=legacy.Payload.model_validate(provider.generate(text))
    except httpx.TimeoutException:status='timeout';payload=legacy.Payload(facts=[],effects=[])
    except httpx.HTTPError:status='unavailable';payload=legacy.Payload(facts=[],effects=[])
    except (ValueError,KeyError,TypeError,AttributeError):status='invalid_output';payload=legacy.Payload(facts=[],effects=[])
    result=align(payload,text,meta,status)
    result['provider_events']=list(getattr(provider,'events',[]))
    return result

def register_extraction(app,db,provider=None):
    @app.post('/api/v1/extraction/run',tags=['Extraction'])
    def run(req:legacy.ExtractionRequest):
        from extraction_provider_hardened import HardenedProvider
        try:return extract(db,req,provider or HardenedProvider())
        except sqlite3.Error as exc:raise HTTPException(503,'Library unavailable') from exc
