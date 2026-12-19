"""Local-only literature ingestion via NCBI E-utilities. Never write the original DB."""
import datetime as dt
import json
import os
import re
import sqlite3
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path
from typing import Literal
import httpx
from pydantic import BaseModel, Field, field_validator

BASE='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
PMID=re.compile(r'[1-9][0-9]{0,11}\Z')
MARKER='.rc5_library.json'
class PubMedError(RuntimeError): pass
class SearchInput(BaseModel):
    query: str = Field(min_length=2,max_length=1000)
    years: Literal[1,5,0]=5
    limit: int=Field(default=20,ge=1,le=500)
    sort: Literal['relevance','pub_date']='relevance'
    @field_validator('query')
    @classmethod
    def clean(cls,v):
        v=v.strip()
        if len(v)<2: raise ValueError('Query is too short')
        return v
class ImportInput(BaseModel):
    pmids:list[str]=Field(min_length=1,max_length=500)
    @field_validator('pmids')
    @classmethod
    def valid(cls,v):
        if any(not PMID.fullmatch(x) for x in v): raise ValueError('Invalid PMID')
        return list(dict.fromkeys(v))

def text(e):
    return ' '.join(''.join(e.itertext()).split()) if e is not None else ''

def parse_articles(xml):
    if len(xml)>32_000_000 or b'<!ENTITY' in xml.upper(): raise PubMedError('Unsafe or oversized XML')
    try: root=ET.fromstring(xml)
    except ET.ParseError as e: raise PubMedError('Invalid PubMed XML') from e
    if root.tag!='PubmedArticleSet' or root.find('.//ERROR') is not None: raise PubMedError('Unexpected PubMed XML')
    records={}
    for e in root.findall('PubmedArticle'):
        med=e.find('MedlineCitation'); a=e.find('MedlineCitation/Article')
        if med is None or a is None: continue
        pmid=text(med.find('PMID')); title=text(a.find('ArticleTitle'))
        if not PMID.fullmatch(pmid) or not title: continue
        parts=[]
        for section in a.findall('Abstract/AbstractText'):
            s=text(section); label=section.get('Label','').strip()
            if s: parts.append(f'{label}: {s}' if label else s)
        year=text(a.find('Journal/JournalIssue/PubDate/Year'))
        if not year:
            match=re.search(r'\b(?:18|19|20)\d{2}\b',text(a.find('Journal/JournalIssue/PubDate/MedlineDate')))
            year=match.group(0) if match else text(a.find('ArticleDate/Year'))
        doi=next((text(x) for x in e.findall('PubmedData/ArticleIdList/ArticleId') if x.get('IdType')=='doi'), '')
        if not doi: doi=next((text(x) for x in a.findall('ELocationID') if x.get('EIdType')=='doi' and x.get('ValidYN','Y')!='N'),'')
        types=[text(x) for x in a.findall('PublicationTypeList/PublicationType')]
        blocked=any(x.lower() in ('retracted publication','retraction of publication','withdrawn publication') for x in types) or bool(re.match(r'^\s*(retracted\b|retraction\b|withdrawn\b|withdrawal\b|notice of retraction\b)',title,re.I))
        records[pmid]={'pmid':pmid,'title':title,'abstract':'\n'.join(parts),'journal':text(a.find('Journal/Title')) or text(a.find('Journal/ISOAbbreviation')),'year':int(year) if re.fullmatch(r'\d{4}',year) else None,'doi':doi or None,'url':f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/','publication_types':types,'importable':not blocked,'has_abstract':bool(parts)}
    return records

class PubMedClient:
    def __init__(self,transport=None, interval=.4):
        self.transport=transport;self.interval=interval;self.lock=threading.Lock();self.last=0
    def _get(self,name,params):
        params={**params,'db':'pubmed','tool':'biomed_ai_studio'}
        email=os.environ.get('NCBI_EMAIL','').strip()
        if email: params['email']=email
        # No key needed; keep below 3 requests/sec even if one is configured.
        with self.lock:
            for attempt in range(2):
                time.sleep(max(0,self.interval-(time.monotonic()-self.last)))
                self.last=time.monotonic()
                try:
                    with httpx.Client(timeout=httpx.Timeout(25,connect=10),transport=self.transport,follow_redirects=False) as c:
                        with c.stream('GET',BASE+name+'.fcgi',params=params) as r:
                            if r.status_code==429 or 500<=r.status_code<600:
                                if attempt==0:
                                    try: delay=float(r.headers.get('Retry-After','2'))
                                    except ValueError: delay=2
                                    if delay>15: raise PubMedError('NCBI rate limited; try again later')
                                    time.sleep(max(2,delay));continue
                            r.raise_for_status()
                            chunks=bytearray()
                            for chunk in r.iter_bytes():
                                chunks.extend(chunk)
                                if len(chunks)>32_000_000: raise PubMedError('PubMed response too large')
                            return bytes(chunks)
                except httpx.HTTPError as e:
                    if attempt==0 and isinstance(e,(httpx.TimeoutException,httpx.ConnectError)): continue
                    raise PubMedError('PubMed request failed: '+type(e).__name__) from e
        raise PubMedError('PubMed temporarily unavailable')
    def fetch(self,ids):
        if any(not PMID.fullmatch(x) for x in ids):raise PubMedError('Invalid PMID')
        out={}
        for start in range(0,len(ids),100):
            batch=ids[start:start+100]; data=self._get('efetch',{'id':','.join(batch),'retmode':'xml'})
            parsed=parse_articles(data)
            out.update({k:v for k,v in parsed.items() if k in batch})
        return out
    def search(self,req):
        params={'term':req.query,'retmode':'json','retmax':req.limit,'sort':req.sort}
        if req.years:
            today=dt.date.today();params.update(datetype='pdat',mindate=str(today.year-req.years+1)+'/01/01',maxdate=today.strftime('%Y/%m/%d'))
        try:
            obj=json.loads(self._get('esearch',params))['esearchresult']
            ids=list(dict.fromkeys(obj['idlist']));count=int(obj['count'])
            if obj.get('errorlist') or any(not isinstance(x,str) or not PMID.fullmatch(x) for x in ids) or len(ids)>req.limit or count<0: raise ValueError('Invalid or ambiguous search result')
        except (ValueError,KeyError,TypeError) as e: raise PubMedError('PubMed search response invalid; check query') from e
        found=self.fetch(ids)
        return {'query':req.query,'query_translation':obj.get('querytranslation',''),'count':count,'limit':req.limit,'items':[found[x] for x in ids if x in found],'missing_pmids':[x for x in ids if x not in found],'date_filter':{k:params[k] for k in ('mindate','maxdate') if k in params},'source':'NCBI PubMed','sort':req.sort}

def read_only(db):
    return sqlite3.connect(Path(db).resolve().as_uri()+'?mode=ro',uri=True,timeout=10)
def snapshot(source,target):
    source=Path(source).resolve();target=Path(target).resolve()
    if source==target or not source.is_file() or target.exists(): raise ValueError('Snapshot must use a new target')
    target.parent.mkdir(parents=True,exist_ok=True)
    with closing(read_only(source)) as a, closing(sqlite3.connect(target)) as b: a.backup(b)
    (target.parent/MARKER).write_text(json.dumps({'database':str(target),'source':str(source),'purpose':'rc5_writable_copy'}),encoding='utf-8')
    return target

def writable(db):
    try:
        db=Path(db).resolve();m=json.loads((db.parent/MARKER).read_text(encoding='utf-8'))
        return Path(m['database']).resolve()==db and Path(m['source']).resolve()!=db and m['purpose']=='rc5_writable_copy' and db.is_file()
    except (OSError,ValueError,KeyError,TypeError):return False

def existing_ids(db,ids):
    if not ids:return set()
    with closing(read_only(db)) as c:
        return {str(row[0]) for row in c.execute('SELECT pmid FROM papers WHERE pmid IN ('+','.join('?' for _ in ids)+')',ids)}

def import_records(db,ids,records):
    if not writable(db): raise PermissionError('Use the RC5 working copy, not the original database')
    missing=[x for x in ids if x not in records]
    if missing: raise PubMedError('Some selected records could not be fetched; nothing imported')
    blocked=[x for x in ids if not records[x]['importable']]
    columns=('pmid','title','abstract','journal','year','doi','url','updated_at')
    inserted=[];duplicates=[]
    with closing(sqlite3.connect(Path(db).resolve().as_uri()+'?mode=rw',uri=True,timeout=10)) as c:
        c.execute('PRAGMA foreign_keys=ON')
        with c:
            c.execute('BEGIN IMMEDIATE')
            before=c.execute('SELECT COUNT(*) FROM papers').fetchone()[0]
            for pid in ids:
                if pid in blocked:continue
                r=records[pid]
                if r['pmid']!=pid or not PMID.fullmatch(pid) or not r['title'].strip():raise PubMedError('Invalid article identity')
                values=tuple(r[k] for k in columns[:-1])+(dt.datetime.now(dt.timezone.utc).isoformat(),)
                cur=c.execute('INSERT INTO papers('+','.join(columns)+') VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(pmid) DO NOTHING',values)
                (inserted if cur.rowcount else duplicates).append(pid)
            after=c.execute('SELECT COUNT(*) FROM papers').fetchone()[0]
            if after-before!=len(inserted):raise RuntimeError('Unexpected row count change')
    return {'before':before,'after':after,'inserted':inserted,'duplicates':duplicates,'blocked':blocked,'missing':[]}

def register_pubmed(app,db,client=None):
    from fastapi import HTTPException
    client=client or PubMedClient()
    @app.get('/api/v1/pubmed/status',tags=['PubMed'])
    def status():return {'writable_copy':writable(db),'source':'NCBI PubMed','max_results':500}
    @app.post('/api/v1/pubmed/search',tags=['PubMed'])
    def search(req:SearchInput):
        try:
            result=client.search(req); ids=existing_ids(db,[x['pmid'] for x in result['items']])
            for r in result['items']:r['in_library']=r['pmid'] in ids
            return result
        except PubMedError as e:raise HTTPException(502,str(e)) from e
    @app.post('/api/v1/pubmed/import',tags=['PubMed'])
    def ingest(req:ImportInput):
        if not writable(db):raise HTTPException(403,'Import requires a separate RC5 writable copy')
        try:
            records=client.fetch(req.pmids)
            engine=app.state.retrieval
            with engine.lock:
                result=import_records(db,req.pmids,records)
                if result['inserted']:
                    # All services hold this same object; reload lazily, never serve an old cached corpus.
                    engine.df=engine.bm25=engine.dense=None
                    engine.metadata={};engine.eligible=None;engine.index_state='invalidated_after_import'
            result['index_status']='lazy_incremental_update' if result['inserted'] else 'unchanged'
            return result
        except PubMedError as e:raise HTTPException(502,str(e)) from e
        except (sqlite3.Error,RuntimeError) as e:raise HTTPException(503,'Import transaction failed or library unavailable') from e
