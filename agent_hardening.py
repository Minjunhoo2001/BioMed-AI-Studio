"""Narrow explicit workflows, with open-ended requests delegated to the LLM.
No PMID guess, no backend substitution, no model-generated result rendering for workflows.
"""
import re,time,json

def clean_draft(content):
    s=str(content or '').strip()
    if '</think>' in s:s=s.rsplit('</think>',1)[1].strip()
    if '<think>' in s or re.match(r'(?i)^(okay[, ]|wait[, ]|let me (?:think|process|check|figure)|i (?:need|should|must) to)',s):return ''
    # Do not show the leading portion of a potentially incomplete response.
    return s if len(s)<=4000 else ''

def plan(question):
    q=question.strip().rstrip('.。？！?').strip()
    if re.fullmatch(r'(?i)(?:how many papers are in the local literature database(?:\?\s*use the count tool)?|count (?:all )?(?:local )?papers|count (?:all )?papers in the local (?:literature )?database)',q) or re.fullmatch(r'请?(?:使用计数工具)?(?:统计|查询)(?:本地文献数据库中的全部文献数量|本地文献总数|本地文献数量|本地数据库文献数量)',q):
        return [('count_papers',{})]
    m=re.fullmatch(r'(?i)(?:get|retrieve|show) (?:the )?paper details for PMID\s*[:=]?\s*(\d{1,12})',q)
    if not m:m=re.fullmatch(r'(?:请)?(?:获取|查看|查询)\s*PMID\s*[:：]?\s*(\d{1,12})\s*(?:的)?文献详情',q)
    if m:return [('get_paper_details',{'pmid':m[1]})]
    m=re.fullmatch(r'(?i)search (.{2,250}),\s*then (?:get|retrieve) (?:the )?details of the first returned PMID',q)
    if m and not re.search(r'[;?!]|\b(?:then|summarize|compare|explain)\b',m[1],re.I):
        return [('search_literature',{'query':m[1].strip(),'top_k':1,'mode':'hybrid'}),('get_paper_details',None)]
    m=re.fullmatch(r'(?i)search (?:local literature|the local database) for (.{2,250})\.\s*return (?:the )?search results only,\s*top ([1-5])(?:,\s*(bm25|dense|hybrid|rerank) mode)?',q)
    if m and not re.search(r'[;?!]|\b(?:then|summarize|compare|explain)\b',m[1],re.I):return [('search_literature',{'query':m[1].strip(),'top_k':int(m[2]),'mode':(m[3] or 'hybrid').lower()})]
    return None

def valid_result(name,args,result,source,backend):
    if not isinstance(result,dict) or 'error' in result:raise ValueError('Invalid tool result')
    if name=='count_papers':
        if source!=('mcp' if backend=='mcp' else 'legacy_direct') or type(result.get('paper_count')) is not int or result['paper_count']<0:raise ValueError('Invalid count')
    elif name=='get_paper_details':
        if source!=('mcp' if backend=='mcp' else 'legacy_direct') or result.get('found') is not True or str(result.get('pmid'))!=args['pmid'] or not result.get('title'):raise ValueError('Paper not found or mismatched')
    elif name=='search_literature':
        rows=result.get('items');ids=[str(x.get('pmid')) for x in rows] if isinstance(rows,list) else []
        if source!='retrieval_service' or result.get('actual_mode')!=args['mode'] or not 0<len(ids)<=args['top_k'] or len(set(ids))!=len(ids) or any(not re.fullmatch(r'\d{1,12}',p) for p in ids):raise ValueError('Search empty, degraded, or invalid')

def render(name,result):
    if name=='count_papers':return f"Local literature count / 本地文献总数: {result['paper_count']}"
    if name=='get_paper_details':return '\n'.join(f'{k}: {result[k]}' for k in ('pmid','title','journal','year','doi','url','abstract') if result.get(k)) + ('\n[Abstract truncated]' if result.get('abstract_truncated') else '')
    return '\n\n'.join(f"{i}. PMID {x['pmid']}: {x.get('title','')}\n{x.get('journal','')} {x.get('year','')}\n{x.get('url','')}" for i,x in enumerate(result['items'],1))

def run_workflow(request,registry,steps):
    t=time.perf_counter();trace=[];last=None;answer='';status='completed'
    for i,(name,args) in enumerate(steps,1):
        if args is None:args={'pmid':str(last['items'][0]['pmid'])}
        start=time.perf_counter();source=None;res={};ok=False
        try:
            res,source=registry.execute(name,args,request.backend);valid_result(name,args,res,source,request.backend);ok=True;last=res;answer=render(name,res)
        except Exception as e:
            res={'error_type':type(e).__name__,'message':'Tool failed or result did not meet workflow contract'};status='partial' if trace else 'no_successful_tool';answer='任务未完成，请检查工具执行记录。'
        trace.append(dict(round=i,tool=name,arguments=args,source=source,result=res,success=ok,seconds=round(time.perf_counter()-start,3)))
        if not ok:break
    return dict(question=request.question,backend=request.backend,model=None,execution_path='deterministic_workflow',status=status,answer_draft=answer,answer_verification='tool_result_rendered' if status=='completed' else 'not_assessed',research_result=None,tool_calls=len(trace),trace=trace,model_events=[],elapsed_seconds=round(time.perf_counter()-t,3))
