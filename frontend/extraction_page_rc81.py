import csv,io,json
import streamlit as st
from client import APIError


def safe_cell(v):
    if v is None:return ''
    s=str(v)
    return "'"+s if s.lstrip().startswith(('=','+','-','@')) or s.startswith(('\t','\r','\n')) else s

def export_csv(rows):
    fields=['source_type','pmid','source_sha256','item_id','field','value','measure','estimate','ci_lower','ci_upper','outcome','exposure','comparison','model','subgroup','adjustment','quote','numeric_quote','normalized_start','normalized_end','numeric_origin','warnings','review_status']
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=fields,extrasaction='ignore');w.writeheader()
    for row in rows:w.writerow({k:safe_cell(v) for k,v in row.items()})
    return '\ufeff'+buf.getvalue()

def render(api):
    st.title('科研数据提取')
    st.caption('单篇文献摘要或用户粘贴原文 · 提取候选结果 · 不自动合并效应量')
    st.info('原文和数值匹配不代表归属、模型、因果解释或提取完整性正确。所有候选结果均需人工审核；综述中的结果可能来自其他研究。')
    kind=st.radio('证据来源',['本地 PMID','粘贴原文'],horizontal=True,key='extract_kind')
    with st.form('extract_form'):
        value=st.text_input('本地 PMID',max_chars=12) if kind=='本地 PMID' else st.text_area('单篇研究原文（最多 6000 字符）',max_chars=6000,height=220)
        go=st.form_submit_button('提取候选数据',type='primary')
    if go:
        st.session_state.pop('extract_result',None);st.session_state['extract_review']={}
        try:
            with st.spinner('本地模型正在提取…'):
                st.session_state['extract_result']=api.extract(pmid=value.strip() if kind=='本地 PMID' else None,text=value if kind!='本地 PMID' else None)
                st.session_state['extract_run']=st.session_state.get('extract_run',0)+1
        except APIError as exc:st.error(str(exc))
    result=st.session_state.get('extract_result')
    if not result:return
    source=result['source'];st.caption('结果来源：'+str(source.get('pmid') or '用户原文')+' · '+str(source.get('title') or '')+' · SHA256 '+source['source_sha256'][:12])
    a,b,c=st.columns(3);a.metric('研究特征候选',len(result['facts']));b.metric('效应值候选',len(result['effects']));c.metric('被拒绝',len(result['rejected']))
    if result.get('provider_status') != 'ok':
        st.warning('语言模型不可用或输出无效；以下只保留确定性数值候选，不代表语义提取成功。')
    with st.expander('LLM 候选审计（含未验证字段）'):
        st.json(result.get('llm_audit',[]))
    if result['rejected']:
        with st.expander('拒绝原因'):st.json(result['rejected'])
    st.caption('未提取字段视为未知，不代表原研究没有报告。CI 为空不绘图。')
    reviewed=[]
    for label,rows in [('研究特征',result['facts']),('效应值（按模型和结局分别保存）',result['effects'])]:
        st.subheader(label)
        if not rows:st.write('无通过规则检查的候选。')
        for r in rows:
            with st.container(border=True):
                st.text(f"{r['item_id']} · "+(f"{r['field']}: {r['value']}" if 'field' in r else f"{r['measure']} = {r['estimate']} · 95% CI {r.get('ci_lower') or '未知'} – {r.get('ci_upper') or '未知'}"))
                if 'measure' in r:
                    if r.get('warnings'):st.warning('；'.join(r['warnings']))
                    st.caption('数值证据：'+str(r.get('numeric_quote','')))
                    st.json({k:r.get(k) for k in ('exposure','outcome','comparison','model','subgroup','adjustment')})
                st.caption('原文');st.text(r['quote'])
                review=st.selectbox('人工审核',['pending','accepted','rejected'],key=f"ex_{st.session_state['extract_run']}_{r['item_id']}")
                reviewed.append({**r,'review_status':review,'source_type':source['type'],'pmid':source.get('pmid'),'source_sha256':source['source_sha256']})
    st.subheader('效应值与置信区间（仅已人工接受）')
    for measure in ('HR','OR','RR'):
        points=[{'row':r['item_id']+' '+(r.get('outcome') or '未知结局')+' / '+(r.get('model') or '未知模型'),'estimate':float(r['estimate']),'lo':float(r['ci_lower']),'hi':float(r['ci_upper'])} for r in reviewed if r.get('measure')==measure and r['review_status']=='accepted' and r.get('ci_lower') and r.get('ci_upper')]
        if not points:continue
        st.caption(measure+' · 对数轴 · 不合并效应量')
        st.vega_lite_chart(points,{'layer':[{'mark':'rule','encoding':{'x':{'field':'lo','type':'quantitative','scale':{'type':'log'},'title':measure},'x2':{'field':'hi'},'y':{'field':'row','type':'nominal','title':None}}},{'mark':{'type':'point','filled':True},'encoding':{'x':{'field':'estimate','type':'quantitative','scale':{'type':'log'}},'y':{'field':'row','type':'nominal'}}}]},use_container_width=True)
    st.download_button('导出所有候选 CSV（含审核状态）',export_csv(reviewed),'extraction_candidates.csv','text/csv')
    st.download_button('导出审核结果 JSON',json.dumps({**result,'reviewed_rows':reviewed},ensure_ascii=False,indent=2),'extraction_review.json','application/json')
