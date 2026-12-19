import json
import streamlit as st
from client import StudioClient, APIError, MODES, pubmed_url, rag_notice
from workspace_rc7 import PAGES, home, library, evaluation

from theme import apply_theme, brand

st.set_page_config(page_title='BioMed AI Studio', page_icon='🧬', layout='wide', initial_sidebar_state='expanded')
apply_theme()
api = StudioClient()
import os
if os.environ.get('BIOMED_DEMO_MODE') == '1':
    st.warning('Synthetic demo data / 虚构教学文献：PMID 和研究陈述均不可作为真实科研证据。')

brand()
page = st.sidebar.radio('工作区', PAGES, key='workspace_page', label_visibility='collapsed')
st.sidebar.divider()
st.sidebar.caption('本地工作空间 · PubMed 文献库')
st.sidebar.caption('语言模型：Ollama Qwen3-4B')
st.sidebar.caption('科研辅助工具，非临床诊疗系统。')
st.sidebar.caption('引用匹配 ≠ 科学结论已证实。')


def run(slot, func, *args):
    # A form submit is the only trigger. No inference on navigation/rerun.
    st.session_state.pop(slot, None)
    try:
        with st.spinner('正在请求本地服务…'):
            st.session_state[slot] = func(*args)
    except APIError as exc:
        st.error(str(exc))


def link(pmid):
    url = pubmed_url(pmid)
    if os.environ.get('BIOMED_DEMO_MODE') == '1':
        st.text(f'虚构 PMID: {pmid}'); return
    if url: st.markdown(f'[PMID {pmid} · PubMed]({url})')
    else: st.text(f'PMID: {pmid}')


def warnings(data):
    for message in data.get('warnings', []): st.warning(str(message))


def download(data, key):
    st.download_button('导出本次结果 JSON', json.dumps(data,ensure_ascii=False,indent=2),
                       file_name=f'{key}.json', mime='application/json', key=f'download_{key}')


def render_rag(data, key):
    level, msg = rag_notice(data)
    getattr(st,level)(msg)
    c1,c2,c3 = st.columns(3)
    c1.metric('上下文文献', data.get('evidence_count',0))
    c2.metric('返回论述', len(data['claims']))
    c3.metric('后端耗时', f"{data.get('latency_ms',0)/1000:.1f} s")
    st.caption(f"模型：{data.get('model','未知')} | 检索：{data.get('actual_mode','未知')}")
    st.caption('模型论述的语义蕴含：' + str(data.get('claim_entailment_status','not_assessed')))
    warnings(data)
    # Keep each claim next to its own quotes. Show retrieved context separately.
    answer, sources = st.columns([1.45, 1], gap="large")
    with answer:
        st.subheader('回答与引文')
        if data['abstained']:
            st.info('未返回通过规则检查的论述。')
        elif not data['claims']:
            st.info('本次未返回论述。')
        else:
            for claim in data['claims']:
                with st.container(border=True):
                    st.caption('模型论述（需人工核查） · ' + str(claim.get('claim_id','')))
                    st.text(str(claim.get('text','')))
                    for quote in claim.get('evidence_quotes', []):
                        link(quote.get('pmid',''))
                        st.text(str(quote.get('quote','')))
        if not data['abstained']:
            for conflict in data.get('conflicts', []):
                with st.container(border=True):
                    st.caption('模型报告的可能冲突（未验证语义）')
                    st.text(str(conflict.get('topic','')))
                    st.text(str(conflict.get('description','')))
                    for quote in conflict.get('evidence_quotes', []):
                        link(quote.get('pmid',''))
                        st.text(str(quote.get('quote','')))
    with sources:
        st.subheader('证据来源')
        st.caption('本次检索上下文；不代表所有文献均支持回答。')
        if not data.get('evidence_sources'):
            st.info('本次未提供来源元数据。')
        for paper in data.get('evidence_sources', []):
            with st.container(border=True):
                st.text(str(paper.get('title','')))
                link(paper.get('pmid',''))
                st.caption(f"{paper.get('journal') or '期刊未知'} · {paper.get('year') or '年份未知'} · 摘要截断：{paper.get('abstract_truncated',False)}")
    if data.get('rejected_outputs'):
        with st.expander('已拦截的输出'):
            st.json(data['rejected_outputs'])
    st.caption('仅展示本次检索的摘要证据；并非系统综述或全文质量评价。原始 JSON 含未独立校验的模型字段。')
    download(data,key)


if page == '科研工作台':
    home(api)
elif page == '个人文献库':
    library(api)
elif page == '评估中心':
    evaluation()
elif page == '文献检索':
    st.title('文献检索')
    st.caption('DISCOVER · 关键词、语义检索与混合排序')
    with st.form('search_form'):
        q=st.text_input('研究主题 / 检索式', value='oral microbiome colorectal cancer', max_chars=300)
        a,b=st.columns(2)
        mode=a.selectbox('检索模式',MODES,index=2)
        top=b.slider('文献数量',1,50,5)
        st.caption('中文关键词检索自动改写为英文；Dense 保留原始输入。'); rewrite=False
        submit=st.form_submit_button('检索文献',type='primary')
    if submit: run('search_result',api.search,q,mode,top,rewrite)
    data=st.session_state.get('search_result')
    if data is not None:
        st.caption('本次已提交查询：'+str(data.get('query','')))
        a,b,c=st.columns(3)
        a.metric('返回文献',len(data['items'])); b.metric('可检索文献',data.get('eligible_papers','—')); c.metric('实际模式',data['actual_mode'])
        st.caption('分数类型：'+str(data.get('score_type',''))+'；不同模式的分数不可直接比较。')
        if data.get('effective_sparse_query'): st.text('实际关键词查询：'+str(data['effective_sparse_query']))
        warnings(data)
        if data.get('index_stats'):
            stats=data['index_stats']
            st.caption(f"最近索引载入：{stats['status']} · 编码 {stats['encoded_vectors']} · 复用 {stats['reused_vectors']} · 总计 {stats['total_vectors']}")
        if not data['items']: st.info('没有返回文献。')
        for item in data['items']:
            with st.container(border=True):
                st.caption(f"#{item.get('rank','—')} · {item.get('journal') or '期刊未知'} · {item.get('year') or '年份未知'}")
                st.text(str(item.get('title',''))); link(item.get('pmid','')); st.caption(f"Score: {item.get('score','—')}")
        download(data,'literature_search')

elif page == 'PubMed 在线发现':
    from pubmed_page import render
    render(api)

elif page == '科研数据提取':
    from extraction_page_rc81 import render
    render(api)
elif page == '科研问答':
    st.title('科研问答')
    st.caption('SYNTHESIZE · 基于本地文献摘要生成可追溯论述')
    with st.form('rag_form'):
        question=st.text_area('科研问题',value='What evidence links oral microbiome composition with colorectal cancer?',max_chars=300)
        a,b=st.columns(2); mode=a.selectbox('检索模式',MODES,index=2); top=b.slider('证据数量',1,10,5)
        st.caption('中文关键词检索自动改写；证据引文仍保留原文。'); rewrite=False; submit=st.form_submit_button('生成科研回答',type='primary')
    if submit: run('rag_result',api.rag,question,mode,top,rewrite)
    data=st.session_state.get('rag_result')
    if data is not None:
        st.caption('本次已提交问题：'+str(data.get('question',''))); render_rag(data,'rag')
    else:
        answer, sources = st.columns([1.45, 1], gap='large')
        with answer:
            with st.container(border=True):
                st.subheader('回答与引文')
                st.info('提交科研问题后，在这里查看模型论述和对应引文。')
        with sources:
            with st.container(border=True):
                st.subheader('证据来源')
                st.info('本次检索的文献及 PMID 将在这里显示。')

elif page == '科研 Agent':
    st.title('科研 Agent')
    st.caption('ORCHESTRATE · 工具选择与多步骤科研任务')
    with st.form('agent_form'):
        question=st.text_area('任务指令',value='How many papers are in the local literature database?',max_chars=300)
        backend=st.radio('工具后端',['direct','mcp'],horizontal=True)
        st.caption('MCP 仅用于统计和详情；检索与 RAG 仍使用原有服务。MCP 未验收时建议 direct。')
        submit=st.form_submit_button('执行任务',type='primary')
    if submit: run('agent_result',api.agent,question,backend)
    data=st.session_state.get('agent_result')
    if data is not None:
        st.caption('本次已提交任务：'+str(data.get('question','')))
        st.info('执行状态：'+data['status']+'（不等于任务正确率）')
        a,b,c=st.columns(3); a.metric('工具调用',len(data['trace'])); b.metric('成功调用',sum(t.get('success') is True for t in data['trace'])); c.metric('耗时',f"{data.get('elapsed_seconds',0):.1f} s")
        st.caption('执行路径：'+str(data.get('execution_path','unknown')))
        st.caption('工具结果直接展示' if data.get('execution_path')=='deterministic_workflow' else '模型回答草稿（未经独立校验）'); st.text(str(data.get('answer_draft','')))
        for i, event in enumerate(data['trace'],1):
            with st.expander(f"{i}. {event.get('tool','unknown')} · {'成功' if event.get('success') else '失败'}",expanded=True):
                st.caption(f"来源：{event.get('source')} · {event.get('seconds')} s")
                st.json({'arguments':event.get('arguments'), 'result':event.get('result')})
        if data.get('research_result') is not None: render_rag(data['research_result'],'agent_rag')
        download(data,'agent')

else:
    st.title('系统状态')
    st.caption('OBSERVE · 服务可用性与接口契约')
    if st.button('检查本地后端',type='primary'):
        run('health_result',api.health); run('ready_result',api.ready); run('contract_result',api.contract)
    if 'health_result' in st.session_state: st.success('后端健康检查通过')
    if 'ready_result' in st.session_state: st.metric('数据库文献总量',st.session_state['ready_result']['papers'])
    if 'contract_result' in st.session_state:
        st.json(st.session_state['contract_result'])
    st.caption('健康检查不代表 Qwen、向量模型、MCP 或科研准确率已通过专项评估。')
    st.markdown('[FastAPI Swagger（开发调试）](http://127.0.0.1:8014/docs)')
