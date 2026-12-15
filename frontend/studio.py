import json
import streamlit as st
from client import StudioClient, APIError, MODES, pubmed_url, rag_notice

st.set_page_config(page_title='BioMed AI Studio', page_icon='🧬', layout='wide')
st.markdown('''<style>
.block-container {max-width:1150px;padding-top:2.4rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {border-right:1px solid #8883;}
</style>''', unsafe_allow_html=True)  # static CSS only; never render model HTML
api = StudioClient()
import os
if os.environ.get('BIOMED_DEMO_MODE') == '1':
    st.warning('Synthetic demo data / 虚构教学文献：PMID 和研究陈述均不可作为真实科研证据。')

st.sidebar.title('🧬 BioMed AI Studio')
st.sidebar.caption('RESEARCH WORKSPACE · v1.0-rc1')
page = st.sidebar.radio('工作区', ['文献检索','科研问答','科研 Agent','系统状态'], label_visibility='collapsed')
st.sidebar.divider()
st.sidebar.caption('本机服务 · Qwen3-4B · PubMed 文献库')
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
    # No free-text generated summary: it has not been separately evidence-checked.
    if not data['abstained']:
        for claim in data['claims']:
            with st.container(border=True):
                st.caption('模型论述（需人工核查） · ' + str(claim.get('claim_id','')))
                st.text(str(claim.get('text','')))
                for quote in claim.get('evidence_quotes',[]):
                    link(quote.get('pmid','')); st.text(str(quote.get('quote','')))
        for conflict in data.get('conflicts',[]):
            with st.container(border=True):
                st.caption('模型报告的可能冲突（未验证语义）')
                st.text(str(conflict.get('topic',''))); st.text(str(conflict.get('description','')))
                for quote in conflict.get('evidence_quotes',[]):
                    link(quote.get('pmid','')); st.text(str(quote.get('quote','')))
    with st.expander('证据来源与上下文范围', expanded=False):
        for paper in data.get('evidence_sources',[]):
            st.text(str(paper.get('title',''))); link(paper.get('pmid',''))
            st.caption(f"{paper.get('journal') or '期刊未知'} · {paper.get('year') or '年份未知'} · 摘要截断：{paper.get('abstract_truncated',False)}")
    if data.get('rejected_outputs'):
        with st.expander('已拦截的输出'):
            st.json(data['rejected_outputs'])
    st.caption('仅展示本次检索的摘要证据；并非系统综述或全文质量评价。原始 JSON 含未独立校验的模型字段。')
    download(data,key)


if page == '文献检索':
    st.title('文献检索')
    st.caption('DISCOVER · 关键词、语义检索与混合排序')
    with st.form('search_form'):
        q=st.text_input('研究主题 / 检索式', value='oral microbiome colorectal cancer', max_chars=300)
        a,b=st.columns(2)
        mode=a.selectbox('检索模式',MODES,index=2)
        top=b.slider('文献数量',1,50,5)
        rewrite=st.checkbox('启用模型查询改写（增加耗时）')
        submit=st.form_submit_button('检索文献',type='primary')
    if submit: run('search_result',api.search,q,mode,top,rewrite)
    data=st.session_state.get('search_result')
    if data is not None:
        st.caption('本次已提交查询：'+str(data.get('query','')))
        a,b,c=st.columns(3)
        a.metric('返回文献',len(data['items'])); b.metric('可检索文献',data.get('eligible_papers','—')); c.metric('实际模式',data['actual_mode'])
        st.caption('分数类型：'+str(data.get('score_type',''))+'；不同模式的分数不可直接比较。')
        warnings(data)
        if not data['items']: st.info('没有返回文献。')
        for item in data['items']:
            with st.container(border=True):
                st.caption(f"#{item.get('rank','—')} · {item.get('journal') or '期刊未知'} · {item.get('year') or '年份未知'}")
                st.text(str(item.get('title',''))); link(item.get('pmid','')); st.caption(f"Score: {item.get('score','—')}")
        download(data,'literature_search')

elif page == '科研问答':
    st.title('科研问答')
    st.caption('SYNTHESIZE · 基于本地文献摘要生成可追溯论述')
    with st.form('rag_form'):
        question=st.text_area('科研问题',value='What evidence links oral microbiome composition with colorectal cancer?',max_chars=500)
        a,b=st.columns(2); mode=a.selectbox('检索模式',MODES,index=2); top=b.slider('证据数量',1,10,5)
        rewrite=st.checkbox('启用查询改写'); submit=st.form_submit_button('生成科研回答',type='primary')
    if submit: run('rag_result',api.rag,question,mode,top,rewrite)
    data=st.session_state.get('rag_result')
    if data is not None:
        st.caption('本次已提交问题：'+str(data.get('question',''))); render_rag(data,'rag')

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
        st.caption('模型回答草稿（未经独立校验）'); st.text(str(data.get('answer_draft','')))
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
