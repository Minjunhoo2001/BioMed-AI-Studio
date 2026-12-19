"""New workspace pages, all user actions use explicit forms/buttons."""
import json
import math
import os
import streamlit as st
from client import APIError,pubmed_url

PAGES=['科研工作台','文献检索','PubMed 在线发现','个人文献库','科研问答','科研 Agent','科研数据提取','评估中心','系统状态']


def set_page(name):
    st.session_state['workspace_page']=name


def home(api):
    st.title('科研工作台')
    st.caption('文献发现、证据问答与结构化提取，一站式本地科研工作流。')
    if st.button('刷新知识库状态',key='home_refresh') or 'home_status' not in st.session_state:
        try:
            st.session_state['home_status']={'papers':api.ready()['papers'],'writable':api.pubmed_status()['writable_copy']}
        except APIError as exc:
            st.session_state.pop('home_status',None);st.error(str(exc))
    status=st.session_state.get('home_status',{})
    a,b,c=st.columns(3)
    a.metric('本地文献',status.get('papers','—'))
    b.metric('会话收藏',len(st.session_state.get('favorites_rc7',{})))
    c.metric('知识库模式','可写副本' if status.get('writable') is True else '只读' if status.get('writable') is False else '未检查')
    st.caption('状态为最近一次查询结果，可手动刷新。')
    st.subheader('开始研究')
    cards=[('PubMed 在线发现','在线检索 · 预览 · 选择导入'),('个人文献库','浏览和筛选 · 会话收藏'),('文献检索','BM25 / Dense / Hybrid / Rerank'),('科研问答','带 PMID 和原文证据的回答'),('科研 Agent','多步骤工具调用与执行记录'),('科研数据提取','HR / OR / RR · CI · 人工审核'),('评估中心','查看本地历史评估报告'),('系统状态','检查本地后端与接口契约')]
    for start in range(0,len(cards),3):
        for col,(name,desc) in zip(st.columns(3),cards[start:start+3]):
            with col:
                with st.container(border=True):
                    st.subheader(name);st.caption(desc)
                    st.button('打开 '+name,key='home_'+name,on_click=set_page,args=(name,),use_container_width=True)
    st.info('科研辅助工具，不用于临床决策。原文匹配不代表论述已获得科学验证。')


def library(api):
    st.title('个人文献库')
    st.caption('本地文献浏览 · 不调用模型 · 不修改文献数据库')
    fav=st.session_state.setdefault('favorites_rc7',{})
    tab,selected=st.tabs(['全部文献','会话收藏'])
    with tab:
        with st.form('browse_filters'):
            q=st.text_input('标题、期刊或 PMID 包含',max_chars=200)
            year=st.number_input('发表年份（0 表示不限）',min_value=0,max_value=2200,value=0,step=1)
            size=st.selectbox('每页篇数',[10,20,50],index=1)
            submit=st.form_submit_button('应用筛选',type='primary')
        if submit or 'browse_filter' not in st.session_state:
            if year and year<1800:st.error('年份需为 1800–2200 或 0。');return
            st.session_state['browse_filter']=(q,int(year) or None,size)
            st.session_state['browse_page']=1
        q,y,size=st.session_state['browse_filter'];page=st.session_state.get('browse_page',1)
        try:data=api.browse(q,y,page,size)
        except APIError as exc:st.error(str(exc));return
        total=data['total'];pages=max(1,math.ceil(total/size))
        if page>pages:
            st.session_state['browse_page']=pages;st.rerun()
        st.caption(f'{total} 篇匹配 · 第 {page}/{pages} 页 · 标题/期刊/PMID 字面匹配，不是语义检索。')
        a,b=st.columns(2)
        def move(delta):st.session_state['browse_page']=max(1,st.session_state.get('browse_page',1)+delta)
        a.button('上一页',disabled=page<=1,on_click=move,args=(-1,),key='browse_prev')
        b.button('下一页',disabled=page>=pages,on_click=move,args=(1,),key='browse_next')
        for item in data['items']:
            pid=str(item['pmid'])
            with st.container(border=True):
                st.text(str(item.get('title') or '无标题'))
                st.caption(f"{item.get('journal') or '未知期刊'} · {item.get('year') or '年份未知'} · PMID {pid}")
                url=pubmed_url(pid)
                if url and os.environ.get('BIOMED_DEMO_MODE')!='1':st.markdown(f'[PubMed 原文]({url})')
                with st.expander('摘要与 DOI'):
                    st.text(str(item.get('abstract') or '无摘要'));st.text(str(item.get('doi') or '无 DOI'))
                if pid in fav:
                    if st.button('移除收藏',key='unfav_'+pid):fav.pop(pid,None);st.rerun()
                elif st.button('加入收藏',key='fav_'+pid):
                    fav[pid]={k:item.get(k) for k in ('pmid','title','journal','year','doi')};st.rerun()
        if not data['items']:st.info('没有符合筛选条件的记录。')
    with selected:
        st.caption('收藏仅在当前浏览器会话保存；重启或新会话可能丢失。可导出 JSON。')
        if not fav:st.info('尚未收藏文献。')
        for pid,item in list(fav.items()):
            st.text(str(item.get('title','')));st.caption('PMID '+pid)
            if st.button('移除',key='selected_'+pid):fav.pop(pid,None);st.rerun()
        if fav:st.download_button('导出收藏元数据 JSON',json.dumps(list(fav.values()),ensure_ascii=False,indent=2),'favorites.json','application/json')


def extract_metrics(report):
    # Allow known numeric fields only. No HTML or model-generated narrative rendering.
    if not isinstance(report,dict):raise ValueError('报告必须为 JSON 对象')
    b=report.get('benchmark',{})
    if not isinstance(b,dict):b={}
    rag=b.get('rag',b)
    if not isinstance(rag,dict):rag={}
    groups=b.get('retrieval_groups',{})
    if not isinstance(groups,dict):groups={}
    all_group=groups.get('all',{})
    if not isinstance(all_group,dict):all_group={}
    def ratio(n,d):
        return (n,d) if type(n) is int and type(d) is int and 0<=n<=d and d>0 else None
    result={}
    for label,v in [('检索契约',ratio(all_group.get('passed'),all_group.get('planned'))),('原文匹配',ratio(rag.get('n_verified_items'),rag.get('n_returned_items'))),('Agent 工具任务',ratio(b.get('n_passed'),b.get('n_planned'))),('非空科研回答',ratio(rag.get('n_nonempty_verified_cases'),rag.get('n_planned')))]:
        if v:result[label]=v
    return result


def evaluation():
    st.title('评估中心')
    st.caption('导入历史评估 JSON，显示报告记录，不会重新运行模型。')
    f=st.file_uploader('选择 rc2 / rc3 / rc4 release report JSON',type=['json'],key='eval_upload')
    if f is None:
        st.info('请上传历史报告。这里不提供当前版本实时质量测量。');return
    if f.size>2_000_000:st.error('文件超过 2 MB 限制。');return
    try:r=json.loads(f.getvalue());metrics=extract_metrics(r)
    except (ValueError,UnicodeError,RecursionError):st.error('无法解析报告。');return
    st.text('报告版本：'+str(r.get('version','未知'))[:80])
    if not metrics:st.info('未发现支持的带分母指标。')
    for label,(n,d) in metrics.items():
        st.metric(label,f'{n}/{d} ({n/d:.1%})');st.progress(n/d)
    st.warning('历史数据不是当前版本的实时评估；接口通过率、引用匹配率和工具成功率不等于科研准确率。')
