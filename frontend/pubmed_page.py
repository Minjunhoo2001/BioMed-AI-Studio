import streamlit as st

def render(api):
    st.title('PubMed 在线发现')
    st.caption('实时 NCBI 检索 · 预览 · 选择导入。原始数据库不写入。搜索词会发送给 NCBI，请勿输入私人数据。')
    st.caption('摘要可能受出版商版权保护，仅供个人科研阅读；不随源码发布。')
    try:
        status=api.pubmed_status(); count=api.ready()['papers']
    except Exception as e:
        st.error(str(e));return
    st.metric('当前知识库文献数',count)
    if not status['writable_copy']:st.warning('只读模式：请使用 RC5 Notebook 生成的独立知识库启动。')
    with st.form('pubmed_search'):
        query=st.text_area('PubMed 检索式（推荐英文或 MeSH）','(oral microbiome OR oral microbiota) AND (gut OR intestinal)',max_chars=1000)
        a,b,c=st.columns(3)
        years=a.selectbox('发表时间',[5,1,0],format_func=lambda x:{5:'本年及前4个自然年',1:'本年',0:'不限'}[x])
        limit=b.selectbox('最大结果数量',[20,50,100,500])
        sort=c.selectbox('排序',['relevance','pub_date'],format_func=lambda x:'相关性' if x=='relevance' else '最新发表')
        go=st.form_submit_button('在线搜索',type='primary')
    if go:
        st.session_state.pop('pubmed_preview',None);st.session_state.pop('pubmed_import_result',None)
        try:
            with st.spinner('正在连接 PubMed…'):
                st.session_state['pubmed_preview']=api.pubmed_search(query,years,limit,sort)
        except Exception as e:st.error(str(e))
    data=st.session_state.get('pubmed_preview')
    if not data:return
    st.caption(f"PubMed 命中 {data['count']} 篇 · 当前预览 {len(data['items'])} 篇 · 不代表完整系统综述")
    st.text('PubMed 实际检索式：'+str(data.get('query_translation') or data['query']))
    if data.get('missing_pmids'):st.warning(f"{len(data['missing_pmids'])} 条记录暂无法获取或不支持（如书籍记录）。")
    available={r['pmid']:r for r in data['items'] if r['importable'] and not r['in_library']}
    for r in data['items']:
        with st.expander(f"{r['pmid']} · {r['title']}"):
            st.text(f"{r['journal']} | {r['year'] or '年份未知'} | DOI: {r['doi'] or '无'}")
            st.markdown(f"[PubMed 原文]({r['url']})")
            st.text(r['abstract'] or '无摘要，仅元数据。')
            if r['in_library']:st.caption('已在本地库')
            if not r['importable']:st.warning('撤稿或撤回相关记录，不允许导入')
    if available and status['writable_copy']:
        with st.form('pubmed_import'):
            selected=st.multiselect('选择要导入的文献',list(available),format_func=lambda p:f"{p} · {available[p]['title']}",key='pubmed_selection_'+str(data['query'])+str(data['limit'])+str(data['sort'])+str(data['date_filter']))
            all_new=st.checkbox('导入本次预览全部可导入的新文献')
            confirm=st.checkbox('确认写入当前独立知识库')
            go_import=st.form_submit_button('导入所选文献')
        if go_import:
            ids=list(available) if all_new else selected
            if not confirm or not ids:st.warning('请先选择文献并确认写入。')
            else:
                try:
                    with st.spinner('正在重新获取记录并事务写入…'):
                        result=api.pubmed_import(ids)
                    st.session_state['pubmed_import_result']=result
                    st.session_state.pop('home_status',None)
                    done=set(result['inserted']+result['duplicates'])
                    for r in data['items']:
                        if r['pmid'] in done:r['in_library']=True
                        if r['pmid'] in result['blocked']:r['importable']=False
                    for key in ('search_result','rag_result','agent_result'):st.session_state.pop(key,None)
                    st.rerun()
                except Exception as e:st.error(str(e))
    result=st.session_state.get('pubmed_import_result')
    if result:
        st.success(f"新增 {len(result['inserted'])} 篇，重复 {len(result['duplicates'])} 篇，拦截 {len(result['blocked'])} 篇。总量 {result['before']} → {result['after']}")
        st.info('BM25 下次查询加载新库；Dense/Hybrid/Rerank 下次调用更新新增或变更的向量（首次建立或缓存失效时完整重建）。')
