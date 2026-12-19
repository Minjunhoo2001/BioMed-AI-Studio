"""Dependency-free simulation of Streamlit UI calls; not a browser or Streamlit runtime test."""
import sys, runpy, types, os
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'frontend'))
pages=['科研工作台','文献检索','PubMed 在线发现','个人文献库','科研问答','科研 Agent','科研数据提取','评估中心','系统状态']
calls=[]
class UI(types.ModuleType):
 def __init__(self):
  super().__init__('streamlit')
  self.sidebar=self
  self.session_state={}
  self.page=pages[0]
  self.submits=set()
 def __enter__(self):return self
 def __exit__(self,*args):return False
 def __getattr__(self,n):
  if n in ('container','form','expander','spinner'):return lambda *a,**k:self
  if n=='columns':return lambda x,*a,**k:[self]*(x if isinstance(x,int) else len(x))
  if n=='tabs':return lambda x,*a,**k:[self]*len(x)
  def handle(*a,**k):
   calls.append((n,a,k))
   if n=='radio':return self.page if k.get('key')=='workspace_page' else a[1][k.get('index',0)]
   if n=='selectbox':return a[1][k.get('index',0)]
   if n in ('text_input','text_area'):return k.get('value',a[1] if len(a)>1 else '')
   if n in ('slider','number_input'):return k.get('value', a[3] if len(a)>3 else 0)
   if n in ('button','form_submit_button'):return a[0] in self.submits
   if n=='checkbox':return False
   if n=='multiselect':return []
   if n=='file_uploader':return None
   return None
  return handle

st=UI();sys.modules['streamlit']=st
import client
class Fake:
 def ready(self):return {'papers':3,'status':'ready'}
 def health(self):return {'status':'ok'}
 def contract(self):return {'/health':True}
 def pubmed_status(self):return {'writable_copy':True}
 def browse(self,*_):return {'total':1,'items':[{'pmid':'900000001','title':'Synthetic fixture','journal':'Teaching','year':2025,'abstract':'Demo','doi':None}]}
 def search(self,q,mode,top,rewrite):return {'query':q,'items':[{'pmid':'900000001','rank':1,'title':'Synthetic fixture','score':0.5}],'actual_mode':mode}
 def rag(self,q,mode,top,rewrite):return dict(question=q,claims=[{'claim_id':'c1','text':'Synthetic fixture claim','evidence_quotes':[{'pmid':'900000001','quote':'Synthetic fixture quote'}]}],evidence_sources=[{'title':'Synthetic fixture source','pmid':'900000001'}],abstained=False,citation_validation_status='verified_quote_presence',evidence_count=1)
 def agent(self,q,backend):return {'question':q,'status':'ok','trace':[],'answer_draft':'Synthetic fixture','research_result':self.rag(q,'hybrid',5,False)}
 def extract(self,pmid=None,text=None):return {'source':{'source_sha256':'a'*64,'type':'demo','pmid':pmid},'facts':[],'effects':[],'rejected':[],'provider_status':'ok'}
 def pubmed_search(self,q,years,limit,sort):return {'count':0,'items':[],'query':q}
client.StudioClient=Fake
os.environ['BIOMED_DEMO_MODE']='1'
for p in pages:
 st.page=p;st.submits=set();st.session_state.clear();calls.clear()
 runpy.run_path(str(root/'frontend/studio.py'),run_name='__main__')
 print('SIMULATED navigation OK:',p)
for p,submit,expected in [('文献检索','检索文献','search_result'),('科研问答','生成科研回答','rag_result'),('科研 Agent','执行任务','agent_result'),('科研数据提取','提取候选数据','extract_result'),('系统状态','检查本地后端','ready_result'),('PubMed 在线发现','在线搜索','pubmed_preview')]:
 st.page=p;st.submits={submit};st.session_state.clear();calls.clear()
 runpy.run_path(str(root/'frontend/studio.py'),run_name='__main__')
 assert expected in st.session_state
 if p in ('科研问答','科研 Agent'):
  assert any(n=='subheader' and a==('回答与引文',) for n,a,k in calls)
  assert any(n=='subheader' and a==('证据来源',) for n,a,k in calls)
  assert any(n=='text' and a==('Synthetic fixture quote',) for n,a,k in calls)
  assert not any(n=='markdown' and a and 'pubmed.ncbi.nlm.nih.gov/900000001' in str(a[0]) for n,a,k in calls)
 print('SIMULATED submit OK:',p)
