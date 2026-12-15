from pathlib import Path
import os, sys, json, subprocess
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parent

def create_app(data_dir=None, *, provider=None, agent_provider=None):
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    data=Path(data_dir or os.environ.get('BIOMED_DATA_DIR',ROOT/'data')).resolve()
    db=data/'biomed.db'; idx=data/'embeddings/literature_index.npz'
    if not db.is_file(): raise FileNotFoundError('Missing biomed.db; set BIOMED_DATA_DIR or use make_demo_data.py')
    from biomed_integration.retrieval import RetrievalService
    from biomed_integration.retrieval_app import create_app as retrieval_app
    from biomed_rag.evidence import EvidenceRepository
    from biomed_rag.provider import OllamaProvider
    from biomed_rag.service import RAGService
    from biomed_rag.api import register_rag_route
    from biomed_agent04.core import ToolRegistry, AgentService, OllamaAgent, AgentRequest
    from src.agent_tools import BiomedicalTools
    retrieval=RetrievalService(db,idx,ROOT/'.runtime')
    rag=RAGService(retrieval_service=retrieval,evidence_repository=EvidenceRepository(db),provider=provider or OllamaProvider(model='qwen3:4b',base_url='http://127.0.0.1:11434',timeout=180))
    app=retrieval_app(db,idx,ROOT/'.runtime',service=retrieval)
    app.title='BioMed AI Studio'; app.version='1.0.0-rc1'
    register_rag_route(app,rag)
    def mcp_call(name,args):
        if name not in {'count_papers','get_paper_details','__list__'}: raise ValueError('MCP tool not allowed')
        env={**os.environ,'BIOMED_DATA_DIR':str(data),'PYTHONUTF8':'1'}
        result=subprocess.run([sys.executable,str(ROOT/'biomed_agent04/mcp_bridge.py'),str(ROOT/'mcp_server.py'),name],input=json.dumps(args),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=40,env=env,cwd=ROOT)
        if result.returncode: raise RuntimeError('MCP subprocess failed')
        return json.loads(result.stdout.strip().splitlines()[-1])
    agent=AgentService(ToolRegistry(retrieval,rag,BiomedicalTools(db),mcp_call),agent_provider or OllamaAgent())
    @app.post('/api/v1/agent/run',tags=['Agent'])
    def run(request:AgentRequest):
        result=agent.run(request)
        if result['status']=='model_error' and not result['trace']: raise HTTPException(503,'Local agent model unavailable or invalid response')
        return result
    return app
