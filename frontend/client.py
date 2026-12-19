import re
import httpx

BASE_URL = 'http://127.0.0.1:8014'
MODES = ('bm25', 'dense', 'hybrid', 'rerank')

class APIError(RuntimeError):
    pass

class StudioClient:
    def __init__(self, transport=None):
        self.transport = transport

    def _request(self, method, path, *, params=None, payload=None, timeout=10):
        try:
            with httpx.Client(base_url=BASE_URL, timeout=httpx.Timeout(timeout, connect=5),
                              trust_env=False, transport=self.transport) as client:
                response = client.request(method, path, params=params, json=payload)
                response.raise_for_status()
                body = response.json()
        except httpx.TimeoutException as exc:
            raise APIError('请求超时；请检查后端或模型运行情况。不会自动重复调用。') from exc
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            messages = {401:'认证失败', 403:'权限不足', 404:'接口不存在，请检查后端版本',
                        422:'请求参数不符合接口要求', 502:'模型输出不符合要求',
                        503:'后端依赖暂不可用', 504:'模型生成超时'}
            raise APIError(f'HTTP {code}：{messages.get(code, "服务请求失败")}') from exc
        except httpx.HTTPError as exc:
            raise APIError('无法连接本地后端，请检查 launch_studio.py 的终端输出。') from exc
        except ValueError as exc:
            raise APIError('后端没有返回有效 JSON。') from exc
        if not isinstance(body, dict):
            raise APIError('后端返回结构不符合约定。')
        return body

    @staticmethod
    def _text(value, limit):
        value = value.strip()
        if not 2 <= len(value) <= limit:
            raise APIError(f'请输入 2–{limit} 个字符。')
        return value

    @staticmethod
    def _mode(mode, top_k, limit):
        if mode not in MODES or type(top_k) is not int or not 1 <= top_k <= limit:
            raise APIError('检索模式或文献数量无效。')

    def health(self):
        data = self._request('GET', '/health')
        if data.get('status') != 'ok': raise APIError('后端健康检查未通过。')
        return data

    def ready(self):
        data = self._request('GET', '/ready')
        if data.get('status') != 'ready' or type(data.get('papers')) is not int:
            raise APIError('数据库就绪检查未通过。')
        return data

    def search(self, q, mode='hybrid', top_k=5, rewrite=False):
        q = self._text(q, 300); self._mode(mode, top_k, 50)
        data = self._request('GET', '/api/v1/retrieval/search',
                             params={'q':q,'mode':mode,'top_k':top_k,'rewrite':str(rewrite).lower()}, timeout=360)
        if not isinstance(data.get('items'), list) or data.get('actual_mode') not in MODES:
            raise APIError('检索响应缺少 items 或 actual_mode。')
        return data

    def rag(self, question, mode='hybrid', top_k=5, rewrite=False):
        question = self._text(question, 300); self._mode(mode, top_k, 10)
        data = self._request('POST', '/api/v1/rag/answer',
                             payload={'question':question,'mode':mode,'top_k':top_k,'rewrite':rewrite}, timeout=540)
        return check_rag(data)

    def agent(self, question, backend='direct'):
        question = self._text(question, 300)
        if backend not in ('direct','mcp'): raise APIError('工具后端无效。')
        data = self._request('POST', '/api/v1/agent/run',
                             payload={'question':question,'backend':backend}, timeout=1100)
        if not isinstance(data.get('trace'),list) or not isinstance(data.get('status'),str):
            raise APIError('Agent 响应缺少 trace 或 status。')
        if data.get('research_result') is not None: check_rag(data['research_result'])
        return data

    def pubmed_status(self):
        return self._request('GET','/api/v1/pubmed/status')

    def pubmed_search(self,query,years,limit,sort):
        return self._request('POST','/api/v1/pubmed/search',payload={'query':self._text(query,1000),'years':years,'limit':limit,'sort':sort},timeout=650)

    def pubmed_import(self,ids):
        return self._request('POST','/api/v1/pubmed/import',payload={'pmids':ids},timeout=650)

    def browse(self,q='',year=None,page=1,size=20):
        params={'q':q,'page':page,'size':size}
        if year is not None:params['year']=year
        data=self._request('GET','/api/v1/library/browse',params=params)
        if not isinstance(data.get('items'),list) or type(data.get('total')) is not int:
            raise APIError('文献库响应不符合约定。')
        return data

    def extract(self,pmid=None,text=None):
        data=self._request('POST','/api/v1/extraction/run',payload={'pmid':pmid,'text':text},timeout=330)
        if not all(isinstance(data.get(k),list) for k in ('facts','effects','rejected')) or not isinstance(data.get('source'),dict):
            raise APIError('科研数据提取响应不符合约定。')
        return data

    def contract(self):
        data = self._request('GET','/openapi.json')
        paths = data.get('paths', {})
        expected = {'/health':'get','/ready':'get','/api/v1/retrieval/search':'get',
                    '/api/v1/rag/answer':'post','/api/v1/agent/run':'post','/api/v1/pubmed/status':'get','/api/v1/pubmed/search':'post','/api/v1/pubmed/import':'post','/api/v1/library/browse':'get','/api/v1/extraction/run':'post'}
        return {path: method in paths.get(path,{}) for path,method in expected.items()}


def check_rag(data):
    if (not isinstance(data,dict) or not isinstance(data.get('claims'),list)
            or not isinstance(data.get('citation_validation_status'),str)
            or type(data.get('abstained')) is not bool):
        raise APIError('RAG 响应结构不符合约定。')
    return data


def pubmed_url(pmid):
    pmid = str(pmid)
    return f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/' if re.fullmatch(r'[0-9]{1,12}',pmid) else None


def rag_notice(data):
    if data.get('abstained'):
        return 'warning', '系统拒答：没有通过校验的可展示结论。'
    status = data.get('citation_validation_status')
    if status == 'verified_quote_presence':
        return 'info', '引用与原文片段匹配；尚未评估论述是否得到原文语义支持。'
    if status == 'partial':
        return 'warning', '部分输出未通过引用校验；其余论述仍需人工核查。'
    return 'warning', f'引用校验状态：{status}；不得视为科学结论已验证。'
