<div align="center">
  <img src="docs/assets/banner.svg" alt="BioMed AI Studio — 从医学文献到证据" width="100%">
  <p><b>生物医学文献发现、证据问答与流行病学数据提取的一体化本地工作台。</b></p>
  <p><code>v1.0-rc8.2</code> · <code>Python</code> · <code>FastAPI</code> · <code>Streamlit</code> · <code>Ollama</code></p>
  <a href="README.md">中英双语首页 / Bilingual home</a> · <a href="#真实界面">界面</a> · <a href="#核心功能">核心功能</a> · <a href="#技术架构">技术架构</a> · <a href="#快速开始">快速开始</a> · <a href="#评估与限制">评估与限制</a>
</div>

## 项目简介

BioMed AI Studio 是面向生物医学文献研究的本地科研工作台，结合了文献发现、混合检索、证据约束式问答、有边界的科研 Agent 与结构化效应值提取。当前为 RC8.2 维护候选版本，面向单用户工作站的 loopback 运行，不提供集成认证或公网部署；不是稳定版或临床决策系统。PubMed 查询与指定 PMID 请求发送给 NCBI；其他模型输入与本地知识库留在工作站。

## 真实界面

<div align="center">
  <img src="docs/screenshots/workspace.webp" width="100%" alt="实际运行的科研工作台，本地库包含 298 篇文献">
  <p><b>科研工作台</b> · 本地知识库状态、九个工作区的统一导航</p>
</div>

<table>
<tr><td width="50%" align="center"><a href="docs/screenshots/pubmed.webp"><img src="docs/screenshots/pubmed.webp" width="100%" alt="PubMed 实际返回结果"></a><b>PubMed 在线发现</b><br>真实检索命中及预览</td><td width="50%" align="center"><a href="docs/screenshots/library.webp"><img src="docs/screenshots/library.webp" width="100%" alt="本地文献库实际运行"></a><b>个人文献库</b><br>真实库浏览、筛选</td></tr>
<tr><td align="center"><a href="docs/screenshots/research-qa.webp"><img src="docs/screenshots/research-qa.webp" width="100%" alt="科研问答输入界面"></a><b>科研问答</b><br>回答与证据来源双栏（提交前）</td><td align="center"><a href="docs/screenshots/extraction.webp"><img src="docs/screenshots/extraction.webp" width="100%" alt="数据提取输入界面"></a><b>科研数据提取</b><br>本地 PMID 或粘贴原文（提交前）</td></tr>
</table>

[Agent 操作界面](docs/screenshots/agent.webp) · [后端健康与 API 契约检查](docs/screenshots/system-status.webp)

以上为开发者本地实际运行截图，数据库文献数量及 PubMed 命中数量是当次运行状态，不是性能评估；问答、Agent 和数据提取展示提交前界面，不代表端到端模型验证。

## 核心功能

| 模块 | 实际能力 |
| --- | --- |
| 在线发现 | PubMed ESearch / EFetch，预览、手动选择导入，通过 PMID 去重，写入明确可写的 SQLite 独立副本。 |
| 文献检索 | BM25、多语言 E5、RRF、可选 MiniLM 重排序；中文词法检索自动转为英文，向量检索保留原查询。 |
| 增量索引 | 通过文献指纹、模型标识和原子替换维护向量缓存。初次全量编码，之后仅编码新增/变更文献；精确向量检索而非 ANN 数据库。 |
| 科研 RAG | PMID 与规范化原文的大小写敏感匹配，提供引用检查、拒答与拦截记录；引用出现不代表科学蕴含。 |
| 科研 Agent | 有边界的工具调用，支持本地 MCP stdio 计数与 PMID 详情；模型回答为未验证草稿。 |
| 科研数据提取 | HR/OR/RR 与邻近 95% CI 的确定性数值提取，可选 LLM 字段归属，候选结果人工审核；未验证字段可留空。森林图不合并效应值，不支持 PDF/表格解析或 Meta 分析计算。 |
| 工作台 | 九个科研工作区、会话收藏、历史评估查看与本地导出。 |

## 技术架构

<img src="docs/assets/architecture.svg" width="100%" alt="BioMed AI Studio RC8.2 逻辑架构">

详细模块关系及英文说明见 [README.md](README.md#architecture)。

## 工作区

- 科研工作台、文献检索、PubMed 在线发现、个人文献库。
- 科研问答、科研 Agent、科研数据提取。
- 评估中心、系统状态。

本次界面预览更改包含统一导航、检索表单样式和回答/证据双栏布局。见上方实际运行截图。

## 快速开始

推荐已有兼容 Python 3.11 环境。若使用新环境，请先按 PyTorch 官方安装说明安装兼容构建，再安装依赖（原始 requirements 来自开发环境，部分 Torch 版本后缀可能需要指定平台索引，未验证全新环境安装）：

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

预先安装 Ollama 并准备 `qwen3:4b`；需要向量检索和重排序时，预缓存 `intfloat/multilingual-e5-small`、`cross-encoder/ms-marco-MiniLM-L6-v2`。模型下载独立于离线运行，注意模型许可。参见 [复现说明](docs/REPRODUCIBILITY.md)。

使用虚构演示数据：

```bash
python make_demo_data.py
python launch_studio.py --data-dir demo_data
```

打开 http://127.0.0.1:8505；API 文档 http://127.0.0.1:8014/docs。Ctrl+C 停止服务。演示 PMID 与论述不可作为科研依据。

真实数据需兼容 `biomed.db`，包含 `papers(pmid,title,abstract,journal,year,doi,url,updated_at)`。通常源库只读；如需 PubMed 导入，通过 `pubmed_live.snapshot(source_path, target_path)` 创建独立副本。请勿共享数据库。设置 `NCBI_EMAIL` 作为服务识别邮箱，先阅读 NCBI 使用规则；不要提交私密查询。每个文献库仅允许一个后端进程，不支持并行外部编辑。

## 评估与限制

包含确定性回归测试与历史本地 pilot 评估代码。接口成功不代表检索相关性；RAG 引用匹配不代表科学正确性，数值提取 fixture 不代表真实论文验证。历史指标不是本维护候选版本的实时指标；参见 [评估说明](docs/EVALUATION.md)、[RC8.2 加固说明](docs/HARDENING.md)。所有模型输出与人工标注均不随源码发布，稳定版本不能仅依赖自动化测试批准。

## 发布与许可

参见 [发布清单](RELEASE_CHECKLIST.md)、[源码清单](SOURCE_MANIFEST.json)。分发前需审查代码、第三方依赖及模型许可。未自动授予开源许可证，仓库可见性不等于获得复用权限。发布包不包含实际研究数据、摘要、标注、缓存、凭据、模型权重。
