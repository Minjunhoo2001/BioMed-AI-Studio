<div align="center">
  <img src="docs/assets/banner.svg" alt="BioMed AI Studio — From literature to evidence" width="100%">
  <p><b>From biomedical literature to research evidence.</b></p>
  <p><b>从生物医学文献到科研证据。</b></p>
  <p>Literature discovery · Evidence-grounded Q&amp;A · Epidemiological data extraction<br>文献发现 · 循证问答 · 流行病学数据提取</p>
  <p><code>v1.0-rc8.2</code> · <code>Python</code> · <code>FastAPI</code> · <code>Streamlit</code> · <code>Ollama</code></p>
  <a href="README_CN.md">简体中文文档</a> · <a href="#product-preview">Preview / 界面</a> · <a href="#features">Features / 功能</a> · <a href="#architecture">Architecture / 架构</a> · <a href="#quick-start">Quick Start / 快速开始</a> · <a href="#evaluation-and-limitations">Evaluation / 评估</a>
</div>

<a name="overview"></a>

## Overview / 项目简介

**Research prototype / 科研原型** · v1.0-rc8.2 maintenance candidate / 维护候选版本 (not a stable or clinical product / 非稳定版或临床产品).

BioMed AI Studio integrates literature discovery, retrieval, evidence-grounded question answering, bounded research agents and structured epidemiological data extraction. It runs on a local workstation with SQLite, FastAPI, Streamlit and Ollama. PubMed queries and requested PMID records are sent to NCBI; the local library and model prompts otherwise stay on the workstation. The application is intended for a single user on loopback only, with no integrated authentication or public deployment support.

BioMed AI Studio 是面向生物医学文献研究的本地科研工作台，整合文献发现、混合检索、证据约束式问答、有边界的科研 Agent 与结构化流行病学数据提取。技术栈为 SQLite、FastAPI、Streamlit 与 Ollama。PubMed 查询及指定 PMID 请求发送至 NCBI；其他模型输入和本地文献库留在工作站。本产品面向单用户本地回环接口运行，不提供集成认证或公网部署支持。

<a name="product-preview"></a>

## Product preview / 产品展示

<div align="center">
  <img src="docs/screenshots/workspace.webp" width="100%" alt="Actual running biomedical research workspace with a 298-paper local library">
  <p><b>Research workspace / 科研工作台</b> · Local library status and unified navigation across nine workspaces<br>本地知识库状态与九个工作区统一导航</p>
</div>

<table>
<tr><td width="50%" align="center"><a href="docs/screenshots/pubmed.webp"><img src="docs/screenshots/pubmed.webp" width="100%" alt="Actual PubMed search results"></a><b>PubMed discovery / PubMed 在线发现</b><br>Live query and result preview<br>实时检索及结果预览</td><td width="50%" align="center"><a href="docs/screenshots/library.webp"><img src="docs/screenshots/library.webp" width="100%" alt="Actual personal library browser"></a><b>Personal library / 个人文献库</b><br>Local browsing and filters<br>本地浏览与筛选</td></tr>
<tr><td align="center"><a href="docs/screenshots/research-qa.webp"><img src="docs/screenshots/research-qa.webp" width="100%" alt="Research question form before submission"></a><b>Research Q&amp;A / 科研问答</b><br>Answer and sources layout, before submission<br>回答与证据双栏（提交前）</td><td align="center"><a href="docs/screenshots/extraction.webp"><img src="docs/screenshots/extraction.webp" width="100%" alt="Extraction input form before submission"></a><b>Data extraction / 科研数据提取</b><br>PMID or pasted text input, before submission<br>PMID 或粘贴原文（提交前）</td></tr>
</table>

[Research Agent / 科研 Agent](docs/screenshots/agent.webp) · [System status / 后端健康与 API 契约](docs/screenshots/system-status.webp)

Screenshots were captured from the developer's running local application. Library counts and PubMed hits are session-specific observations, not benchmarks. Q&A, Agent and extraction screenshots show input states; they do not establish end-to-end model validation.

以上为开发者本地实际运行截图。文献数量及 PubMed 命中数量仅反映当次运行状态，不是性能基准；科研问答、Agent 与提取页面展示提交前状态，不代表端到端模型验证。

<a name="features"></a>

## Features / 核心功能

| Module / 模块 | Capabilities / 实际能力 |
| :--- | :--- |
| **PubMed discovery**<br>在线文献发现 | ESearch/EFetch, preview, selective import and PMID deduplication into an explicitly writable SQLite snapshot.<br>在线检索、预览、选择导入与 PMID 去重，写入明确可写的 SQLite 独立副本。 |
| **Hybrid retrieval**<br>混合检索 | BM25, multilingual E5, RRF and optional MiniLM cross-encoder reranking. Han queries are rewritten for lexical search; dense retrieval retains the original input.<br>BM25、多语言 E5、RRF 与可选 MiniLM 重排序；中文词法检索自动改写为英文，向量检索保留原查询。 |
| **Incremental indexing**<br>增量索引 | Persistent embedding cache with document fingerprints, model identity and atomic replacement. Initial indexing is full; later updates encode only new or changed documents. Exact vector search, not an ANN database.<br>通过文献指纹、模型标识及原子替换维护向量缓存；首次全量编码，后续只编码新增或变更文献。精确向量检索，而非 ANN 数据库。 |
| **Evidence-grounded RAG**<br>科研证据问答 | PMID and case-sensitive normalized quote presence checks; abstention and rejected outputs. Quote presence does not establish entailment or scientific truth.<br>PMID 与规范化原文的大小写敏感匹配、拒答及拦截记录；引文匹配不代表语义蕴含或科学结论正确。 |
| **Research Agent**<br>科研智能体 | Bounded tool calls and local MCP stdio count/detail tools; generated final answers remain unverified drafts.<br>有边界的工具调用及本地 MCP stdio 计数和详情工具；生成回答仍是未经验证的草稿。 |
| **Data extraction**<br>科研数据提取 | Hybrid HR/OR/RR and adjacent 95% CI extraction with optional LLM field attribution; candidates require manual review. Unverified fields may remain empty. Forest plots do not pool effects. No PDF/table ingestion or meta-analysis calculation.<br>结合确定性规则与可选 LLM 字段归属提取 HR/OR/RR 及邻近 95% CI；候选结果须人工审核，未验证字段可留空。森林图不合并效应量，不支持 PDF/表格解析或 Meta 分析计算。 |
| **Research workspace**<br>一站式工作台 | Nine workspaces, session-only favorites, historical evaluation viewer and local exports.<br>九个科研工作区、会话收藏、历史评估查看与本地导出。 |


<a name="architecture"></a>

## Architecture / 技术架构

<img src="docs/assets/architecture.svg" width="100%" alt="Logical architecture of BioMed AI Studio RC8.2">

<details>
<summary>Detailed component relationships / 详细组件关系</summary>

```mermaid
flowchart TD
    UI[Streamlit workspace] --> API[FastAPI loopback API]
    API --> PUB[PubMed discovery and import]
    PUB --> NCBI[NCBI E-utilities]
    PUB --> DB[(SQLite working library)]
    API --> RET[BM25 / E5 / RRF / rerank]
    RET --> DB
    RET --> IDX[Incremental vector cache]
    API --> RAG[Evidence-constrained RAG]
    RAG --> RET
    RAG --> Q[Local Ollama Qwen3-4B]
    API --> AG[Bounded agent]
    AG --> RET
    AG --> RAG
    AG --> MCP[MCP stdio count and detail]
    MCP --> DB
    AG --> Q
    API --> EX[Hybrid extraction]
    EX --> DB
    EX --> Q
    EX --> PARSE[Deterministic numeric parser]
    EX --> REV[Human review and export]
```

</details>

<a name="workspaces"></a>

## Workspaces / 科研工作区

| Discover & organize / 发现与整理 | Research & verify / 科研与审核 | Evaluate & monitor / 评估与监控 |
| --- | --- | --- |
| Research workspace / 科研工作台 | Research Q&A / 科研问答 | Evaluation center / 评估中心 |
| Literature retrieval / 文献检索 | Research Agent / 科研 Agent | System status / 系统状态 |
| PubMed online discovery / PubMed 在线发现 | Research data extraction / 科研数据提取 | |
| Personal library / 个人文献库 | | |

The updated interface includes the navigation, search forms and a two-column answer/source view. See the actual local UI captures above.

现有软件采用统一导航、检索表单与回答/证据双栏布局；请参见上方真实运行截图。本文档为中英双语，软件界面保持当前版本。

<a name="quick-start"></a>

## Quick start / 快速开始

Existing compatible Python 3.11 environment recommended. The requirements file is inherited from the development environment; fresh installation is not certified. For a new environment, install a compatible PyTorch build from the official PyTorch installation instructions first (the inherited file pins a CUDA build with `+cu128`; it may need a platform-specific index), then install the remaining dependencies with `python -m pip install -r requirements.txt`. Do not overwrite your existing environment. Run `python -m pip check` and `python -m pytest -q`.

推荐已有兼容 Python 3.11 环境。新环境请先按 PyTorch 官方说明安装兼容构建（原 requirements 固定 CUDA `+cu128` 构建，可能需要平台专用索引），再安装其余依赖。尚未验证全新环境安装，请勿覆盖现有环境。

Install Ollama separately; prepare `qwen3:4b`. Cache `intfloat/multilingual-e5-small` and `cross-encoder/ms-marco-MiniLM-L6-v2` locally before starting if dense/rerank are required. Model download and setup are separate from the application's offline runtime. Review each model's terms. See [reproducibility guide / 复现说明](docs/REPRODUCIBILITY.md).

单独安装 Ollama 并准备 `qwen3:4b`。如需向量检索与重排序，请提前缓存 `intfloat/multilingual-e5-small` 和 `cross-encoder/ms-marco-MiniLM-L6-v2`；模型下载与离线运行相互独立，请审查模型许可。

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
```

**Launch with fictional demo data / 使用虚构演示数据启动：**

```bash
python make_demo_data.py
python launch_studio.py --data-dir demo_data
```

Open http://127.0.0.1:8505; API documentation at http://127.0.0.1:8014/docs. Stop with Ctrl+C. Demo identifiers are fictional and must not be cited. For real data, provide a compatible `biomed.db` with `papers(pmid,title,abstract,journal,year,doi,url,updated_at)`. A normal source DB is read-only; to enable PubMed imports, create a separate snapshot (`pubmed_live.snapshot(source_path, target_path)`). Do not share either database. Set `NCBI_EMAIL` to your contact email for service identification and review NCBI policy before use; do not submit private queries. Only one backend process per library; concurrent external edits are unsupported.

打开 http://127.0.0.1:8505；API 文档 http://127.0.0.1:8014/docs。Ctrl+C 停止服务。演示 PMID 与论述不可作为科研依据。真实数据需要兼容的 `biomed.db`，包含 `papers(pmid,title,abstract,journal,year,doi,url,updated_at)`。源库通常只读，需通过 `pubmed_live.snapshot(source_path, target_path)` 创建独立可写副本后才能导入 PubMed 文献。请勿共享数据库；设置 `NCBI_EMAIL` 为联系邮箱并遵守 NCBI 使用规则，不要提交私人查询。同一文献库仅支持一个后端进程，不支持并发外部编辑。

<a name="evaluation-and-limitations"></a>

## Evaluation and limitations / 评估与限制

The code includes deterministic regression tests and a final local pilot benchmark. Retrieval contract success is not relevance. RAG quote matching is not scientific correctness. Numeric extraction fixtures are not real-paper validation. See `docs/EVALUATION.md`. The release workflow exports private, editable human annotation files; they and all model responses remain outside the distributed source package. No stable release is approved by automatic tests alone.

代码包含确定性回归测试及本地 pilot 评估。检索契约通过不代表相关性，引用匹配不代表科学正确性，数值提取测试样例不代表真实论文验证。发布流程生成的人工标注文件及模型回答均不随源码分发；稳定版不能仅依赖自动化测试批准。参见 [评估说明](docs/EVALUATION.md)。

<a name="release-and-licensing"></a>

## Release and licensing / 发布与许可

Review `RELEASE_CHECKLIST.md`, third-party dependencies and model licenses before distribution. No open-source license has been assigned automatically; do not imply that public visibility grants reuse rights. No actual research data, abstracts, evaluation labels, runtime cache, credentials or model weights are shipped. See [source manifest / 源码清单](SOURCE_MANIFEST.json) for source hashes.

分发前请审查 [发布清单](RELEASE_CHECKLIST.md)、依赖项及模型许可。未自动授予开源许可证，仓库可见性不等于复用许可。源码包不包含实际研究数据、摘要、评估标注、运行缓存、凭据或模型权重。


<a name="rc82-maintenance-candidate"></a>

## RC8.2 maintenance candidate / 版本说明
See [release hardening](docs/HARDENING.md). Historical metrics refer to earlier runs, not this candidate.

参见 [版本加固说明](docs/HARDENING.md)。历史评估指标对应早期运行，不代表当前维护候选版本的实时性能。
