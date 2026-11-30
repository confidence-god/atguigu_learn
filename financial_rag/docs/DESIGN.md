# 金融数据库智能问答系统（Financial RAG）V1 概要设计说明书（DESIGN）

> **文档版本**：v1.0（与 [PRD.md](./PRD.md) v1.1 严格对齐）  
> **所属项目**：`financial_rag/`  
> **核心基石（V1 五大必做地基）**：
> 1. **5 态意图路由**：`rag_only` / `sql_only` / `hybrid` / `clarify` / `reject`
> 2. **全异步节点与流式引擎**：全图 `async def` 节点 + `asyncio.to_thread` 卸载阻塞 I/O + `astream_events(version="v2")`
> 3. **导入图 Claim-Check 轻量 State**：State 仅传递路径与 ID，严禁携带大文本/切片列表/向量矩阵
> 4. **原子块上下文拼装 + 6 条金融口径冲突裁决 Prompt 规范**
> 5. **高可靠工程防线**：对称子图防重入汇合、MongoDB Parent 回表、`sqlglot` 四重只读审计、`calc_tools` Decimal 沙箱（上限 5 轮）、三类终态 SSE 完整闭环

---

## 1. 总体系统架构与目录规划

### 1.1 系统总体架构图

系统采用 **单一 FastAPI 异步应用（端口 `8002`） + LangGraph 异步双工作流 + 五引擎分层存储** 架构：复用虚拟机存量 `Milvus 2.5.5`、`MongoDB 7`、`MinIO`，增量接入 `PostgreSQL 16` 与 `Redis 7`。

```mermaid
flowchart TB
    subgraph Client["前端层 (原生 HTML/JS，FastAPI 同源托管 :8002)"]
        ChatUI["chat.html<br/>(流式问答 / 阶段进度 / 折叠来源)"]
        ImportUI["import.html<br/>(文档上传 / 分类选择 / 进度轮询 / 文档列表)"]
    end

    subgraph App["FastAPI 单体异步服务 (:8002)"]
        APIRouter["api/<br/>import_router · query_router · doc_router · health"]
        Services["services/<br/>import_service · query_service (astream_events桥接) · doc_service"]
        ImportGraph["Import Graph (async LangGraph)<br/>Claim-Check 轻量 State"]
        QueryGraph["Query Graph (async LangGraph)<br/>5态路由 + 对称子图 + calc_tools"]
        Tools["tools/ & prompt/<br/>excel_cleaner · sql_guard · calc_tools · context_assembler"]
    end

    subgraph Models["模型与解析层"]
        LLM["DashScope LLM / VLM<br/>(qwen-flash / qwen3.5-omni-plus)"]
        LocalBGE["本地 BGE-M3 & BGE-Reranker<br/>(asyncio.to_thread + 并发信号量)"]
        MinerU["MinerU PDF 解析<br/>(HTTP :8080 或独立子进程)"]
    end

    subgraph Storage["五引擎分层存储 (虚拟机 Docker: 192.168.10.160)"]
        Milvus[("Milvus 2.5.5<br/>fin_chunks_v1<br/>Dense+Sparse+BM25")]
        Mongo[("MongoDB 7 (fin_rag)<br/>parent_docs (原表/父块)<br/>chat_message (历史)")]
        PG[("PostgreSQL 16 (fin_rag)<br/>fin_meta (注册/公司/目录)<br/>fin_data (固定核心财务表)<br/>fin_readonly 只读隔离")]
        MinIO[("MinIO<br/>finance-rag-files<br/>原文件 + 金融图表")]
        Redis[("Redis 7<br/>任务进度 Hash (TTL 24h)")]
    end

    ChatUI -->|"HTTP + SSE"| APIRouter
    ImportUI -->|"HTTP Multipart + Poll"| APIRouter
    APIRouter --> Services
    Services --> ImportGraph
    Services --> QueryGraph
    ImportGraph --> Tools
    QueryGraph --> Tools

    ImportGraph --> Models
    QueryGraph --> Models
    ImportGraph --> Storage
    QueryGraph --> Storage
    Services --> Redis
    Services --> PG
```

### 1.2 项目目录结构规划（对齐现有 `financial_rag/`）

| 路径 | 状态 | 核心职责 |
| :--- | :---: | :--- |
| `financial_rag/main.py` | `[NEW]` | FastAPI 应用入口（端口 `8002`），统一挂载 API 路由与 `front/` 静态页，lifespan 初始化存储索引 |
| `financial_rag/api/` | `[NEW]` | `health_router.py`、`import_router.py`、`query_router.py`、`document_router.py` |
| `financial_rag/services/` | `[NEW]` | `import_service.py`（异步导入编排）、`query_service.py`（`astream_events` 桥接 SSE / 同步执行）、`document_service.py`（列表与跨库级联删除） |
| `financial_rag/processor/base_node.py` | `[MODIFY]` | 升级为全异步 `async def __call__` / `async def process`，统一计时、日志、异常封装与任务状态更新 |
| `financial_rag/processor/import_process/` | `[NEW]` | `state.py`（Claim-Check）、`main_graph.py`、`nodes/`（8 个异步导入节点） |
| `financial_rag/processor/query_process/` | `[NEW]` | `state.py`、`main_graph.py`、`subgraphs/`（`rag_subgraph.py`、`sql_subgraph.py`）、`nodes/` |
| `financial_rag/tools/` | `[NEW]` | 纯逻辑/高可测工具：`excel_cleaner.py`、`sql_guard.py`、`calc_tools.py`、`context_assembler.py`、`doc_splitter.py` |
| `financial_rag/prompt/` | `[NEW]` | 统一收拢 Prompt：`import_prompt.py`、`query_prompt.py`、`schemas.py`（Pydantic Structured Output 模型） |
| `financial_rag/storage/` | `[NEW]` | 关系库与目录 DAO：`pg_repository.py`（`doc_registry`/`company_master`/`table_catalog`/`company_financial_metrics`）、`milvus_schema.py`（集合建表与幂等替换） |
| `financial_rag/utils/` | `[MODIFY]` | 复用现有客户端，小幅升级 `milvus_util.py`（泛化字段）、`sse_util.py`（`asyncio.Queue`）、`task_util.py`（Redis 持久化 + V1 节点名） |
| `financial_rag/docker/postgres/` | `[MODIFY]` | 更新 `init.sql` 并提供 `migrations/001_v1_metrics_and_meta.sql` 增量脚本 |
| `financial_rag/front/` | `[MODIFY]` | 轻量升级 `chat.html`、`import.html`（相对路径 `/api/...`、互跳导航、文档列表、阶段进度与折叠来源） |
| `financial_rag/tests/` | `[NEW]` | 离线单元测试（Mock LLM/DB）+ 集成测试 |

---

## 2. 全异步执行架构与 `astream_events` 流式闭环（约束 ② & ⑤）

### 2.1 全异步 `BaseNode` 规范与阻塞 I/O 卸载

现有 `financial_rag/processor/base_node.py` 为同步方法，将在 M0 阶段升级为全异步基类：

```python
class BaseNode(ABC):
    name: str = "base_node"
    namespace: str = "finrag"

    async def __call__(self, state: T) -> Dict[str, Any]:
        task_id = state.get("task_id", "") if isinstance(state, dict) else ""
        start_time = time.perf_counter()
        try:
            if task_id:
                await asyncio.to_thread(add_running_task, task_id, self.name)
            result = await self.process(state)
            elapsed = time.perf_counter() - start_time
            if task_id:
                await asyncio.to_thread(add_node_duration, task_id, self.name, elapsed)
                await asyncio.to_thread(add_done_task, task_id, self.name)
            return result
        except FinancialRAGError:
            raise
        except Exception as e:
            raise FinancialRAGError(message=str(e), node_name=self.name, cause=e) from e

    @abstractmethod
    async def process(self, state: T) -> Dict[str, Any]:
        """子类必须异步实现，仅返回本节点增量修改的字段字典。"""
```

**阻塞边界处理原则**：
1. **LLM / VLM 调用**：`ChatOpenAI` 直接使用原生 `await llm.ainvoke(...)` / `await structured_llm.ainvoke(...)`（LangGraph `astream_events` 会自动捕获其流式 Token 事件）；
2. **同步存储 SDK**（`pymilvus`、`pymongo`、`sqlalchemy`、`minio`、`redis`）：全部通过 `await asyncio.to_thread(...)` 执行，不阻塞 FastAPI 事件循环；
3. **CPU 密集型本地模型**（`BGE-M3`、`BGE-Reranker`）：使用全局 `asyncio.Semaphore(2)` + `await asyncio.to_thread(...)`，防止 3~5 并发同时推理导致 CPU 抖动或内存尖刺；
4. **MinerU PDF 解析**：优先通过 `httpx.AsyncClient` 调 HTTP API；若回退本地 CLI，则使用 `asyncio.create_subprocess_exec` 异步等待。

### 2.2 `astream_events(version="v2")` → SSE 异步事件桥接

为兼容现有“先 `POST /api/query` 提交得 `task_id`，再 `GET /api/query/stream/{task_id}` 订阅”的前端交互，同时发挥 `astream_events` 的真流式能力，`QueryService` 与 `sse_util.py` 采用 `asyncio.Queue` 桥接：

```mermaid
sequenceDiagram
    participant FE as chat.html
    participant API as FastAPI (/api/query & /stream)
    participant BG as Background asyncio.Task
    participant Graph as QueryGraph.astream_events(v2)
    participant Q as asyncio.Queue (task_id)

    FE->>API: POST /api/query (is_stream=true)
    API->>Q: create_sse_queue(task_id)
    API->>BG: asyncio.create_task(run_query_stream)
    API-->>FE: 200 {task_id, session_id}
    FE->>API: GET /api/query/stream/{task_id}

    BG->>Graph: async for ev in query_graph.astream_events(state, version="v2")
    Graph-->>BG: on_chain_start (rag_subgraph / sql_subgraph / calc_tools ...)
    BG->>Q: put(SSEEvent.PROGRESS, {stage, node, done_list, running_list})
    Q-->>FE: event: progress

    Graph-->>BG: on_chat_model_stream (node=="generate_answer" & content!="" & !tool_call_chunks)
    BG->>Q: put(SSEEvent.DELTA, {delta: chunk.content})
    Q-->>FE: event: delta (实时打字机输出)

    Graph-->>BG: on_chain_end (node in {"final_output_node", "reject_node", "clarify_node"})
    BG->>Q: put(SSEEvent.FINAL, {answer, citations, route_type, session_id})
    Q-->>FE: event: final (收到后主动关闭流)

    Note over BG,Q: finally 兜底: 若未发 FINAL（如运行异常），强制推送 SSEEvent.ERROR 并设置队列回收 TTL
```

**杜绝流式 Bug 的 4 条硬规则**：
1. **工具调用隔离**：在 `on_chat_model_stream` 中仅当 `metadata.get("langgraph_node") == "generate_answer"` **且** `chunk.content` 为非空字符串 **且** `not getattr(chunk, "tool_call_chunks", None)` 时才推送 `DELTA`，彻底防止 `query_analyze` 的 JSON 或 `calc_tools` 调用参数泄漏到前端对话气泡；
2. **三类终态全闭环**：`final_output_node`、`reject_node`、`clarify_node` 均为合法终态节点，三者都会在节点内部完成 MongoDB 历史写入并产出 `{"answer": ..., "citations": ..., "is_final": True}`，外层消费者据此推送 `SSEEvent.FINAL`；
3. **心跳保活**：`sse_generator` 使用 `await asyncio.wait_for(q.get(), timeout=15.0)`，超时时发送 SSE 注释 `: ping\n\n`，防止复杂 SQL + 计算超过网关空闲超时；
4. **异常必终止**：后台任务 `except Exception` 必须向队列写入 `SSEEvent.ERROR`，`sse_generator` 收到 `FINAL` 或 `ERROR` 后立即 `break` 并清理队列，绝不永久挂起。

---

## 3. 多引擎存储契约与数据模型（Schema-First）

### 3.1 PostgreSQL 16（`fin_rag` 数据库）

在现有 `docker/postgres/init.sql` 基础上增量补齐（同时提供 `migrations/001_v1_metrics_and_meta.sql` 兼容已初始化容器）：

#### （1）`fin_meta.doc_registry`（文档注册与幂等表）
```sql
CREATE TABLE IF NOT EXISTS fin_meta.doc_registry (
    doc_id          VARCHAR(64) PRIMARY KEY,
    file_name       VARCHAR(512) NOT NULL,
    file_ext        VARCHAR(16) NOT NULL,
    file_hash       VARCHAR(64) NOT NULL UNIQUE,
    minio_object    VARCHAR(1024),
    doc_category    VARCHAR(32) NOT NULL DEFAULT 'financial_report', -- financial_report|fund_doc|policy|faq|risk_disclosure
    entity_type     VARCHAR(32) NOT NULL DEFAULT 'general',          -- company|fund|policy|general
    entity_code     VARCHAR(64) NOT NULL DEFAULT '',                 -- 兼容原 company_code
    entity_name     VARCHAR(256) NOT NULL DEFAULT '',                -- 兼容原 company_name
    report_year     SMALLINT NOT NULL DEFAULT 0,
    covered_years   SMALLINT[] NOT NULL DEFAULT '{}',
    status          VARCHAR(32) NOT NULL DEFAULT 'processing',       -- processing|completed|failed
    chunk_count     INTEGER NOT NULL DEFAULT 0,
    parent_count    INTEGER NOT NULL DEFAULT 0,
    error_message   TEXT DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_doc_registry_cat_entity
    ON fin_meta.doc_registry (doc_category, entity_code, report_year);
```

#### （2）`fin_data.company_financial_metrics`（V1 固定核心财务指标表，对齐 PRD v1.1 防坑铁律）
```sql
CREATE TABLE IF NOT EXISTS fin_data.company_financial_metrics (
    stock_code      VARCHAR(32) NOT NULL,             -- 股票代码，如 600176.SH 或 600176
    company_name    VARCHAR(128) NOT NULL,            -- 公司简称，如 中国巨石
    report_period   VARCHAR(16) NOT NULL,             -- 强制归一化 YYYY-MM-DD（如 2025-12-31）
    report_year     SMALLINT NOT NULL,                -- 由 report_period 前4位提取
    revenue         NUMERIC(20, 4),                   -- 营业总收入（强制统一换算为：亿元）
    revenue_yoy     NUMERIC(10, 4),                   -- 营收同比增长率（百分比数值，如 15.23 表示 15.23%）
    net_profit      NUMERIC(20, 4),                   -- 净利润/归母净利润（强制统一换算为：亿元）
    net_profit_yoy  NUMERIC(10, 4),                   -- 净利润同比增长率（百分比数值）
    roe             NUMERIC(10, 4),                   -- 净资产收益率（百分比数值）
    pe_ratio        NUMERIC(12, 4),                   -- 市盈率（倍）
    industry        VARCHAR(128) DEFAULT '',          -- 所属行业
    source_unit     VARCHAR(32) DEFAULT '亿元',        -- 原表金额单位（仅审计留痕，库内已统一为亿元）
    extra_metrics   JSONB NOT NULL DEFAULT '{}'::jsonb, -- 未映射扩展列
    doc_id          VARCHAR(64) REFERENCES fin_meta.doc_registry(doc_id) ON DELETE CASCADE,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stock_code, report_period)
);

CREATE INDEX IF NOT EXISTS idx_cfm_year_roe ON fin_data.company_financial_metrics (report_year, roe DESC);
CREATE INDEX IF NOT EXISTS idx_cfm_company_name ON fin_data.company_financial_metrics (company_name);
CREATE INDEX IF NOT EXISTS idx_cfm_doc_id ON fin_data.company_financial_metrics (doc_id);
```
> **权限隔离**：`fin_readonly` 仅拥有 `fin_data` 与 `fin_meta` 的 `SELECT` 权限，且数据库侧强制 `default_transaction_read_only = on` 与 `statement_timeout = '5000ms'`。

#### （3）`fin_meta.company_master` 与 `fin_meta.table_catalog`
- `fin_meta.company_master`：沿用现有结构，Excel 导入时自动按 `stock_code` 执行 `INSERT ... ON CONFLICT (company_code) DO UPDATE` 反哺公司简称与行业；
- `fin_meta.table_catalog`：注册 `fin_data.company_financial_metrics` 的业务语义说明、明确标注 `revenue / net_profit` 统一单位为 **亿元**、`revenue_yoy / net_profit_yoy / roe` 为 **百分比数值（不含%）**、`report_period` 为 **`YYYY-MM-DD`**，并写入最新 3 行样例供 Text-to-SQL 参考。

---

### 3.2 Milvus 2.5.5（`fin_chunks_v1` 集合 Schema）

充分利用已有 Milvus `v2.5.5` 原生能力，单集合承载三路混合检索（Dense + BGE Sparse + Native BM25 中文分词）：

| 字段名 | 类型 | 约束 / 参数 | 用途 |
| :--- | :--- | :--- | :--- |
| `chunk_id` | `VARCHAR(64)` | `is_primary=True` | 子块/摘要唯一 ID |
| `doc_id` | `VARCHAR(64)` | 建倒排索引 | 按文档幂等删除与级联清理 |
| `parent_id` | `VARCHAR(64)` | 必填 | 回查 MongoDB `parent_docs` 的关联键 |
| `doc_category` | `VARCHAR(32)` | `financial_report\|fund_doc\|policy\|faq\|risk_disclosure` | 一级文档分类过滤 |
| `entity_type` | `VARCHAR(32)` | `company\|fund\|policy\|general` | 泛化主体类型 |
| `entity_code` | `VARCHAR(64)` | 空串表示无代码 | 股票/基金代码精确过滤 |
| `entity_name` | `VARCHAR(256)` | 标量 | 实体标准名称（供引用展示与兜底匹配） |
| `report_year` | `INT16` | 默认 `0` | 文档归属年份 |
| `covered_years` | `ARRAY<INT16>` | `max_capacity=20` | 覆盖年份数组，支持 `array_contains_any` 防止跨年对比漏召回 |
| `chunk_type` | `VARCHAR(32)` | `text\|table_summary\|chart_summary` | 区分正文子块、表格摘要与图表摘要 |
| `source_file` | `VARCHAR(512)` | 标量 | 原始文件名（引用溯源） |
| `page_num` | `INT16` | 默认 `0` | 页码（无法提取时为 `0`） |
| `section_title` | `VARCHAR(512)` | 标量 | 所属 Markdown 标题路径 |
| `content` | `VARCHAR(16384)` | `enable_analyzer=True, analyzer_params={"type": "chinese"}` | 子块/摘要文本（严格控制 ≤ 4000 字，杜绝 65535 字节超限）+ BM25 输入源 |
| `dense_vector` | `FLOAT_VECTOR` | `dim=1024`, 索引 `AUTOINDEX` / `COSINE` | BGE-M3 稠密语义向量 |
| `sparse_vector` | `SPARSE_FLOAT_VECTOR` | 索引 `SPARSE_INVERTED_INDEX` / `IP` | BGE-M3 神经稀疏向量 |
| `bm25_sparse` | `SPARSE_FLOAT_VECTOR` | `Function(FunctionType.BM25, input="content", output="bm25_sparse")`, 索引 `BM25` | Milvus 2.5 原生 BM25 中文精确词面匹配（专克股票代码、基金份额、会计科目） |

> **幂等红线**：写入前仅执行 `client.delete(collection_name="fin_chunks_v1", filter=f'doc_id == "{doc_id}"')`，严禁调用 `drop_collection()`。

---

### 3.3 MongoDB 7（`fin_rag` 库）、Redis 7 与 MinIO 契约

- **MongoDB `parent_docs`**（复用 `utils/docstore_util.py`）：
  - 唯一索引 `parent_id`，二级索引 `doc_id`；
  - 文档字段：`parent_id`, `doc_id`, `doc_category`, `block_type`（`text_parent` | `full_table` | `chart_detail`）, `entity_code`, `entity_name`, `report_year`, `covered_years`, `source_file`, `section_title`, `page_num`, `content`（完整父章节或完整未切断 HTML/Markdown 表格，无 65KB 限制）。
- **MongoDB `chat_message`**（复用 `utils/mongo_history_util.py`）：
  - 索引 `(session_id, ts)`；保留多轮对话与 `citations`、`entity_codes`、`entity_names`、`route_type`。
- **Redis 7**（升级 `utils/task_util.py`）：
  - Key：`finrag:task:{task_id}`（Hash 字段：`status`, `running_list`, `done_list`, `durations`, `result`, `error`，统一设置 `EXPIRE 86400` 防止内存泄漏）；
  - 当测试环境未连 Redis 时自动降级到内存字典（便于离线 `pytest`）。
- **MinIO（`finance-rag-files` 桶）**：
  - 原始上传文件：`raw/{doc_id}/{original_filename}`
  - 提取的金融图表：`images/{doc_id}/{image_name}`

---

## 4. 导入工作流（Import Graph）与 Claim-Check 轻量 State（约束 ③）

### 4.1 Claim-Check 轻量 `ImportGraphState` 定义

**核心原则**：State 中**只存放标量元数据 + 文件/产物路径 + 统计计数**，单个 State 快照体积控制在 **< 2 KB**，绝不向 State 写入全量 Markdown、chunks 列表或向量数组。

```python
class ImportGraphState(TypedDict, total=False):
    # 任务与幂等标识
    task_id: str
    doc_id: str
    file_hash: str
    overwrite: bool

    # 路径与 Claim-Check 工件指针（仅传路径/对象名，不传大对象）
    raw_file_path: str            # 本地原始文件临时路径
    file_name: str                # 原始文件名
    file_ext: str                 # .pdf | .md | .xlsx | .xls | .csv
    minio_object: str             # MinIO raw/{doc_id}/{file_name}
    work_dir: str                 # 本地任务工作目录 temp_data/{doc_id}/
    md_file_path: str             # MinerU 转换或原生 MD 路径
    enriched_md_path: str         # 注入图片 VLM 摘要后的 MD 路径
    chunks_jsonl_path: str        # 切分后子块 JSONL 文件路径（每行 1 个子块 dict）
    vectors_artifact_path: str    # 向量化产物路径（.jsonl 或 .npz + 元数据索引）

    # 泛化金融元数据（metadata_tag_node 产出）
    requested_category: str       # 用户上传时选择的分类，默认 "auto"
    doc_category: str             # financial_report | fund_doc | policy | faq | risk_disclosure
    entity_type: str              # company | fund | policy | general
    entity_code: str
    entity_name: str
    report_year: int
    covered_years: List[int]

    # 路由控制与执行结果摘要
    route_branch: str             # pdf | md | excel | faq_table | skip | error
    skip_reason: str
    parent_count: int
    chunk_count: int
    sql_rows_upserted: int
    status: str                   # processing | completed | skipped | failed
    error_message: str
```

### 4.2 导入工作流拓扑图与节点契约

```mermaid
flowchart TD
    Start(["__start__"]) --> Router["file_router<br/>校验格式 + SHA256去重 + 覆盖级联清理<br/>+ 上传MinIO + 创建work_dir"]

    Router -->|"skip / error"| End(["__end__"])
    Router -->|"pdf"| Pdf2Md["pdf_to_md_node<br/>MinerU异步解析 -> 写md_file_path"]
    Pdf2Md --> MdImg["md_img_node<br/>图表传MinIO + VLM指标摘要 -> 写enriched_md_path"]
    Router -->|"md"| MdImg

    Router -->|"faq_table (FAQ类Excel/CSV)"| FaqConv["excel_to_faq_md<br/>转为标准化Q-A Markdown -> 写md_file_path"]
    FaqConv --> MetaTag

    MdImg --> MetaTag["metadata_tag_node<br/>读前文样本+文件名 -> Pydantic抽取分类/主体/年份"]
    MetaTag --> Split["table_summary_and_split_node<br/>正文父子切分 + 表格不切断与摘要<br/>父块/原表直写MongoDB; 子块写chunks_jsonl_path"]
    Split --> Embed["bge_embedding_node<br/>流式分批BGE-M3编码 -> 写vectors_artifact_path"]
    Embed --> MilvusIn["import_milvus_node<br/>按doc_id幂等删除后批量写入Milvus<br/>+ 更新doc_registry + 清理work_dir"]
    MilvusIn --> End

    Router -->|"excel (财务指标Excel/CSV)"| ExcelSql["excel_sql_loader<br/>编码识别 + 核心列映射 + 统一换算亿元 + YYYY-MM-DD<br/>UPSERT入PG固定表 + 更新table_catalog/company_master/doc_registry"]
    ExcelSql --> End
```

### 4.3 关键导入节点实现规格
1. **`file_router`**：
   - 计算 SHA-256；查 `fin_meta.doc_registry`：
     - 存在且 `overwrite=False` → 设 `route_branch="skip", status="skipped"`；
     - 存在且 `overwrite=True` → 复用或替换旧 `doc_id`，先级联清理 Milvus/MongoDB/PG 关联数据；
   - 根据 `file_ext` 与 `requested_category` 分流：`.xlsx/.xls/.csv` 且 `requested_category == "faq"` 走 `faq_table`，否则走 `excel`；`.pdf` 走 `pdf`；`.md` 走 `md`。
2. **`table_summary_and_split_node`（统一切分 + 表格不切断）**：
   - 使用 BeautifulSoup + 正则同时识别 HTML `<table>`（含带属性 `<table ...>`）与原生 Markdown 表格块；
   - **完整表格**：整张表作为独立 `full_table` 文档直接批量 `upsert` 写入 MongoDB `parent_docs`（分配唯一 `parent_id`）；同时注入 `entity_name + report_year + section_title` 调用 LLM 生成 150~300 字结构化检索摘要（包含关键科目名、覆盖年份、单位），作为一个 `table_summary` 子块写入 `chunks_jsonl_path`；
   - **非表格正文**：按 Markdown 标题（`# / ## / ###`）切分为父块（目标 1200~2000 字，写入 MongoDB `parent_docs`），父块内再按 450 字（overlap 80 字）切为 `text` 子块写入 `chunks_jsonl_path`（携带 `parent_id`、估算/提取的 `page_num` 与全部文档元数据）。
3. **`excel_sql_loader`（对接 `tools/excel_cleaner.py`）**：
   - 编码检测：`charset-normalizer` 自动识别 UTF-8 / UTF-8-BOM / GBK / GB18030；
   - 列名映射：内置别名词典映射 `stock_code`, `company_name`, `report_period`, `revenue`, `revenue_yoy`, `net_profit`, `net_profit_yoy`, `roe`, `pe_ratio`, `industry`，未命中列存入 `extra_metrics`；
   - **金额统一换算为亿元**：自动从表头（如 `营业总收入(元)` / `净利润(万元)`）或数值量级+元数据识别原单位并存入 `source_unit`，统一按规则换算为亿元（元 ÷ `1e8`，万元 ÷ `1e4`）；
   - **报告期归一化**：支持 `2025年报` → `2025-12-31`、`2026三季报` → `2026-09-30`、`2025半年报/中报` → `2025-06-30`、`2025一季报` → `2025-03-31`、`20251231` → `2025-12-31`，统一写入 `YYYY-MM-DD`，并提取 `report_year`；
   - 批量 `UPSERT` 写入 `fin_data.company_financial_metrics`，同步刷新 `fin_meta.company_master` 与 `fin_meta.table_catalog`。
4. **临时工件清理**：`import_milvus_node` / `excel_sql_loader` 完成后在 `finally` 中根据配置 `CLEANUP_TEMP_DIR=true` 清理 `work_dir`（失败时保留现场方便排查）。

---

## 5. 检索工作流（Query Graph）：5 态路由与对称子图（约束 ① & ⑤）

### 5.1 `QueryGraphState` 定义（严格防并行覆盖）

```python
RouteType = Literal["rag_only", "sql_only", "hybrid", "clarify", "reject"]

class QueryGraphState(TypedDict, total=False):
    # 请求与会话标识
    session_id: str
    task_id: str
    original_query: str
    is_stream: bool

    # query_analyze 输出
    history: List[Dict[str, Any]]
    rewritten_query: str
    route_type: RouteType
    entity_codes: List[str]
    entity_names: List[str]
    years: List[int]
    doc_categories: List[str]
    reject_reason: str
    clarify_question: str

    # RAG 支路输出（仅 rag_subgraph 写入）
    rag_parent_blocks: List[Dict[str, Any]]    # 已回表去重的父块/完整表格列表
    rag_top_score: float                       # Rerank 最高分（用于审计与日志）

    # SQL 支路输出（仅 sql_subgraph 写入）
    generated_sql: str
    sql_result_rows: List[Dict[str, Any]]
    sql_columns: List[str]
    sql_error: str

    # context_merge_node 输出
    has_valid_evidence: bool
    evidence_blocks: List[Dict[str, Any]]      # 最终入选的原子块列表
    citations: List[Dict[str, Any]]            # 结构化溯源列表（供 API/前端渲染）
    system_prompt: str
    context_prompt: str

    # generate_answer <-> calc_tools ReAct 循环状态
    messages: Annotated[List[BaseMessage], add_messages]
    tool_call_count: int

    # 终态输出（final_output_node / reject_node / clarify_node 写入）
    answer: str
    is_final: bool
```

> **并行写入隔离红线**：`rag_subgraph` 只返回 `{"rag_parent_blocks": ..., "rag_top_score": ...}`，`sql_subgraph` 只返回 `{"generated_sql": ..., "sql_result_rows": ..., "sql_columns": ..., "sql_error": ...}`，两者键集合**严格互斥**，绝不返回全量 `state`。

### 5.2 5 态路由与对称子图精确拓扑（Mermaid）

```mermaid
flowchart TD
    Start(["__start__"]) --> Analyze["query_analyze<br/>读Mongo历史 + 查company_master + 注入当前日期<br/>Pydantic输出: route_type / rewritten_query / 实体 / 年份"]

    %% 5 态条件边
    Analyze -->|"route_type == reject"| Reject["reject_node<br/>合规/无据拒答 + 写Mongo历史 + is_final=True"] --> End(["__end__"])
    Analyze -->|"route_type == clarify"| Clarify["clarify_node<br/>主动反问澄清 + 写Mongo历史 + is_final=True"] --> End

    Analyze -->|"route_type == rag_only"| RagOnly["rag_subgraph<br/>(封装子图: 编码→混合检索+降级→精排阈值→Mongo回表)"]
    Analyze -->|"route_type == sql_only"| SqlOnly["sql_subgraph<br/>(封装子图: 读Catalog→生成SQL→sqlglot审计→PG只读+1次自愈)"]
    Analyze -->|"route_type == hybrid"| HybridDispatch["hybrid_dispatch<br/>(对称并行分发虚拟节点)"]

    %% hybrid 模式下的严格 1 跳对称并行（杜绝 context_merge 触发两次）
    HybridDispatch --> RagHyb["rag_subgraph_hybrid<br/>(复用同套 RAG 子图)"]
    HybridDispatch --> SqlHyb["sql_subgraph_hybrid<br/>(复用同套 SQL 子图)"]

    RagOnly --> Merge["context_merge_node<br/>原子块预算拼装 + 证据充分性校验 + 口径冲突Prompt注入"]
    SqlOnly --> Merge
    RagHyb --> Merge
    SqlHyb --> Merge

    Merge -->|"has_valid_evidence == False"| Reject
    Merge -->|"has_valid_evidence == True"| Gen["generate_answer<br/>LLM推理 (绑定 calc_tools, 流式产出终态DELTA)"]

    Gen -->|"有 tool_calls 且 tool_call_count < 5"| Calc["calc_tools_node<br/>执行Decimal计算工具 + tool_call_count += 1"]
    Calc --> Gen

    Gen -->|"无 tool_calls 或 tool_call_count >= 5"| Final["final_output_node<br/>提取终态答案 + 写Mongo历史 + is_final=True"]
    Final --> End
```

> **为什么这样设计彻底消灭了“节点执行两次”的 LangGraph 陷阱？**  
> - `rag_only` 和 `sql_only` 都是**单路直连** `context_merge_node`，不存在多路不同深度汇合；
> - `hybrid` 模式下，`hybrid_dispatch` 并行发往两个**封装好的单跳 Compiled Subgraph**（`rag_subgraph_hybrid` 与 `sql_subgraph_hybrid`），在主图 Pregel 调度视角下两支路深度均为 **1 跳**，必在同一 Superstep 完成，从而确保 `context_merge_node` **严格且仅执行 1 次**！

### 5.3 核心子图与工具详细设计

#### （1）`query_analyze`（Pydantic 强类型结构化输出）
```python
class QueryAnalysisOutput(BaseModel):
    route_type: Literal["rag_only", "sql_only", "hybrid", "clarify", "reject"]
    rewritten_query: str = Field(..., description="结合历史对话消解指代后的完整独立问题")
    entity_codes: List[str] = Field(default_factory=list, description="对齐后的标准股票/基金代码")
    entity_names: List[str] = Field(default_factory=list, description="标准公司/基金/法规名称")
    years: List[int] = Field(default_factory=list, description="涉及年份列表，支持跨年如 [2024, 2025]")
    doc_categories: List[str] = Field(default_factory=list, description="限定的文档分类，空表示不限")
    clarify_question: str = Field("", description="仅 route_type=clarify 时必填，清晰反问缺失的主体/年份/份额")
    reject_reason: str = Field("", description="仅 route_type=reject 时必填，说明触发的合规原因")
```
- **5 态路由判定准则**（写入 `query_prompt.py`）：
  - `reject`：索要具体股票买卖点/荐股、预测未来股价涨跌、要求承诺保本或收益率、诱导修改/删除数据库；
  - `clarify`：缺少关键实体或年份且历史对话中无法推断（如无上下文时直接问“去年净利润是多少？”、“这款债券基金申购费多少？”）；
  - `sql_only`：纯面向多公司财务指标表的排名、筛选、对比统计（如“ROE 排名前 5 的公司”“筛选营收同比 > 20% 且 PE < 20 的公司”）；
  - `rag_only`：年报正文/附注分析、单公司详细财报解读、基金资料概要、政策法规条款、用户 FAQ、风险揭示；
  - `hybrid`：同时涉及多公司指标表排名/筛选 + 年报/基金文本归因解释，或需要交叉核对指标表与官方年报。

#### （2）`rag_subgraph`（单次编码 + 三路混合 + 标量降级 + 绝对阈值 + MongoDB 回表）
1. **单次编码**：调用 `generate_bge_m3_hybrid_vectors([rewritten_query], is_query=True)` 一次获得 `dense` + `sparse`；
2. **Milvus 2.5 三路混合检索 + 三级标量过滤降级**：
   - Level 1（严格）：`entity_code in [...] and array_contains_any(covered_years, [...]) and doc_category in [...]`；
   - Level 2（放宽年份/分类）：若 Level 1 召回 `< 3` 条，仅保留 `entity_code` 过滤重试；
   - Level 3（全局语义兜底）：若仍 `< 3` 条，取消标量过滤执行全局三路混合检索（`limit=15`）；
3. **精排与绝对阈值防线（`bge_rerank_node`）**：
   - 使用 `FlagReranker` 计算 `(rewritten_query, content)` 归一化得分（`normalize=True` 映射到 `[0, 1]`）；
   - **强制绝对最低阈值**：直接丢弃 `score < 0.35`（可配置 `RERANK_MIN_SCORE=0.35`）的结果，不设保底硬塞垃圾文档，确保无相关资料时能准确触发 `reject_node`；
   - 保留 Top-K（默认 `top_k=6`）并结合断崖截断去尾噪；
4. **MongoDB Parent 回表与去重（`parent_hydrate_node`）**：
   - 收集精排后命中的 `parent_id` 列表，调用 `get_parent_docs_by_ids(parent_ids)` 一次性批量回表；
   - 按 `parent_id` 去重，保留该父块对应子块的最高 Rerank 得分作为该原子块优先级排序分。

#### （3）`sql_subgraph`（`sqlglot` 四重安全审计 + 1 次自愈重试）
1. 从 `fin_meta.table_catalog` 读取 `fin_data.company_financial_metrics` 的 DDL、字段中文含义、统一单位（亿元/%）、归一化日期说明与前 3 行样例；
2. LLM 生成单条 PostgreSQL `SELECT` 语句；
3. **`tools/sql_guard.py`（基于 `sqlglot`）四重拦截**：
   - ① 解析为 PostgreSQL AST，**仅允许恰好 1 条语句**（拦截分号多语句注入）；
   - ② 根节点必须为 `exp.Select` / `exp.Union`（拦截 `DROP/DELETE/UPDATE/INSERT/ALTER/COPY/CREATE` 及任意写操作）；
   - ③ 禁止访问 `pg_catalog`、`information_schema`、`fin_meta` 以外敏感系统表，默认限定查询 `fin_data.*`；
   - ④ 若 AST 无 `LIMIT` 且非纯聚合单行查询，自动改写 AST 注入 `LIMIT 100`；
4. 使用 `StorageClients.get_pg_readonly_engine()`（`fin_readonly` 账号 + `statement_timeout=5000ms`）执行；
5. **1 次报错自愈**：若执行抛 SQL 语法/列名错误，将错误消息 + 原 SQL 回传 LLM 修正 1 次并重新走 `sql_guard` 审计执行；若仍失败则记录 `sql_error` 并返回空 `sql_result_rows=[]`（不崩溃主图）。

#### （4）`calc_tools`（`Decimal` 高精度金融计算沙箱，上限 5 轮）
严禁使用 `eval()` / `exec()`。在 `tools/calc_tools.py` 中通过 LangChain `@tool` 封装 5 个确定性工具（内部全部基于 `decimal.Decimal` 与 `simpleeval` 受限求值，保留 4 位小数并返回带单位字符串）：
- `calc_expression(expression: str)`：基于 `simpleeval`（仅开放 `+ - * / ()` 与 `abs/round/min/max`）计算安全算术式；
- `calc_yoy_growth(current_value: str, previous_value: str)`：计算同比增长率 `(curr - prev) / abs(prev) * 100%`（含分母为 0 校验）；
- `calc_qoq_growth(current_value: str, previous_value: str)`：计算环比增长率；
- `calc_ratio(numerator: str, denominator: str, as_percent: bool = True)`：计算毛利率、净利率、占比、资产负债率等比率；
- `unit_convert(value: str, from_unit: str, to_unit: str)`：在 `元`、`万元`、`亿元` 之间做精确 `Decimal` 换算。

**防死循环熔断**：每次经过 `calc_tools_node` 递增 `tool_call_count`；当 `tool_call_count >= 5` 时条件边强制停止工具调用，要求 LLM 基于已有计算结果直接进入 `final_output_node` 给出终态答复。

---

## 6. 原子块上下文拼装与口径冲突 Prompt 规范（约束 ④）

### 6.1 原子块（Atomic Evidence Block）拼装算法（`tools/context_assembler.py`）

为了彻底杜绝“上下文超长截断把财务表格腰斩成半张残表”的问题，`context_merge_node` 采用 **原子块不可分割拼装算法**：

1. **数据结构**：
```python
class AtomicEvidenceBlock(BaseModel):
    citation_id: str          # 如 "SQL1" 或 "来源1"
    block_type: Literal["sql_table", "full_table", "text_parent", "chart_detail"]
    priority: int             # 优先级: sql_table(100) > full_table(80) > chart_detail(70) > text_parent(60)
    score: float              # Rerank 分数（SQL 固定 1.0）
    source_file: str
    entity_name: str
    period_label: str         # 如 "2025年报" / "2025-12-31"
    page_num: int
    content: str              # 完整原子内容（绝不在中途切片）
    char_len: int
```
2. **贪心预算入选策略（默认总上下文预算 `MAX_CONTEXT_CHARS = 14000`）**：
   - 将 SQL 结果转为清晰 Markdown 表格作为一个完整 `sql_table` 原子块（若 SQL 行数较多，在 `sql_guard` 层已限制最多 100 行，拼装层最多展示前 50 行并注明总行数）；
   - 将所有候选块按 `(priority DESC, score DESC)` 排序；
   - 遍历候选块：
     - 若 `used_chars + block.char_len <= MAX_CONTEXT_CHARS`：整块入选；
     - 若单块超大（例如单张超大年报附注表超过剩余预算，但当前尚无任何同类核心表格入选且总量不超过硬上限 `18000`）：允许作为唯一大块保底入选；否则**整块跳过**，继续考察后续较小的块；
     - **铁律**：永远不对 `block.content` 做 `content[:N]` 截断！
3. **标准化 XML 证据格式**：
```xml
<evidence id="SQL1" type="结构化财务指标表" table="fin_data.company_financial_metrics" note="金额统一为亿元，比率/增速为百分比数值">
| stock_code | company_name | report_period | revenue(亿元) | revenue_yoy(%) | net_profit(亿元) | roe(%) | pe_ratio |
| ... | ... | ... | ... | ... | ... | ... | ... |
</evidence>

<evidence id="来源1" type="完整财务表格" file="中国巨石2025年年度报告.pdf" entity="中国巨石" year="2025" page="12" section="主要会计数据和财务指标">
...完整未切断表格...
</evidence>
```

### 6.2 金融口径冲突裁决与合规 Prompt 规范（写入 `prompt/query_prompt.py`）

在 `generate_answer` 的 System Prompt 中显式固化以下 **6 条金融口径冲突铁律 + 合规溯源规范**：

1. **【合并 vs 母公司口径】**：上市公司财务数据默认优先采用**合并报表**口径；仅当用户明确询问“母公司报表”时才引用母公司数据，回答中须显式注明口径。
2. **【利润指标细分禁止混用】**：严格区分 **营业总收入 / 营业收入**、**归属于上市公司股东的净利润（归母净利润）**、**归母扣非净利润** 与 **净利润（含少数股东损益）**；严禁张冠李戴，给出数字时必须带全指标名称。
3. **【单季 vs 年初至报告期末累计】**：阅读季报（如三季报）时，严格区分 **本报告期（单季度，如 7–9 月）** 与 **年初至报告期末（累计，如 1–9 月）**，回答时必须标明期间口径。
4. **【追溯调整 / 重述数裁决】**：若不同年度报告对同一历史年份披露了不同数值（如 2025 年报中的“2024 年调整后数”与 2024 年原报不一致），**优先采用最新披露报告的追溯调整后数据**，并用一句话简要注明“因会计政策变更/追溯重述存在口径差异”。
5. **【官方 PDF 原文 vs SQL 汇总指标表裁决】**：在 `hybrid` 模式下若官方年报/季报原文与 SQL 汇总表存在四舍五入或统计口径差异，**以官方披露 PDF 公告原文为准**，同时客观附注 SQL 指标表口径数据供核对，严禁隐瞒差异或强行拼凑。
6. **【单位核对与强制工具计算】**：严禁心算跨期增速、占比与单位换算。年报正文常见单位为“元”，SQL 表已统一为“亿元”，在跨源比较或计算前**必须先调用 `unit_convert` 统一单位**，再调用 `calc_*` 工具计算；输出中每一个财务数字必须同时标注**单位**与**来源编号（如 `[来源1]`、`[SQL1]`）**。
7. **【合规与免责底线】**：严禁超出 `<evidence>` 编造任何未出现的数据或政策条文；涉及股票分析、基金产品或投资咨询的回答，末尾统一附带简短免责声明（“*注：以上信息均整理自已导入的公开金融资料与指标数据，仅供参考，不构成任何投资建议。市场有风险，投资需谨慎。*”）；若证据中涉及基金风险等级或风险揭示条款，须在回答中简洁提示。

---

## 7. API 接口契约、级联删除与前端改造规格

### 7.1 单一 FastAPI 服务（`main.py`，端口 `8002`）

| 端点 | 方法 | 请求 / 参数 | 响应模型 |
| :--- | :---: | :--- | :--- |
| `/` , `/chat` , `/import` | `GET` | — | 托管 `front/chat.html` 与 `front/import.html` |
| `/api/health` | `GET` | — | `{status, dependencies: {milvus, mongo, postgres, redis, minio}}` |
| `/api/import/upload` | `POST` | `multipart/form-data`: `file`, `doc_category="auto"`, `overwrite=false` | `UploadResponse {message, task_id}` |
| `/api/import/tasks/{task_id}` | `GET` | Path `task_id` | `TaskStatusResponse {status, done_list, running_list, durations, error_message?}` |
| `/api/documents` | `GET` | Query `doc_category?` | `{total, items: [DocumentItem...]}` |
| `/api/documents/{doc_id}` | `DELETE` | Path `doc_id` | `{message, doc_id, deleted: {milvus, mongo_parents, pg_metrics, minio}}` |
| `/api/query` | `POST` | `QueryRequest {query, session_id?, is_stream}` | `QueryResponse`（同步）或 `StreamSubmitResponse`（流式） |
| `/api/query/stream/{task_id}` | `GET` | Path `task_id` | `text/event-stream`（`progress` / `delta` / `final` / `error`） |
| `/api/history/{session_id}` | `GET` | Path `session_id`, Query `limit=20` | `HistoryResponse {session_id, items}` |
| `/api/history/{session_id}` | `DELETE` | Path `session_id` | `{message, deleted_count}` |

### 7.2 跨库级联删除容错顺序（`document_service.py`）
执行 `DELETE /api/documents/{doc_id}` 或 `overwrite=True` 清理旧版时，严格按以下顺序（均要求幂等，单项为空不报错）：
1. **Milvus**：`delete(collection="fin_chunks_v1", filter=f'doc_id == "{doc_id}"')`；
2. **MongoDB**：`delete_parent_docs_by_doc_id(doc_id)`；
3. **PostgreSQL 指标表**：`DELETE FROM fin_data.company_financial_metrics WHERE doc_id = :doc_id`；
4. **MinIO**：删除 `raw/{doc_id}/` 与 `images/{doc_id}/` 前缀下对象；
5. **PostgreSQL 注册表**：最后删除 `fin_meta.doc_registry` 记录（若前 4 步某步失败则保留注册记录并标记错误日志，便于重试清理）。

### 7.3 前端轻量改造清单（`front/chat.html` & `front/import.html`）
- **统一相对路径**：所有 `fetch` / `EventSource` 地址改为相对路径（如 `/api/query`、`/api/import/upload`），消除端口硬编码与跨域；
- **顶栏导航**：两页统一标题为“金融知识库智能问答系统”，顶栏增加“智能问答”↔“知识库管理”跳转按钮；
- **`import.html`**：增加 `doc_category` 下拉框、`overwrite` 复选框及底部“已入库文档列表 + 删除按钮”；
- **`chat.html`**：监听 `progress` 事件实时刷新“思考/检索/查表/计算”状态胶囊；监听 `delta` 渲染流式文本；监听 `final` 结束流并在气泡底部渲染 `<details>` 可折叠“参考来源”列表；监听 `error` 友好提示并恢复输入按钮可用。
