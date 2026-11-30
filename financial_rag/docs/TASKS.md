# 金融数据库智能问答系统（Financial RAG）V1 施工任务清单（TASKS）

> **配套文档**：[PRD.md](./PRD.md)（v1.1）· [DESIGN.md](./DESIGN.md)（v1.0）· [AGENTS.md](../AGENTS.md)  
> **执行规范**：严格遵循 **“一任务一新会话 → 先 Plan → 写单测 → 实现 → 终端验证全绿 → Git Commit”** 的微循环推进；每个原子任务控制在 1~4 个文件内，禁止越界修改无关模块。

---

## 进度总览（6 个里程碑 · 16 个原子任务）

| 里程碑 | 目标 | 包含任务 |
| :--- | :--- | :--- |
| **M0：基座对齐** | 异步 `BaseNode`、PG 固定表 DDL、Redis/SSE 异步底座、Milvus 泛化与 DAO | T-01 ~ T-03 |
| **M1：纯逻辑与安全工具（TDD 先行）** | Excel 归一化清洗、`sqlglot` 审计、`Decimal` 计算沙箱、原子块拼装与 Prompt 集中管理 | T-04 ~ T-07 |
| **M2：导入工作流（Import Graph）** | Claim-Check 轻量 State、非结构化节点、Excel/FAQ 节点、导入主图集成 | T-08 ~ T-10 |
| **M3：检索工作流（Query Graph）** | 5 态 `query_analyze`、`rag_subgraph`、`sql_subgraph`、对称汇合与计算/SSE 闭环 | T-11 ~ T-13 |
| **M4：统一 FastAPI 服务** | 单一应用（`:8002`）、`astream_events` 桥接、文档列表与跨库级联删除 | T-14 ~ T-15 |
| **M5：前端轻量改造与端到端验收** | `chat.html` / `import.html` 改造 + 真实 PDF/Excel 跑完 PRD 7.1 全部验收项 | T-16 |

---

## M0：工程基座对齐与数据访问层

### [ ] T-01：PostgreSQL 固定表 DDL 与元数据 DAO 搭建
- **前置依赖**：无
- **涉及文件**（3 个）：
  - `[MODIFY]` `financial_rag/docker/postgres/init.sql`
  - `[NEW]` `financial_rag/docker/postgres/migrations/001_v1_metrics_and_meta.sql`
  - `[NEW]` `financial_rag/storage/pg_repository.py`
- **实现要点**：
  1. 按 `DESIGN.md` 第 3.1 节补齐 `fin_meta.doc_registry` 泛化字段与 `fin_data.company_financial_metrics` 固定表（主键 `(stock_code, report_period)`，金额亿元，含 `revenue_yoy`、`net_profit_yoy`、`source_unit`、`extra_metrics`），并确保 `fin_readonly` 具备只读权限；
  2. 在 `pg_repository.py` 封装 `doc_registry` 增删查改、`company_master` 批量 upsert、`table_catalog` 注册读取、`company_financial_metrics` 批量 upsert 与按 `doc_id` 删除。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_pg_repository.py -v`（离线 Mock + 可选 PG 集成验证全绿）。

---

### [ ] T-02：全异步 `BaseNode` + Redis 任务状态 + `asyncio.Queue` SSE 改造
- **前置依赖**：无
- **涉及文件**（4 个）：
  - `[MODIFY]` `financial_rag/processor/base_node.py`
  - `[MODIFY]` `financial_rag/utils/task_util.py`
  - `[MODIFY]` `financial_rag/utils/sse_util.py`
  - `[NEW]` `financial_rag/tests/test_async_infra.py`
- **实现要点**：
  1. 将 `BaseNode.__call__` 与 `process()` 升级为 `async def`，内部任务状态读写使用 `asyncio.to_thread`；
  2. `task_util.py` 对齐 V1 节点中文映射表并接入 Redis Hash 存储（`TTL=86400s`，无 Redis 时自动降级内存字典便于单测）；
  3. `sse_util.py` 升级为 `asyncio.Queue`，支持心跳 `: ping\n\n` 与 `FINAL`/`ERROR` 自动收尾释放队列。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_async_infra.py -v` 全绿（覆盖异步节点耗时追踪、SSE 终态自动退出与异常释放）。

---

### [ ] T-03：Milvus 2.5 集合 Schema 初始化与混合检索工具泛化
- **前置依赖**：无
- **涉及文件**（3 个）：
  - `[NEW]` `financial_rag/storage/milvus_schema.py`
  - `[MODIFY]` `financial_rag/utils/milvus_util.py`
  - `[NEW]` `financial_rag/tests/test_milvus_util.py`
- **实现要点**：
  1. `milvus_schema.py` 实现 `ensure_fin_chunks_collection()`（含 `dense_vector(1024)` + `sparse_vector` + 原生 `FunctionType.BM25` 中文分词器 + 泛化标量与 `covered_years(ARRAY<INT16>)`）及 `upsert_doc_chunks(doc_id, rows)`（先按 `doc_id` 删除再插入，**严禁 `drop_collection`**）；
  2. `milvus_util.py` 将 `build_financial_filter` 升级为支持 `entity_codes`、`years`（`array_contains_any`）、`doc_categories`（向下兼容 `company_codes` 参数别名）。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_milvus_util.py -v` 全绿（覆盖过滤表达式生成、三路请求组装与幂等写入 Mock 验证）。

---

## M1：核心纯逻辑工具与 Prompt 治理（全离线 TDD 先行）

### [ ] T-04：Excel / CSV 财务指标清洗与强制归一化工具
- **前置依赖**：无
- **涉及文件**（2 个）：
  - `[NEW]` `financial_rag/tools/excel_cleaner.py`
  - `[NEW]` `financial_rag/tests/test_excel_cleaner.py`
- **实现要点**：
  1. 支持 `.xlsx` / `.xls` / `.csv` 读取与 `charset-normalizer` 自动编码检测（UTF-8 / GBK）；
  2. 实现中文列名别名映射（股票代码/简称/报告期/营收/营收同比/净利润/净利同比/ROE/PE/行业），其余列自动装入 `extra_metrics`；
  3. **强制归一化**：金额（元/万元/亿元）统一换算为**亿元**并留痕 `source_unit`；报告期（`2025年报`/`2026三季报`/`20251231` 等）强制归一化为 `YYYY-MM-DD`；清洗千分位逗号、括号负数 `(1,234)`、百分号 `%` 与横杠空值 `-`。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_excel_cleaner.py -v` 全绿（至少覆盖元/万元/亿元混输换算、4 种报告期格式归一化、括号负数与 GBK CSV）。

---

### [ ] T-05：`sqlglot` 四重只读 SQL 审计器
- **前置依赖**：无
- **涉及文件**（2 个）：
  - `[NEW]` `financial_rag/tools/sql_guard.py`
  - `[NEW]` `financial_rag/tests/test_sql_guard.py`
- **实现要点**：
  1. 使用 `sqlglot` 解析 PostgreSQL 方言 AST；
  2. 严格拦截多语句分号注入、所有非 `SELECT` 语句（`DROP/DELETE/UPDATE/INSERT/ALTER/COPY`）、系统表访问（`pg_catalog`/`information_schema`）及越权 Schema；
  3. 非纯聚合查询且无 `LIMIT` 时自动改写 AST 补齐 `LIMIT 100`。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_sql_guard.py -v` 全绿（覆盖正常排名/筛选 SQL 自动补 LIMIT + 10+ 种注入/越权攻击全部抛出 `SqlSecurityError`）。

---

### [ ] T-06：`Decimal` 高精度金融计算沙箱（`calc_tools`）
- **前置依赖**：无
- **涉及文件**（2 个）：
  - `[NEW]` `financial_rag/tools/calc_tools.py`
  - `[NEW]` `financial_rag/tests/test_calc_tools.py`
- **实现要点**：
  1. 封装 5 个 LangChain `@tool`：`calc_expression`（基于 `simpleeval` 白名单）、`calc_yoy_growth`、`calc_qoq_growth`、`calc_ratio`、`unit_convert`（元/万元/亿元互转）；
  2. 全程使用 `decimal.Decimal` 杜绝浮点误差，显式处理除零与非法表达式（严禁 `eval()`）。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_calc_tools.py -v` 全绿（含浮点精度陷阱用例、除零校验与注入拦截）。

---

### [ ] T-07：原子块上下文拼装器 + 统一 Prompt 与 Pydantic 输出模型
- **前置依赖**：无
- **涉及文件**（4 个实现 + 1 个单测）：
  - `[NEW]` `financial_rag/tools/context_assembler.py`
  - `[NEW]` `financial_rag/prompt/schemas.py`
  - `[NEW]` `financial_rag/prompt/import_prompt.py`
  - `[NEW]` `financial_rag/prompt/query_prompt.py`
  - `[NEW]` `financial_rag/tests/test_context_assembler.py`
- **实现要点**：
  1. `context_assembler.py` 实现 `AtomicEvidenceBlock` 贪心预算拼装（`sql_table > full_table > chart_detail > text_parent`），**严禁中途截断单块**，输出标准化 `<evidence>` XML 与结构化 `citations`；
  2. `prompt/schemas.py` 定义 `DocMetadataOutput`、`QueryAnalysisOutput`（5 态 `route_type`）等 Pydantic 模型；
  3. `prompt/query_prompt.py` 写入 5 态路由判定准则、Text-to-SQL 提示词、以及 `DESIGN.md` 第 6.2 节的 **6 条金融口径冲突裁决与合规溯源规范**。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_context_assembler.py -v` 全绿（验证超大财务表格绝不被腰斩、预算淘汰顺序正确与 `citations` 编号一一对应）。

---

## M2：异步导入工作流（Import Graph + Claim-Check State）

### [ ] T-08：文档统一切分器（表格不切断 + 父子切分）
- **前置依赖**：T-07
- **涉及文件**（2 个）：
  - `[NEW]` `financial_rag/tools/doc_splitter.py`
  - `[NEW]` `financial_rag/tests/test_doc_splitter.py`
- **实现要点**：
  1. 识别 HTML `<table ...>...</table>` 与原生 Markdown 表格并整块提取保护；
  2. 正文按 Markdown 标题层级切分父块（1200~2000 字），再按 450 字（overlap 80）切分子块并关联 `parent_id`；
  3. 支持从 MinerU 产物/分页标记提取 `page_num` 与 `section_title`，并控制单条子块 ≤ 4000 字。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_doc_splitter.py -v` 全绿（验证大表格完整保留不切断、父子 `parent_id` 100% 匹配）。

---

### [ ] T-09：导入图 Claim-Check State 与非结构化异步节点集
- **前置依赖**：T-01, T-02, T-03, T-07, T-08
- **涉及文件**（4 个，或拆两次实现）：
  - `[NEW]` `financial_rag/processor/import_process/state.py`
  - `[NEW]` `financial_rag/processor/import_process/nodes/file_router.py`
  - `[NEW]` `financial_rag/processor/import_process/nodes/pdf_and_img.py`（`PdfToMdNode` + `MdImgNode`）
  - `[NEW]` `financial_rag/processor/import_process/nodes/meta_split_embed_milvus.py`（`MetadataTagNode` + `TableSummaryAndSplitNode` + `BgeEmbeddingNode` + `ImportMilvusNode`）
- **实现要点**：
  1. 严格落实 Claim-Check：中间 MD、子块 JSONL、向量产物全部落盘 `temp_data/{doc_id}/`，State 仅传路径与 ID；
  2. `TableSummaryAndSplitNode` 将完整原表与父块直写 MongoDB `parent_docs`，表格摘要 + 正文子块写 `chunks_jsonl_path`；
  3. `BgeEmbeddingNode` 按批（如 batch=32）在 `asyncio.to_thread` + 信号量下编码；`ImportMilvusNode` 幂等写入后更新 `doc_registry`。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_import_nodes.py -v` 全绿（校验各节点返回后 State 快照 JSON 体积 < 4 KB）。

---

### [ ] T-10：Excel/FAQ 异步节点与导入主图（`import_process/main_graph.py`）装配
- **前置依赖**：T-04, T-09
- **涉及文件**（3 个）：
  - `[NEW]` `financial_rag/processor/import_process/nodes/excel_nodes.py`（`ExcelSqlLoaderNode` + `ExcelToFaqMdNode`）
  - `[NEW]` `financial_rag/processor/import_process/main_graph.py`
  - `[NEW]` `financial_rag/tests/test_import_graph.py`
- **实现要点**：
  1. `ExcelSqlLoaderNode` 调 `excel_cleaner` 清洗并 `UPSERT` 入 PG 固定表，同步更新 `table_catalog`、`company_master` 与 `doc_registry`；
  2. `ExcelToFaqMdNode` 将手工标为 `faq` 的表格转为标准 Q-A Markdown 汇入 `metadata_tag_node`；
  3. 装配异步 `import_graph`，支持 `skip` / `error` / `pdf` / `md` / `excel` / `faq_table` 条件路由与临时目录清理。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_import_graph.py -v` 全绿（覆盖 MD 导入、Excel 导入、SHA-256 重复拦截三条路径）。

---

## M3：异步检索工作流（Query Graph + 5 态路由 + 对称子图）

### [ ] T-11：5 态 `query_analyze` 与 `rag_subgraph`（含降级 + 绝对阈值 + MongoDB 回表）
- **前置依赖**：T-02, T-03, T-07
- **涉及文件**（4 个）：
  - `[NEW]` `financial_rag/processor/query_process/state.py`
  - `[NEW]` `financial_rag/processor/query_process/nodes/query_analyze.py`
  - `[NEW]` `financial_rag/processor/query_process/subgraphs/rag_subgraph.py`
  - `[NEW]` `financial_rag/tests/test_rag_subgraph.py`
- **实现要点**：
  1. `QueryAnalyzeNode` 加载 MongoDB 最近历史 + 查 `company_master` + 注入当前日期，输出 `QueryAnalysisOutput`（5 态路由）；
  2. `rag_subgraph` 封装为独立编译子图：单次 BGE-M3 编码 → Milvus 三路混合检索（含 3 级标量过滤降级）→ `FlagReranker` 绝对阈值截断（`>= 0.35`）→ MongoDB `get_parent_docs_by_ids` 批量回表去重。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_rag_subgraph.py -v` 全绿（验证 3 级降级逻辑、低分噪声全部过滤为空、父块去重回表正确）。

---

### [ ] T-12：`sql_subgraph`（读 Catalog + `sqlglot` 审计 + 只读执行 + 1 次自愈）
- **前置依赖**：T-01, T-05, T-07, T-11
- **涉及文件**（2 个）：
  - `[NEW]` `financial_rag/processor/query_process/subgraphs/sql_subgraph.py`
  - `[NEW]` `financial_rag/tests/test_sql_subgraph.py`
- **实现要点**：
  1. 从 `fin_meta.table_catalog` 读取固定财务表元数据与样例行；
  2. LLM 生成 SQL → `sql_guard` 四重审计 → `get_pg_readonly_engine()` 执行（`to_thread`）；
  3. 捕获数据库语法/列名错误自动将报错喂回 LLM 修正重试最多 1 次；遇到 `SqlSecurityError` 直接拦截不重试。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_sql_subgraph.py -v` 全绿（覆盖正常查询、报错 1 次自愈成功、2 次失败优雅降级空列表、恶意 SQL 拦截）。

---

### [ ] T-13：对称汇合、计算工具闭环、三类终态与检索主图装配
- **前置依赖**：T-06, T-07, T-11, T-12
- **涉及文件**（4 个）：
  - `[NEW]` `financial_rag/processor/query_process/nodes/merge_and_generate.py`（`ContextMergeNode` + `GenerateAnswerNode` + `CalcToolsNode`）
  - `[NEW]` `financial_rag/processor/query_process/nodes/terminal_nodes.py`（`FinalOutputNode` + `RejectNode` + `ClarifyNode`）
  - `[NEW]` `financial_rag/processor/query_process/main_graph.py`
  - `[NEW]` `financial_rag/tests/test_query_graph.py`
- **实现要点**：
  1. 严格按 `DESIGN.md` 第 5.2 节装配 5 态条件边与 `hybrid` 对称 1 跳子图并行汇合；
  2. `GenerateAnswerNode` 绑定 `calc_tools`，条件边强制 `tool_call_count < 5` 熔断；
  3. `FinalOutputNode` / `RejectNode` / `ClarifyNode` 全部写 MongoDB 会话历史并置 `is_final=True`。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_query_graph.py -v` 全绿，**必须包含断言验证**：
    - `hybrid` 模式下 `context_merge_node` **精确仅执行 1 次**；
    - `sql_only` 跳过 `rag_subgraph`，`rag_only` 跳过 `sql_subgraph`；
    - `reject` / `clarify` / 无证据降级均正确落盘历史并返回非空答复；
    - 工具调用达到 5 次后强制收敛退出。

---

## M4：统一 FastAPI 服务（`:8002`）与文档管理

### [ ] T-14：业务服务层（`import_service` + `query_service` `astream_events` 桥接 + `document_service`）
- **前置依赖**：T-10, T-13
- **涉及文件**（4 个）：
  - `[NEW]` `financial_rag/services/import_service.py`
  - `[NEW]` `financial_rag/services/query_service.py`
  - `[NEW]` `financial_rag/services/document_service.py`
  - `[NEW]` `financial_rag/tests/test_services.py`
- **实现要点**：
  1. `query_service.py` 消费 `query_graph.astream_events(state, version="v2")`，严格过滤 `generate_answer` 非 `tool_call_chunks` 的 `DELTA`、推送 `PROGRESS`/`FINAL`/`ERROR`；
  2. `document_service.py` 实现已入库文档列表查询与 5 步跨库级联删除（Milvus → MongoDB → PG 指标表 → MinIO → `doc_registry`）。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_services.py -v` 全绿（验证工具调用轮次不泄漏 JSON 到 `DELTA`、异常场景必推 `ERROR` 关闭流、级联删除按序幂等执行）。

---

### [ ] T-15：统一 FastAPI 路由与入口装配（`main.py`，端口 `8002`）
- **前置依赖**：T-14
- **涉及文件**（4 个）：
  - `[NEW]` `financial_rag/api/import_router.py`
  - `[NEW]` `financial_rag/api/query_router.py`
  - `[NEW]` `financial_rag/api/document_router.py`
  - `[NEW]` `financial_rag/main.py`
- **实现要点**：
  1. 完整实现 `DESIGN.md` 第 7.1 节全部端点（含 `/api/health`、`/api/import/*`、`/api/documents/*`、`/api/query*`、`/api/history/*`）；
  2. `main.py` 配置 lifespan（初始化 MongoDB 索引与 Milvus 集合检查）并挂载 `front/` 静态页（`/`、`/chat`、`/import`）。
- **验收标准（DoD）**：
  - `pytest financial_rag/tests/test_api.py -v`（FastAPI `TestClient` 覆盖所有接口与 SSE 流式端到端响应）。

---

## M5：前端轻量改造与真实数据验收

### [ ] T-16：前端 `chat.html` / `import.html` 轻量金融改造与 V1 全链路验收
- **前置依赖**：T-15
- **涉及文件**（2 个）：
  - `[MODIFY]` `financial_rag/front/import.html`
  - `[MODIFY]` `financial_rag/front/chat.html`
- **实现要点**：
  1. 全部请求改为相对路径 `/api/...`，更新金融标题与双页顶部互跳导航；
  2. `import.html` 新增 `doc_category` 下拉、`overwrite` 复选框及底部“已入库文档列表 + 一键删除”；
  3. `chat.html` 对接 `progress` / `delta` / `final` / `error` 四类 SSE 事件，气泡底部增加 `<details>` 可折叠“参考来源”区域。
- **验收标准（DoD）**：
  - 启动 `uvicorn financial_rag.main:app --port 8002`，浏览器访问 `http://127.0.0.1:8002`，使用 `finance_doc/` 4 份 PDF 与 1 份 `akshare` 20~50 家上市公司核心财务指标 Excel，**逐项打勾通过 [PRD.md](./PRD.md) 第 7.1 节全部 5 大验收条款**。
