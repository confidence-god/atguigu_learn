# Financial RAG (`financial_rag/`) — AI 工程协作规则手册

> 每次在本仓库开始新开发任务前，请先阅读本手册及 `docs/PRD.md`、`docs/DESIGN.md`、`docs/TASKS.md` 中与当前任务相关的章节。

> 在开始编写代码之前 先告诉我你打算新建/改哪几个文件、核心思路是什么，我点头你再写

---

## 1. 项目概览与核心技术栈

- **定位**：基于 RAG + Text-to-SQL + 确定性金融计算的智能金融知识问答系统（V1 侧重年报/季报、基金资料与多公司核心财务指标表，兼容政策法规/FAQ/风险揭示）。
- **核心栈**：Python 3.10+ · FastAPI (`:8002`) · LangGraph (全异步) · Pydantic v2 · DashScope OpenAI-compatible LLM/VLM · 本地 BGE-M3 & BGE-Reranker · MinerU。
- **存储引擎**（虚拟机 Docker `192.168.10.160`）：
  - `Milvus v2.5.5`：集合 `fin_chunks_v1`（Dense + BGE Sparse + 原生中文 BM25）
  - `MongoDB 7`：库 `fin_rag`（`parent_docs` 完整父块/原表 + `chat_message` 会话历史）
  - `PostgreSQL 16`：库 `fin_rag`（`fin_meta.*` 元数据 + `fin_data.company_financial_metrics` 固定表 + 只读账号 `fin_readonly`）
  - `MinIO`：桶 `finance-rag-files`（原文件与金融图表）
  - `Redis 7`：异步导入/查询任务状态（TTL 24h）

---

## 2. 常用运行与验证命令

```bash
# 1. 启动增量中间件（PostgreSQL 16 + Redis 7）
cd financial_rag && docker compose up -d

# 2. 启动统一后端服务（导入 + 问答 + 文档管理 + 前端托管 :8002）
uvicorn financial_rag.main:app --host 0.0.0.0 --port 8002 --reload

# 3. 运行离线单元测试（提交前必跑）
pytest financial_rag/tests -m "not integration" -v

# 4. 运行中间件连通性 / 集成测试（需虚拟机容器就绪）
pytest financial_rag/tests/test_connections.py -v
```

---

## 3. 10 条不可违背的工程红线（Hard Guardrails）

1. **全异步节点 + 禁止阻塞事件循环**：所有 LangGraph 节点必须继承异步 `BaseNode` 并实现 `async def process(self, state)`。调用同步 SDK（`pymilvus` / `pymongo` / `sqlalchemy` / `minio` / `redis`）或本地 BGE 模型时，必须用 `await asyncio.to_thread(...)`（BGE 推理额外受信号量限流）。
2. **导入图 Claim-Check 轻量 State**：`ImportGraphState` 只允许存放标量元数据与文件路径/ID（如 `md_file_path`、`chunks_jsonl_path`、`vectors_artifact_path`），**严禁**将全量 Markdown、chunks 列表或向量矩阵写入 State。
3. **并行分支增量返回**：LangGraph 并行子图/节点只返回自己负责修改的字段字典，**严禁**在空结果或异常分支中 `return state`；`hybrid` 模式必须通过单跳封装子图对称并行汇合，确保 `context_merge_node` 严格只执行 1 次。
4. **严禁默认删除 Milvus 集合**：导入数据必须按 `doc_id` 先 `delete(filter=f'doc_id == "{doc_id}"')` 再 `insert`，**绝对禁止**在业务流程中调用 `drop_collection()`。
5. **Text-to-SQL 四重防线**：所有 LLM 生成的 SQL 必须经过 `tools/sql_guard.py`（`sqlglot` AST：仅放行单条 `SELECT`、禁系统表、无 `LIMIT` 强制补 `LIMIT 100`）并通过 `StorageClients.get_pg_readonly_engine()`（`fin_readonly` 只读账号，5s 超时）执行；语法报错最多重试 1 次。
6. **严禁 `eval()` 与浮点金融计算**：`tools/calc_tools.py` 必须基于 `decimal.Decimal` 与 `simpleeval` 受限求值实现；ReAct 工具调用循环强制限制 `tool_call_count < 5`。
7. **Excel 财务指标入库强制归一化**：所有金额列（`revenue`、`net_profit`）在清洗阶段**强制统一换算为亿元**，`source_unit` 仅做原始审计留痕；`report_period` **强制归一化为 `YYYY-MM-DD`**，确保 `(stock_code, report_period)` 幂等 `UPSERT` 绝不产生重复行。
8. **原子块不可截断与表格保护**：非结构化文档的 HTML/Markdown 表格禁止切断，完整原表存 MongoDB `parent_docs`、摘要存 Milvus；`context_merge_node` 拼装上下文时按原子块预算入选，**严禁对单张表格或父块做字符串中途截断**。
9. **三类终态 SSE 完整闭环**：`final_output_node`、`reject_node`、`clarify_node` 均须写 MongoDB 历史并触发 `SSEEvent.FINAL`；`on_chat_model_stream` 仅转发 `generate_answer` 非 `tool_call_chunks` 的增量文本；外层 `finally` 兜底 `SSEEvent.ERROR` 与队列清理，杜绝前端 SSE 挂死。
10. **零硬编码凭证与规范开发**：禁止在任何源码或测试中硬编码 API Key / 数据库密码，统一通过 `.env` 读取；每次会话只执行 `docs/TASKS.md` 中的 **1 个原子任务**，修改后必须实跑对应验收命令全绿再提交 Git。
11. **仅核心纯逻辑模块（M1：`excel_cleaner`、`sql_guard`、`calc_tools`、`context_assembler`）必须编写离线单元测试**（零外部依赖，1 秒内跑完）；
    - **基座、工作流节点与接口任务（M0 / M2 / M3 / M4），严禁为单个原子任务编写繁琐的 Mock 单元测试**！单个任务完成后仅需执行一句 `python -c "import ..."` 验证语法与导入无误即可；待**整个里程碑全部完成后**，再统一运行一次集成/端到端脚本验收。
