"""结构化财务指标表 Text-to-SQL 独立子图（`sql_subgraph`，T-12）。

严格遵循 docs/DESIGN.md §5.3(3) 与 AGENTS.md 红线 #1 / #3 / #5：
1. 读取 `fin_meta.table_catalog` 元数据与样例行（库内无记录时回退内置固定表口径说明）；
2. LLM 异步生成单条只读 PostgreSQL `SELECT` 语句（`SqlGenerationOutput`）；
3. 强制通过 `tools/sql_guard.py` (`audit_sql`) 四重 AST 安全审计（仅放行单条 SELECT、禁系统表、
   自动补齐/钳位 `LIMIT 100`）；遇到 `SqlSecurityError` **直接拦截绝不重试**；
4. 强制通过 `StorageClients.get_pg_readonly_engine()`（`fin_readonly` 只读账号，5s 超时）在
   `asyncio.to_thread` 中执行；
5. 若 PostgreSQL 执行抛语法/列名/类型错误，自动将错误信息与原 SQL 喂回 LLM **自愈重试最多 1 次**
   （修正后再次走 `sql_guard` 审计）；若仍失败优雅降级返回空 `sql_result_rows=[]` + `sql_error`，
   绝不崩溃主图；
6. 编译子图声明 `input_schema=SqlSubgraphInput` / `output_schema=SqlSubgraphOutput`，仅向主图输出
   `{"generated_sql", "sql_result_rows", "sql_columns", "sql_error"}`，与 `rag_subgraph` 严格互斥。
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime
import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from sqlalchemy import text

from financial_rag.core.exceptions import SqlSecurityError
from financial_rag.processor.base_node import BaseNode
from financial_rag.processor.query_process.state import (
    SqlSubgraphInput,
    SqlSubgraphOutput,
    SqlSubgraphState,
)
from financial_rag.prompt.query_prompt import (
    TEXT_TO_SQL_SYSTEM_PROMPT,
    build_text_to_sql_prompt,
    build_text_to_sql_retry_prompt,
)
from financial_rag.prompt.schemas import SqlGenerationOutput
from financial_rag.storage.pg_repository import DEFAULT_METRICS_TABLE, PGRepository
from financial_rag.tools.sql_guard import audit_sql

DEFAULT_MAX_SQL_RETRIES = 1

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_SQL_BLOCK_RE = re.compile(r"```(?:sql|postgresql|postgres)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)

DEFAULT_METRICS_CATALOG_TEXT = """表名: fin_data.company_financial_metrics
业务说明: 上市公司核心财务指标固定表（主键: (stock_code, report_period)）
统一口径: revenue 与 net_profit 已强制统一换算为“亿元”；revenue_yoy / net_profit_yoy / roe 为百分比数值（不含%）；report_period 强制归一化为 YYYY-MM-DD。
字段清单:
- stock_code (VARCHAR): 股票代码，如 600176.SH
- company_name (VARCHAR): 公司简称，如 中国巨石
- report_period (VARCHAR): 归一化报告期 YYYY-MM-DD（年报 YYYY-12-31、三季报 YYYY-09-30、半年报 YYYY-06-30、一季报 YYYY-03-31）
- report_year (SMALLINT): 报告年份（4 位整数，如 2025）
- revenue (NUMERIC): 营业总收入（单位：亿元）
- revenue_yoy (NUMERIC): 营业总收入同比增长率（百分比数值，如 15.23 表示 15.23%）
- net_profit (NUMERIC): 净利润/归母净利润（单位：亿元）
- net_profit_yoy (NUMERIC): 净利润同比增长率（百分比数值）
- roe (NUMERIC): 净资产收益率（百分比数值）
- pe_ratio (NUMERIC): 市盈率（倍）
- industry (VARCHAR): 所属行业
- source_unit (VARCHAR): 原表金额单位（仅审计留痕，库内金额已统一为亿元）
- extra_metrics (JSONB): 其余未映射扩展指标
"""


def _format_table_catalogs(catalogs: Sequence[Dict[str, Any]]) -> str:
    if not catalogs:
        return DEFAULT_METRICS_CATALOG_TEXT

    sections: List[str] = []
    for cat in catalogs:
        table_name = str(cat.get("table_name") or DEFAULT_METRICS_TABLE).strip()
        summary = str(cat.get("table_summary") or "").strip()
        currency_unit = str(cat.get("currency_unit") or "亿元").strip()
        covered_years = cat.get("covered_years") or []
        row_count = cat.get("row_count") or 0
        columns_schema = cat.get("columns_schema")
        sample_rows = cat.get("sample_rows")

        lines = [
            f"表名: {table_name}",
            f"金额统一单位: {currency_unit} | 总行数: {row_count} | 覆盖年份: {covered_years}",
        ]
        if summary:
            lines.append(f"业务说明: {summary}")
        if columns_schema:
            col_text = (
                columns_schema
                if isinstance(columns_schema, str)
                else json.dumps(columns_schema, ensure_ascii=False)
            )
            lines.append(f"字段定义: {col_text}")
        if sample_rows:
            sample_text = (
                sample_rows
                if isinstance(sample_rows, str)
                else json.dumps(sample_rows, ensure_ascii=False, default=str)
            )
            lines.append(f"样例数据(前几行): {sample_text}")
        sections.append("\n".join(lines))

    return "\n\n---\n\n".join(sections)


def _extract_sql_from_raw_text(raw_text: str) -> str:
    text_str = (raw_text or "").strip()
    if not text_str:
        return ""

    json_match = _JSON_BLOCK_RE.search(text_str)
    if json_match:
        try:
            payload = json.loads(json_match.group(1))
            if isinstance(payload, dict) and payload.get("sql"):
                return str(payload["sql"]).strip()
        except Exception:
            pass

    if text_str.startswith("{") and text_str.endswith("}"):
        try:
            payload = json.loads(text_str)
            if isinstance(payload, dict) and payload.get("sql"):
                return str(payload["sql"]).strip()
        except Exception:
            pass

    sql_match = _SQL_BLOCK_RE.search(text_str)
    if sql_match:
        return sql_match.group(1).strip()

    return text_str


def _normalize_cell(val: Any) -> Any:
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    return val


def _execute_readonly_sql_sync(
    engine: Any,
    sanitized_sql: str,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """在只读 PostgreSQL 引擎上同步执行已通过审计的 SELECT 语句。"""
    with engine.connect() as conn:
        result = conn.execute(text(sanitized_sql))
        columns = list(result.keys())
        rows: List[Dict[str, Any]] = []
        for raw_row in result.fetchall():
            mapping = raw_row._mapping if hasattr(raw_row, "_mapping") else dict(zip(columns, raw_row))
            rows.append({col: _normalize_cell(mapping[col]) for col in columns})
        return columns, rows


class SqlGenerateNode(BaseNode):
    """读取 `fin_meta.table_catalog` 并生成（或基于报错修正）PostgreSQL SELECT 语句。"""

    name: str = "sql_generate_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        llm: Optional[Any] = None,
        pg_repo: Optional[PGRepository] = None,
    ) -> None:
        super().__init__(config=config)
        self._llm = llm
        self._pg_repo = pg_repo

    def _get_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        from financial_rag.utils.client.ai_clients import AIClients

        return AIClients.get_llm_openai(response_format=False)

    def _get_pg_repo(self) -> PGRepository:
        if self._pg_repo is not None:
            return self._pg_repo
        return PGRepository()

    async def _load_catalog_text(self, state: SqlSubgraphState) -> str:
        cached = str(state.get("table_catalog_text") or "").strip()
        if cached:
            return cached

        repo = self._get_pg_repo()
        try:
            catalogs = await asyncio.to_thread(repo.list_table_catalogs)
            return _format_table_catalogs(catalogs)
        except Exception as e:
            self.logger.warning("读取 fin_meta.table_catalog 失败，回退内置固定表结构说明: %s", e)
            return DEFAULT_METRICS_CATALOG_TEXT

    async def _invoke_sql_generation(self, messages: List[Any]) -> str:
        llm = self._get_llm()

        with_structured = getattr(llm, "with_structured_output", None)
        if callable(with_structured):
            try:
                structured_llm = with_structured(SqlGenerationOutput)
                res = await structured_llm.ainvoke(messages)
                if isinstance(res, SqlGenerationOutput):
                    return res.sql.strip()
                if isinstance(res, dict) and res.get("sql"):
                    return str(res["sql"]).strip()
            except Exception as e:
                self.logger.warning("SqlGenerationOutput 结构化生成失败，回退普通文本提取: %s", e)

        raw = await llm.ainvoke(messages)
        content = getattr(raw, "content", raw)
        if isinstance(content, SqlGenerationOutput):
            return content.sql.strip()
        if isinstance(content, dict) and content.get("sql"):
            return str(content["sql"]).strip()
        return _extract_sql_from_raw_text(str(content or ""))

    async def process(self, state: SqlSubgraphState) -> Dict[str, Any]:
        query = str(state.get("rewritten_query") or state.get("original_query") or "").strip()
        if not query:
            return {
                "generated_sql": "",
                "sql_error": "查询问题为空，无法生成 SQL",
                "sql_security_blocked": True,
            }

        catalog_text = await self._load_catalog_text(state)
        retry_count = int(state.get("retry_count") or 0)
        prev_error = str(state.get("sql_error") or "").strip()
        prev_sql = str(state.get("generated_sql") or "").strip()

        if retry_count > 0 and prev_error and prev_sql:
            user_prompt = build_text_to_sql_retry_prompt(
                rewritten_query=query,
                failed_sql=prev_sql,
                error_message=prev_error,
                table_catalog_text=catalog_text,
            )
            self.log_step("SQL自愈修正", f"第 {retry_count} 次重试，上次错误: {prev_error[:160]}")
        else:
            user_prompt = build_text_to_sql_prompt(
                rewritten_query=query,
                table_catalog_text=catalog_text,
                entity_codes=list(state.get("entity_codes") or []),
                entity_names=list(state.get("entity_names") or []),
                years=list(state.get("years") or []),
            )

        messages = [
            SystemMessage(content=TEXT_TO_SQL_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        try:
            sql_text = await self._invoke_sql_generation(messages)
        except Exception as e:
            self.logger.error("Text-to-SQL LLM 生成失败: %s", e)
            return {
                "table_catalog_text": catalog_text,
                "generated_sql": "",
                "sql_error": f"SQL 生成失败: {e}",
                "sql_security_blocked": True,
            }

        self.log_step("SQL生成", f"retry={retry_count} | sql={sql_text[:200]}")
        return {
            "table_catalog_text": catalog_text,
            "generated_sql": sql_text,
            "sql_error": "",
            "sql_security_blocked": False,
        }


class SqlAuditAndExecuteNode(BaseNode):
    """`sqlglot` 四重只读审计 + PostgreSQL `fin_readonly` 执行节点。"""

    name: str = "sql_audit_and_execute_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        readonly_engine: Optional[Any] = None,
        sql_executor: Optional[Callable[[str], Tuple[List[str], List[Dict[str, Any]]]]] = None,
        max_limit: int = 100,
    ) -> None:
        super().__init__(config=config)
        self._readonly_engine = readonly_engine
        self._sql_executor = sql_executor
        self.max_limit = int(max_limit)

    def _get_readonly_engine(self) -> Any:
        if self._readonly_engine is not None:
            return self._readonly_engine
        from financial_rag.utils.client.storage_clients import StorageClients

        return StorageClients.get_pg_readonly_engine()

    async def process(self, state: SqlSubgraphState) -> Dict[str, Any]:
        raw_sql = str(state.get("generated_sql") or "").strip()
        retry_count = int(state.get("retry_count") or 0)

        if state.get("sql_security_blocked") or not raw_sql:
            return {
                "generated_sql": raw_sql,
                "sql_result_rows": [],
                "sql_columns": [],
                "sql_error": str(state.get("sql_error") or "未生成有效 SQL"),
                "sql_security_blocked": True,
            }

        # 1. 四重 AST 安全审计（命中 SqlSecurityError 立即拦截，严禁重试）
        try:
            audit_res = audit_sql(raw_sql, max_limit=self.max_limit)
        except SqlSecurityError as sec_err:
            self.logger.warning("SQL 安全审计拦截（绝不重试）: %s | raw_sql=%s", sec_err, raw_sql[:200])
            return {
                "generated_sql": raw_sql,
                "sql_result_rows": [],
                "sql_columns": [],
                "sql_error": f"SQL 安全拦截: {sec_err}",
                "sql_security_blocked": True,
            }

        sanitized_sql = audit_res.sanitized_sql

        # 2. 通过 fin_readonly 只读引擎执行（asyncio.to_thread 防阻塞）
        try:
            if self._sql_executor is not None:
                columns, rows = await asyncio.to_thread(self._sql_executor, sanitized_sql)
            else:
                engine = self._get_readonly_engine()
                columns, rows = await asyncio.to_thread(_execute_readonly_sql_sync, engine, sanitized_sql)

            self.log_step(
                "SQL只读执行成功",
                f"rows={len(rows)}, cols={columns}, limit_injected={audit_res.limit_injected}",
            )
            return {
                "generated_sql": sanitized_sql,
                "sql_result_rows": rows,
                "sql_columns": columns,
                "sql_error": "",
                "sql_security_blocked": False,
            }
        except Exception as exec_err:
            next_retry = retry_count + 1
            self.logger.warning(
                "PostgreSQL 只读执行失败 (attempt=%d): %s | sql=%s",
                next_retry,
                exec_err,
                sanitized_sql[:200],
            )
            return {
                "generated_sql": sanitized_sql,
                "sql_result_rows": [],
                "sql_columns": [],
                "sql_error": str(exec_err),
                "retry_count": next_retry,
                "sql_security_blocked": False,
            }


def create_sql_subgraph(
    *,
    llm: Optional[Any] = None,
    pg_repo: Optional[PGRepository] = None,
    readonly_engine: Optional[Any] = None,
    sql_executor: Optional[Callable[[str], Tuple[List[str], List[Dict[str, Any]]]]] = None,
    max_retries: int = DEFAULT_MAX_SQL_RETRIES,
    max_limit: int = 100,
) -> Any:
    """构建并编译独立的异步 `sql_subgraph`（含最多 1 次执行报错自愈，安全违规直接拦截）。"""
    allowed_retries = max(0, int(max_retries))

    def route_after_execute(state: SqlSubgraphState) -> str:
        if state.get("sql_security_blocked"):
            return "END"
        if not state.get("sql_error"):
            return "END"
        if int(state.get("retry_count") or 0) <= allowed_retries:
            return "sql_generate_node"
        return "END"

    workflow = StateGraph(
        SqlSubgraphState,
        input_schema=SqlSubgraphInput,
        output_schema=SqlSubgraphOutput,
    )

    workflow.add_node("sql_generate_node", SqlGenerateNode(llm=llm, pg_repo=pg_repo))
    workflow.add_node(
        "sql_audit_and_execute_node",
        SqlAuditAndExecuteNode(
            readonly_engine=readonly_engine,
            sql_executor=sql_executor,
            max_limit=max_limit,
        ),
    )

    workflow.add_edge(START, "sql_generate_node")
    workflow.add_edge("sql_generate_node", "sql_audit_and_execute_node")
    workflow.add_conditional_edges(
        "sql_audit_and_execute_node",
        route_after_execute,
        {
            "sql_generate_node": "sql_generate_node",
            "END": END,
        },
    )

    compiled = workflow.compile()
    # 强制流式/astream_events 模式下也仅向主图回写 output_schema 声明的互斥输出键，
    # 避免 hybrid 并行汇合时回传 task_id 等共享输入键触发 INVALID_CONCURRENT_GRAPH_UPDATE
    compiled.stream_channels = list(compiled.output_channels)
    return compiled


sql_subgraph = create_sql_subgraph()
