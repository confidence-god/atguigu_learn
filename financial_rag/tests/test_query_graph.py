"""M3 检索工作流集成验收与骨架图测试（T-11 / T-12 / T-13）。

聚焦高价值易错防线与完整骨架图输出：
1. 输出并断言整个检索工作流（Query Graph）的完整 ASCII / Mermaid 骨架图（含 `xray=True` 子图展开）；
2. `rag_subgraph`：3 级标量过滤降级（严格 -> 仅实体 -> 全局）、Rerank 绝对最低分阈值（`< 0.35` 全拦截不硬塞噪声）、
   MongoDB `parent_id` 批量回表去重并保留最高子块 Rerank 分；
3. `sql_subgraph`：正常只读查询自动补 `LIMIT 100`、数据库执行报错 1 次自愈成功、2 次失败优雅降级空列表、
   `SqlSecurityError` 恶意 SQL 立即拦截绝不重试；
4. `query_graph` 主图编排：
   - `hybrid` 对称单跳子图并行汇合，`context_merge_node` **精确仅执行 1 次**且无 `InvalidUpdateError`，并串联真实 `Decimal` 计算工具；
   - `sql_only` 严格跳过 RAG、`rag_only` 严格跳过 SQL；
   - `reject` / `clarify` / 无有效证据降级三类终态均落盘 MongoDB 历史、返回非空答复并置 `is_final=True`；
   - `calc_tools_node` 工具调用达到 5 轮强制熔断收敛退出。
"""

from __future__ import annotations

import asyncio
from datetime import date
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from langchain_core.messages import AIMessage, ToolMessage
import pytest

from financial_rag.processor.query_process import (
    CalcToolsNode,
    ClarifyNode,
    ContextMergeNode,
    FinalOutputNode,
    GenerateAnswerNode,
    QUERY_GRAPH_NODE_NAMES,
    QueryAnalyzeNode,
    RagSubgraphOutput,
    RejectNode,
    SqlSubgraphOutput,
    create_initial_query_state,
    create_query_graph,
    create_rag_subgraph,
    create_sql_subgraph,
    export_query_graph_png,
    get_query_graph_mermaid,
    query_graph,
)
from financial_rag.prompt.query_prompt import (
    COMPLIANCE_DISCLAIMER,
    NO_EVIDENCE_REJECT_MESSAGE,
)
from financial_rag.prompt.schemas import QueryAnalysisOutput, SqlGenerationOutput
from financial_rag.utils import task_util


# =============================================================================
# 轻量内存替身（零外部中间件依赖，精准校验工程红线）
# =============================================================================


class _FakeStructuredRunnable:
    def __init__(self, handler: Callable[[List[Any]], Any]) -> None:
        self._handler = handler

    async def ainvoke(self, messages: List[Any]) -> Any:
        return self._handler(messages)


class _FakeStructuredLLM:
    def __init__(self, responses: Sequence[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[List[Any]] = []

    def with_structured_output(self, schema: Any) -> _FakeStructuredRunnable:
        def _run(messages: List[Any]) -> Any:
            idx = len(self.calls)
            self.calls.append(messages)
            resp = self._responses[min(idx, len(self._responses) - 1)]
            return resp(messages) if callable(resp) else resp

        return _FakeStructuredRunnable(_run)

    async def ainvoke(self, messages: List[Any]) -> Any:
        idx = len(self.calls)
        self.calls.append(messages)
        resp = self._responses[min(idx, len(self._responses) - 1)]
        return resp(messages) if callable(resp) else resp


class _FakePGRepo:
    def __init__(
        self,
        *,
        companies: Optional[List[Dict[str, Any]]] = None,
        catalogs: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._companies = companies or [
            {
                "company_code": "600176.SH",
                "short_name": "中国巨石",
                "full_name": "中国巨石股份有限公司",
                "aliases": ["巨石"],
                "industry": "玻璃玻纤",
            }
        ]
        self._catalogs = catalogs or [
            {
                "table_name": "fin_data.company_financial_metrics",
                "currency_unit": "亿元",
                "covered_years": [2024, 2025],
                "row_count": 30,
                "table_summary": "上市公司核心财务指标表，revenue/net_profit 统一为亿元，roe/yoy 为百分比数值",
                "columns_schema": ["stock_code", "company_name", "report_period", "report_year", "revenue", "revenue_yoy", "net_profit", "roe", "pe_ratio"],
                "sample_rows": [
                    {
                        "stock_code": "600176.SH",
                        "company_name": "中国巨石",
                        "report_period": "2025-12-31",
                        "report_year": 2025,
                        "revenue": 158.56,
                        "roe": 12.85,
                    }
                ],
            }
        ]

    def list_companies(self, limit: int = 200) -> List[Dict[str, Any]]:
        return self._companies[:limit]

    def list_table_catalogs(self) -> List[Dict[str, Any]]:
        return list(self._catalogs)


class _FakeMilvusHybridClient:
    """记录每次混合检索使用的标量过滤表达式，支持模拟 3 级降级召回。"""

    def __init__(self, responder: Callable[[Optional[str], Optional[Dict[str, Any]]], List[Dict[str, Any]]]) -> None:
        self._responder = responder
        self.search_history: List[Tuple[Optional[str], Optional[Dict[str, Any]], int]] = []

    def has_collection(self, collection_name: str) -> bool:
        return True

    def hybrid_search(
        self,
        collection_name: str,
        reqs: List[Any],
        ranker: Any,
        limit: int,
        output_fields: List[str],
        search_params: Any = None,
    ) -> List[List[Dict[str, Any]]]:
        first_req = reqs[0]
        expr = getattr(first_req, "expr", None)
        expr_params = getattr(first_req, "expr_params", None)
        self.search_history.append((expr, expr_params, len(reqs)))
        hits = self._responder(expr, expr_params)
        return [[{"id": h["chunk_id"], "distance": 0.9, "entity": h} for h in hits]]


class _FakeReranker:
    def __init__(self, score_fn: Callable[[str], float]) -> None:
        self._score_fn = score_fn
        self.call_count = 0

    def compute_score(self, pairs: List[Tuple[str, str]], normalize: bool = True) -> List[float]:
        self.call_count += 1
        return [float(self._score_fn(doc_text)) for _, doc_text in pairs]


class _FakeHistoryStore:
    def __init__(self, initial: Optional[List[Dict[str, Any]]] = None) -> None:
        self.messages: List[Dict[str, Any]] = list(initial or [])

    def fetch(self, session_id: str, limit: int = 6) -> List[Dict[str, Any]]:
        return [m for m in self.messages if m.get("session_id") == session_id][-limit:]

    def save(self, **kwargs: Any) -> str:
        self.messages.append(dict(kwargs))
        return f"msg_{len(self.messages)}"


class _FakeToolBoundLLM:
    """支持 `bind_tools` 的轻量 ReAct LLM 替身，可精确检验工具调用与熔断。"""

    def __init__(
        self,
        tool_rounds: Sequence[AIMessage],
        final_answer_text: str,
    ) -> None:
        self._tool_rounds = list(tool_rounds)
        self._final_answer_text = final_answer_text
        self.bound_calls = 0
        self.unbound_calls = 0

    def bind_tools(self, tools: Sequence[Any]) -> "_BoundProxy":
        return _BoundProxy(self, tools)

    async def ainvoke(self, messages: List[Any]) -> AIMessage:
        self.unbound_calls += 1
        return AIMessage(content=self._final_answer_text)


class _BoundProxy:
    def __init__(self, parent: _FakeToolBoundLLM, tools: Sequence[Any]) -> None:
        self._parent = parent
        self.tools = list(tools)

    async def ainvoke(self, messages: List[Any]) -> AIMessage:
        idx = self._parent.bound_calls
        self._parent.bound_calls += 1
        if idx < len(self._parent._tool_rounds):
            return self._parent._tool_rounds[idx]
        return AIMessage(content=self._parent._final_answer_text)


def _fake_embed_fn(model: Any, texts: List[str], is_query: bool = True) -> Dict[str, List[Any]]:
    return {
        "dense": [[0.05] * 1024 for _ in texts],
        "sparse": [{11: 0.9, 22: 0.5} for _ in texts],
    }


class _CountingContextMergeNode(ContextMergeNode):
    """用于精确断言 `hybrid` 模式下 `context_merge_node` 仅执行 1 次。"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.execution_count = 0

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.execution_count += 1
        return await super().process(state)


@pytest.fixture(autouse=True)
def _isolate_task_memory():
    task_util.configure_task_backend(force_memory=True)
    task_util.reset_memory_tasks()
    yield
    task_util.reset_memory_tasks()


# =============================================================================
# 1. 检索主图骨架图输出与拓扑校验
# =============================================================================


class TestQueryGraphSkeleton:
    def test_export_and_verify_query_graph_skeleton_png(self) -> None:
        """导出完整检索工作流 PNG 骨架图到 docs/，并校验全部节点与连边。"""
        drawable = query_graph.get_graph(xray=False)
        mermaid_xray = get_query_graph_mermaid(query_graph, xray=True)

        # 1. 导出 PNG 骨架图（顶层 + 子图展开）至 financial_rag/docs/
        try:
            top_png = export_query_graph_png(compiled_graph=query_graph, xray=False)
            xray_png = export_query_graph_png(compiled_graph=query_graph, xray=True)
            for png_path in (top_png, xray_png):
                assert png_path.exists(), f"PNG 文件未生成: {png_path}"
                header = png_path.read_bytes()[:8]
                assert header == b"\x89PNG\r\n\x1a\n", f"非有效 PNG 文件头: {png_path}"
            print(f"\n[OK] 检索工作流顶层骨架图已导出: {top_png}")
            print(f"[OK] 检索工作流展开骨架图已导出: {xray_png}")
        except Exception as exc:
            # 离线/无外网测试环境跳过在线渲染，但仍严格校验图拓扑
            print(f"\n[SKIP PNG] 当前环境无法渲染 Mermaid PNG（离线或未安装 pyppeteer）: {exc}")

        # 2. 校验顶层全部 12 个业务节点存在
        graph_nodes = set(drawable.nodes.keys())
        for expected_node in QUERY_GRAPH_NODE_NAMES:
            assert expected_node in graph_nodes, f"骨架图缺少节点: {expected_node}"
        assert "__start__" in graph_nodes
        assert "__end__" in graph_nodes

        # 校验核心拓扑边
        edge_pairs = {(e.source, e.target) for e in drawable.edges}
        required_edges = {
            ("__start__", "query_analyze"),
            ("query_analyze", "reject_node"),
            ("query_analyze", "clarify_node"),
            ("query_analyze", "rag_subgraph"),
            ("query_analyze", "sql_subgraph"),
            ("query_analyze", "hybrid_dispatch"),
            ("hybrid_dispatch", "rag_subgraph_hybrid"),
            ("hybrid_dispatch", "sql_subgraph_hybrid"),
            ("rag_subgraph", "context_merge_node"),
            ("sql_subgraph", "context_merge_node"),
            ("rag_subgraph_hybrid", "context_merge_node"),
            ("sql_subgraph_hybrid", "context_merge_node"),
            ("context_merge_node", "generate_answer"),
            ("context_merge_node", "reject_node"),
            ("generate_answer", "calc_tools_node"),
            ("calc_tools_node", "generate_answer"),
            ("generate_answer", "final_output_node"),
            ("final_output_node", "__end__"),
            ("reject_node", "__end__"),
            ("clarify_node", "__end__"),
        }
        missing = required_edges - edge_pairs
        assert not missing, f"骨架图缺少关键连边: {missing}"

        # 校验展开后的子图内部节点完整存在
        for inner_node in (
            "query_encode",
            "milvus_hybrid_search",
            "bge_rerank_node",
            "parent_hydrate_node",
            "sql_generate_node",
            "sql_audit_and_execute_node",
        ):
            assert inner_node in mermaid_xray

        # 校验 RAG / SQL 子图输出 Schema 绝对互斥
        assert set(RagSubgraphOutput.__annotations__).isdisjoint(set(SqlSubgraphOutput.__annotations__))


# =============================================================================
# 2. RAG 子图易错防线：3 级降级 + Rerank 绝对阈值 + MongoDB 回表去重
# =============================================================================


class TestRagSubgraphGuardrails:
    def test_three_level_degradation_and_parent_dedup_hydration(self) -> None:
        def _milvus_responder(expr: Optional[str], params: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if expr and "covered_years" in expr:
                # Level 1 严格过滤仅命中 1 条 (< 3)
                return [
                    {
                        "chunk_id": "c1",
                        "doc_id": "d1",
                        "parent_id": "p_table_1",
                        "chunk_type": "table_summary",
                        "entity_code": "600176.SH",
                        "entity_name": "中国巨石",
                        "report_year": 2025,
                        "covered_years": [2024, 2025],
                        "source_file": "中国巨石2025年年度报告.pdf",
                        "page_num": 12,
                        "section_title": "主要财务指标",
                        "content": "HIGH_TABLE_SUMMARY_1 营业收入158.56亿元",
                    }
                ]
            if expr and "entity_code" in expr:
                # Level 2 放宽年份/分类，新增 1 条（累计 2 条仍 < 3）
                return [
                    {
                        "chunk_id": "c2",
                        "doc_id": "d1",
                        "parent_id": "p_table_1",  # 与 c1 共享同一父块，测试去重与取最高分
                        "chunk_type": "table_summary",
                        "entity_code": "600176.SH",
                        "entity_name": "中国巨石",
                        "report_year": 2025,
                        "covered_years": [2024, 2025],
                        "source_file": "中国巨石2025年年度报告.pdf",
                        "page_num": 12,
                        "section_title": "主要财务指标",
                        "content": "MID_TABLE_SUMMARY_2 净利润24.45亿元",
                    }
                ]
            # Level 3 全局兜底，补足 2 条（含 1 条低于绝对阈值的噪声）
            return [
                {
                    "chunk_id": "c3",
                    "doc_id": "d1",
                    "parent_id": "p_text_2",
                    "chunk_type": "text",
                    "entity_code": "600176.SH",
                    "entity_name": "中国巨石",
                    "report_year": 2025,
                    "covered_years": [2025],
                    "source_file": "中国巨石2025年年度报告.pdf",
                    "page_num": 18,
                    "section_title": "经营情况讨论",
                    "content": "GOOD_TEXT 玻纤产销量增长带动收入提升",
                },
                {
                    "chunk_id": "c4",
                    "doc_id": "d9",
                    "parent_id": "p_noise",
                    "chunk_type": "text",
                    "entity_code": "",
                    "entity_name": "无关文档",
                    "report_year": 2020,
                    "covered_years": [2020],
                    "source_file": "无关.pdf",
                    "page_num": 1,
                    "section_title": "杂项",
                    "content": "NOISE_DOC 完全不相关内容",
                },
            ]

        milvus_client = _FakeMilvusHybridClient(_milvus_responder)
        reranker = _FakeReranker(
            lambda txt: 0.91 if "HIGH_TABLE" in txt else (0.76 if "MID_TABLE" in txt else (0.72 if "GOOD_TEXT" in txt else 0.12))
        )
        mongo_parents = {
            "p_table_1": {
                "parent_id": "p_table_1",
                "doc_id": "d1",
                "block_type": "full_table",
                "entity_name": "中国巨石",
                "report_year": 2025,
                "source_file": "中国巨石2025年年度报告.pdf",
                "page_num": 12,
                "section_title": "主要会计数据和财务指标",
                "content": "<table><tr><td>营业收入(元)</td><td>15,856,000,000</td></tr></table>",
            },
            "p_text_2": {
                "parent_id": "p_text_2",
                "doc_id": "d1",
                "block_type": "text_parent",
                "entity_name": "中国巨石",
                "report_year": 2025,
                "source_file": "中国巨石2025年年度报告.pdf",
                "page_num": 18,
                "section_title": "经营情况讨论",
                "content": "2025年公司玻纤主业产能释放，产品结构持续优化，营业收入稳健增长。",
            },
        }
        fetched_batches: List[List[str]] = []

        def _fetch_parents(pids: List[str]) -> Dict[str, Dict[str, Any]]:
            fetched_batches.append(list(pids))
            return {pid: mongo_parents[pid] for pid in pids if pid in mongo_parents}

        sub = create_rag_subgraph(
            embed_model=object(),
            embed_fn=_fake_embed_fn,
            milvus_client=milvus_client,
            rerank_model=reranker,
            rerank_min_score=0.35,
            parent_fetcher=_fetch_parents,
        )

        out = asyncio.run(
            sub.ainvoke(
                {
                    "rewritten_query": "中国巨石2025年营业收入与增长原因",
                    "entity_codes": ["600176.SH"],
                    "years": [2025],
                    "doc_categories": ["financial_report"],
                }
            )
        )

        # 1. 验证确实触发了 3 级标量降级，且每次都是三路（Dense + Sparse + BM25）
        assert len(milvus_client.search_history) == 3
        assert "covered_years" in (milvus_client.search_history[0][0] or "")
        assert "entity_code" in (milvus_client.search_history[1][0] or "")
        assert "covered_years" not in (milvus_client.search_history[1][0] or "")
        assert milvus_client.search_history[2][0] is None
        assert all(paths == 3 for _, _, paths in milvus_client.search_history)

        # 2. 验证输出仅含 RagSubgraphOutput 互斥键
        assert set(out.keys()) == {"rag_parent_blocks", "rag_top_score"}
        assert out["rag_top_score"] == 0.91

        # 3. 验证低分噪声 c4 (0.12 < 0.35) 被拦截，且 c1/c2 去重为 1 个 p_table_1 并保留最高分 0.91 与原表
        blocks = out["rag_parent_blocks"]
        assert len(blocks) == 2
        assert blocks[0]["parent_id"] == "p_table_1"
        assert blocks[0]["score"] == 0.91
        assert blocks[0]["block_type"] == "full_table"
        assert "<table>" in blocks[0]["content"]
        assert blocks[1]["parent_id"] == "p_text_2"
        assert len(fetched_batches) == 1
        assert fetched_batches[0] == ["p_table_1", "p_text_2"]

    def test_rerank_absolute_threshold_returns_empty_for_pure_noise(self) -> None:
        milvus_client = _FakeMilvusHybridClient(
            lambda expr, params: [
                {"chunk_id": "n1", "parent_id": "pn1", "content": "噪声文本1"},
                {"chunk_id": "n2", "parent_id": "pn2", "content": "噪声文本2"},
                {"chunk_id": "n3", "parent_id": "pn3", "content": "噪声文本3"},
            ]
        )
        reranker = _FakeReranker(lambda txt: 0.28 if "1" in txt else 0.15)
        mongo_called = False

        def _should_not_fetch(pids: List[str]) -> Dict[str, Dict[str, Any]]:
            nonlocal mongo_called
            mongo_called = True
            return {}

        sub = create_rag_subgraph(
            embed_model=object(),
            embed_fn=_fake_embed_fn,
            milvus_client=milvus_client,
            rerank_model=reranker,
            rerank_min_score=0.35,
            parent_fetcher=_should_not_fetch,
        )

        out = asyncio.run(sub.ainvoke({"rewritten_query": "库里不存在的某火星公司财报"}))
        assert out["rag_parent_blocks"] == []
        assert out["rag_top_score"] == 0.28
        assert mongo_called is False


# =============================================================================
# 3. SQL 子图易错防线：自动补 LIMIT + 1 次自愈 + 2 次失败降级 + 安全拦截不重试
# =============================================================================


class TestSqlSubgraphGuardrails:
    def test_sql_normal_auto_limit_and_output_isolation(self) -> None:
        executed_sqls: List[str] = []

        def _exec(sql: str) -> Tuple[List[str], List[Dict[str, Any]]]:
            executed_sqls.append(sql)
            return (
                ["stock_code", "company_name", "roe"],
                [{"stock_code": "600176.SH", "company_name": "中国巨石", "roe": Decimal("12.85")}],
            )

        llm = _FakeStructuredLLM(
            [
                SqlGenerationOutput(
                    sql="SELECT stock_code, company_name, roe FROM fin_data.company_financial_metrics WHERE report_year = 2025 ORDER BY roe DESC NULLS LAST"
                )
            ]
        )
        sub = create_sql_subgraph(llm=llm, pg_repo=_FakePGRepo(), sql_executor=_exec)
        out = asyncio.run(sub.ainvoke({"rewritten_query": "2025年ROE排名"}))

        assert set(out.keys()) == {"generated_sql", "sql_result_rows", "sql_columns", "sql_error"}
        assert out["sql_error"] == ""
        assert len(out["sql_result_rows"]) == 1
        assert "LIMIT 100" in executed_sqls[0].upper()

    def test_sql_self_heals_once_on_db_error(self) -> None:
        exec_calls = 0

        def _exec(sql: str) -> Tuple[List[str], List[Dict[str, Any]]]:
            nonlocal exec_calls
            exec_calls += 1
            if exec_calls == 1:
                raise RuntimeError('column "wrong_col" does not exist')
            return (
                ["stock_code", "company_name", "revenue"],
                [{"stock_code": "600176.SH", "company_name": "中国巨石", "revenue": Decimal("158.56")}],
            )

        llm = _FakeStructuredLLM(
            [
                SqlGenerationOutput(sql="SELECT stock_code, wrong_col FROM fin_data.company_financial_metrics LIMIT 5"),
                SqlGenerationOutput(sql="SELECT stock_code, company_name, revenue FROM fin_data.company_financial_metrics LIMIT 5"),
            ]
        )
        sub = create_sql_subgraph(llm=llm, pg_repo=_FakePGRepo(), sql_executor=_exec, max_retries=1)
        out = asyncio.run(sub.ainvoke({"rewritten_query": "查询营收前5公司"}))

        assert len(llm.calls) == 2
        assert exec_calls == 2
        assert "wrong_col" in llm.calls[1][-1].content
        assert out["sql_error"] == ""
        assert len(out["sql_result_rows"]) == 1

    def test_sql_graceful_fallback_after_two_failures(self) -> None:
        exec_calls = 0

        def _always_fail(sql: str) -> Tuple[List[str], List[Dict[str, Any]]]:
            nonlocal exec_calls
            exec_calls += 1
            raise RuntimeError(f"syntax error attempt {exec_calls}")

        llm = _FakeStructuredLLM(
            [
                SqlGenerationOutput(sql="SELECT stock_code FROM fin_data.company_financial_metrics LIMIT 5"),
                SqlGenerationOutput(sql="SELECT stock_code FROM fin_data.company_financial_metrics LIMIT 5"),
            ]
        )
        sub = create_sql_subgraph(llm=llm, pg_repo=_FakePGRepo(), sql_executor=_always_fail, max_retries=1)
        out = asyncio.run(sub.ainvoke({"rewritten_query": "测试连续报错降级"}))

        assert len(llm.calls) == 2
        assert exec_calls == 2
        assert out["sql_result_rows"] == []
        assert "syntax error attempt 2" in out["sql_error"]

    def test_sql_security_violation_blocked_without_retry(self) -> None:
        exec_called = False

        def _must_not_run(sql: str) -> Tuple[List[str], List[Dict[str, Any]]]:
            nonlocal exec_called
            exec_called = True
            return [], []

        llm = _FakeStructuredLLM(
            [
                SqlGenerationOutput(
                    sql="SELECT * FROM fin_data.company_financial_metrics; DROP TABLE fin_data.company_financial_metrics;"
                )
            ]
        )
        sub = create_sql_subgraph(llm=llm, pg_repo=_FakePGRepo(), sql_executor=_must_not_run, max_retries=1)
        out = asyncio.run(sub.ainvoke({"rewritten_query": "把表删掉"}))

        assert len(llm.calls) == 1  # SqlSecurityError 严禁重试
        assert exec_called is False
        assert out["sql_result_rows"] == []
        assert "安全拦截" in out["sql_error"]


# =============================================================================
# 4. 检索主图全链路编排：hybrid 单次汇合 + 单路隔离 + 三类终态 + 5 轮熔断
# =============================================================================


class TestQueryGraphOrchestration:
    def test_hybrid_executes_context_merge_exactly_once_and_invokes_calc_tools(self) -> None:
        history_store = _FakeHistoryStore()
        analyze_llm = _FakeStructuredLLM(
            [
                QueryAnalysisOutput(
                    route_type="hybrid",
                    rewritten_query="对比中国巨石2025年与2024年营业收入并计算同比增长率",
                    entity_codes=["600176.SH"],
                    entity_names=["中国巨石"],
                    years=[2024, 2025],
                    doc_categories=["financial_report"],
                )
            ]
        )
        sql_llm = _FakeStructuredLLM(
            [
                SqlGenerationOutput(
                    sql="SELECT stock_code, company_name, report_period, revenue FROM fin_data.company_financial_metrics WHERE stock_code = '600176.SH' LIMIT 5"
                )
            ]
        )
        milvus = _FakeMilvusHybridClient(
            lambda expr, params: [
                {
                    "chunk_id": "h1",
                    "parent_id": "p_h1",
                    "chunk_type": "table_summary",
                    "entity_code": "600176.SH",
                    "entity_name": "中国巨石",
                    "report_year": 2025,
                    "source_file": "中国巨石2025年年度报告.pdf",
                    "page_num": 10,
                    "section_title": "主要会计数据",
                    "content": "中国巨石2025年营业收入158.56亿元，2024年148.76亿元",
                }
            ]
        )
        reranker = _FakeReranker(lambda txt: 0.92)
        rag_sub = create_rag_subgraph(
            embed_model=object(),
            embed_fn=_fake_embed_fn,
            milvus_client=milvus,
            rerank_model=reranker,
            min_hits_threshold=1,
            parent_fetcher=lambda pids: {
                "p_h1": {
                    "parent_id": "p_h1",
                    "block_type": "full_table",
                    "entity_name": "中国巨石",
                    "report_year": 2025,
                    "source_file": "中国巨石2025年年度报告.pdf",
                    "page_num": 10,
                    "section_title": "主要会计数据",
                    "content": "| 项目 | 2025年 | 2024年 |\n| --- | --- | --- |\n| 营业收入(亿元) | 158.56 | 148.76 |",
                }
            },
        )
        sql_sub = create_sql_subgraph(
            llm=sql_llm,
            pg_repo=_FakePGRepo(),
            sql_executor=lambda sql: (
                ["stock_code", "company_name", "report_period", "revenue"],
                [
                    {"stock_code": "600176.SH", "company_name": "中国巨石", "report_period": "2025-12-31", "revenue": Decimal("158.56")},
                    {"stock_code": "600176.SH", "company_name": "中国巨石", "report_period": "2024-12-31", "revenue": Decimal("148.76")},
                ],
            ),
        )
        merge_node = _CountingContextMergeNode()
        gen_llm = _FakeToolBoundLLM(
            tool_rounds=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc_yoy_1",
                            "name": "calc_yoy_growth",
                            "args": {"current_value": "158.56", "previous_value": "148.76"},
                        }
                    ],
                )
            ],
            final_answer_text="根据合并报表口径，中国巨石 2025 年营业收入为 158.56 亿元 [来源1][SQL1]，同比增长 6.5878%。",
        )

        graph = create_query_graph(
            nodes={
                "query_analyze": QueryAnalyzeNode(
                    llm=analyze_llm,
                    pg_repo=_FakePGRepo(),
                    history_fetcher=history_store.fetch,
                    date_provider=lambda: date(2026, 4, 15),
                ),
                "context_merge_node": merge_node,
                "generate_answer": GenerateAnswerNode(llm=gen_llm),
                "calc_tools_node": CalcToolsNode(),
                "final_output_node": FinalOutputNode(history_saver=history_store.save),
                "reject_node": RejectNode(history_saver=history_store.save),
                "clarify_node": ClarifyNode(history_saver=history_store.save),
            },
            rag_subgraph_instance=rag_sub,
            sql_subgraph_instance=sql_sub,
        )

        state = create_initial_query_state(
            "中国巨石2025年营收同比2024年增长了多少？",
            session_id="sess_hybrid_1",
            task_id="task_hybrid_1",
        )
        result = asyncio.run(graph.ainvoke(state))

        # 红线核心断言：hybrid 对称双路并行，context_merge_node 严格仅执行 1 次
        assert merge_node.execution_count == 1
        assert result["is_final"] is True
        assert result["tool_call_count"] == 1
        assert "6.5878%" in result["answer"]
        # 校验真实 Decimal 工具被正确执行并返回精确结果
        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        assert len(tool_msgs) == 1
        assert "6.5878%" in tool_msgs[0].content
        # 校验同时包含 SQL1 与 来源1 两条引用，且落盘 2 条历史消息（user + assistant）
        citation_ids = {c["citation_id"] for c in result["citations"]}
        assert citation_ids == {"SQL1", "来源1"}
        assert len(history_store.messages) == 2

    def test_hybrid_astream_events_no_concurrent_update_error(self) -> None:
        """回归验证：hybrid 模式走 astream_events(v2) 流式时，并行子图不回传 task_id 等共享键。"""
        history_store = _FakeHistoryStore()
        analyze_llm = _FakeStructuredLLM(
            [
                QueryAnalysisOutput(
                    route_type="hybrid",
                    rewritten_query="对比中国巨石2025年营业收入与财务指标表",
                    entity_codes=["600176.SH"],
                    entity_names=["中国巨石"],
                    years=[2025],
                    doc_categories=["financial_report"],
                )
            ]
        )
        sql_llm = _FakeStructuredLLM(
            [
                SqlGenerationOutput(
                    sql="SELECT stock_code, company_name, revenue FROM fin_data.company_financial_metrics WHERE stock_code = '600176.SH' LIMIT 5"
                )
            ]
        )
        milvus = _FakeMilvusHybridClient(
            lambda expr, params: [
                {
                    "chunk_id": "hs1",
                    "parent_id": "p_hs1",
                    "chunk_type": "text",
                    "entity_code": "600176.SH",
                    "entity_name": "中国巨石",
                    "report_year": 2025,
                    "source_file": "中国巨石2025年年度报告.pdf",
                    "page_num": 12,
                    "content": "中国巨石2025年营业收入158.56亿元。",
                }
            ]
        )
        rag_sub = create_rag_subgraph(
            embed_model=object(),
            embed_fn=_fake_embed_fn,
            milvus_client=milvus,
            rerank_model=_FakeReranker(lambda txt: 0.9),
            min_hits_threshold=1,
            parent_fetcher=lambda pids: {
                "p_hs1": {
                    "parent_id": "p_hs1",
                    "block_type": "text_parent",
                    "entity_name": "中国巨石",
                    "report_year": 2025,
                    "source_file": "中国巨石2025年年度报告.pdf",
                    "page_num": 12,
                    "content": "中国巨石2025年合并营业收入158.56亿元。",
                }
            },
        )
        sql_sub = create_sql_subgraph(
            llm=sql_llm,
            pg_repo=_FakePGRepo(),
            sql_executor=lambda sql: (
                ["stock_code", "company_name", "revenue"],
                [{"stock_code": "600176.SH", "company_name": "中国巨石", "revenue": Decimal("158.56")}],
            ),
        )

        # 确认两子图 stream_channels 严格收窄为各自 output_channels 且互斥
        assert set(rag_sub.stream_channels) == set(rag_sub.output_channels)
        assert set(sql_sub.stream_channels) == set(sql_sub.output_channels)
        assert set(rag_sub.stream_channels).isdisjoint(set(sql_sub.stream_channels))

        merge_node = _CountingContextMergeNode()
        gen_llm = _FakeToolBoundLLM(
            tool_rounds=[],
            final_answer_text="中国巨石2025年营业收入为158.56亿元[来源1][SQL1]。",
        )
        graph = create_query_graph(
            nodes={
                "query_analyze": QueryAnalyzeNode(
                    llm=analyze_llm,
                    pg_repo=_FakePGRepo(),
                    history_fetcher=history_store.fetch,
                    date_provider=lambda: date(2026, 4, 15),
                ),
                "context_merge_node": merge_node,
                "generate_answer": GenerateAnswerNode(llm=gen_llm),
                "calc_tools_node": CalcToolsNode(),
                "final_output_node": FinalOutputNode(history_saver=history_store.save),
                "reject_node": RejectNode(history_saver=history_store.save),
                "clarify_node": ClarifyNode(history_saver=history_store.save),
            },
            rag_subgraph_instance=rag_sub,
            sql_subgraph_instance=sql_sub,
        )

        async def _collect_final() -> Dict[str, Any]:
            state = create_initial_query_state(
                "对比中国巨石2025年年报营收与财务指标表",
                session_id="sess_hybrid_stream",
                task_id="task_hybrid_stream",
                is_stream=True,
            )
            final_out: Dict[str, Any] = {}
            async for ev in graph.astream_events(state, version="v2"):
                if ev.get("event") == "on_chain_end" and ev.get("name") == "final_output_node":
                    out = (ev.get("data") or {}).get("output")
                    if isinstance(out, dict):
                        final_out = out
            return final_out

        final_output = asyncio.run(_collect_final())
        assert merge_node.execution_count == 1
        assert final_output.get("is_final") is True
        assert "158.56" in str(final_output.get("answer") or "")
        assert {c["citation_id"] for c in (final_output.get("citations") or [])} == {"SQL1", "来源1"}

    def test_sql_only_skips_rag_and_rag_only_skips_sql(self) -> None:
        rag_calls = 0
        sql_calls = 0

        async def _fake_rag(state: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal rag_calls
            rag_calls += 1
            return {
                "rag_parent_blocks": [
                    {
                        "parent_id": "p1",
                        "block_type": "text_parent",
                        "source_file": "管理办法.pdf",
                        "content": "第十条 专业投资者认定标准...",
                        "score": 0.88,
                    }
                ],
                "rag_top_score": 0.88,
            }

        async def _fake_sql(state: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal sql_calls
            sql_calls += 1
            return {
                "generated_sql": "SELECT stock_code, roe FROM fin_data.company_financial_metrics LIMIT 5",
                "sql_result_rows": [{"stock_code": "600176.SH", "roe": Decimal("12.85")}],
                "sql_columns": ["stock_code", "roe"],
                "sql_error": "",
            }

        # 1) sql_only
        history_store = _FakeHistoryStore()
        g_sql = create_query_graph(
            nodes={
                "query_analyze": QueryAnalyzeNode(
                    llm=_FakeStructuredLLM([QueryAnalysisOutput(route_type="sql_only", rewritten_query="ROE前5的公司")]),
                    pg_repo=_FakePGRepo(),
                    history_fetcher=history_store.fetch,
                ),
                "rag_subgraph": _fake_rag,
                "sql_subgraph": _fake_sql,
                "rag_subgraph_hybrid": _fake_rag,
                "sql_subgraph_hybrid": _fake_sql,
                "generate_answer": GenerateAnswerNode(llm=_FakeToolBoundLLM([], "ROE 排名第 1 为中国巨石 12.85% [SQL1]。")),
                "final_output_node": FinalOutputNode(history_saver=history_store.save),
                "reject_node": RejectNode(history_saver=history_store.save),
                "clarify_node": ClarifyNode(history_saver=history_store.save),
            }
        )
        res_sql = asyncio.run(g_sql.ainvoke(create_initial_query_state("ROE前5的公司", session_id="s_sql")))
        assert res_sql["is_final"] is True
        assert sql_calls == 1
        assert rag_calls == 0

        # 2) rag_only
        g_rag = create_query_graph(
            nodes={
                "query_analyze": QueryAnalyzeNode(
                    llm=_FakeStructuredLLM([QueryAnalysisOutput(route_type="rag_only", rewritten_query="专业投资者认定标准")]),
                    pg_repo=_FakePGRepo(),
                    history_fetcher=history_store.fetch,
                ),
                "rag_subgraph": _fake_rag,
                "sql_subgraph": _fake_sql,
                "rag_subgraph_hybrid": _fake_rag,
                "sql_subgraph_hybrid": _fake_sql,
                "generate_answer": GenerateAnswerNode(llm=_FakeToolBoundLLM([], "根据《管理办法》第十条 [来源1]...")),
                "final_output_node": FinalOutputNode(history_saver=history_store.save),
                "reject_node": RejectNode(history_saver=history_store.save),
                "clarify_node": ClarifyNode(history_saver=history_store.save),
            }
        )
        res_rag = asyncio.run(g_rag.ainvoke(create_initial_query_state("专业投资者认定标准", session_id="s_rag")))
        assert res_rag["is_final"] is True
        assert rag_calls == 1
        assert sql_calls == 1  # 未新增

    def test_terminal_paths_reject_clarify_and_no_evidence_persist_history(self) -> None:
        # 1) 合规 reject
        hist_reject = _FakeHistoryStore()
        g_reject = create_query_graph(
            nodes={
                "query_analyze": QueryAnalyzeNode(
                    llm=_FakeStructuredLLM(
                        [
                            QueryAnalysisOutput(
                                route_type="reject",
                                rewritten_query="明天能不能满仓买中国巨石",
                                reject_reason="禁止提供具体买卖点与满仓操作建议",
                            )
                        ]
                    ),
                    pg_repo=_FakePGRepo(),
                    history_fetcher=hist_reject.fetch,
                ),
                "reject_node": RejectNode(history_saver=hist_reject.save),
                "clarify_node": ClarifyNode(history_saver=hist_reject.save),
                "final_output_node": FinalOutputNode(history_saver=hist_reject.save),
            }
        )
        r1 = asyncio.run(g_reject.ainvoke(create_initial_query_state("明天能不能满仓买中国巨石", session_id="s1")))
        assert r1["is_final"] is True
        assert "禁止提供具体买卖点" in r1["answer"]
        assert COMPLIANCE_DISCLAIMER in r1["answer"]
        assert len(hist_reject.messages) == 2

        # 2) 模糊提问 clarify
        hist_clarify = _FakeHistoryStore()
        g_clarify = create_query_graph(
            nodes={
                "query_analyze": QueryAnalyzeNode(
                    llm=_FakeStructuredLLM(
                        [
                            QueryAnalysisOutput(
                                route_type="clarify",
                                rewritten_query="去年净利润是多少？",
                                clarify_question="请问您想查询哪家上市公司 2025 年的净利润？",
                            )
                        ]
                    ),
                    pg_repo=_FakePGRepo(),
                    history_fetcher=hist_clarify.fetch,
                ),
                "reject_node": RejectNode(history_saver=hist_clarify.save),
                "clarify_node": ClarifyNode(history_saver=hist_clarify.save),
                "final_output_node": FinalOutputNode(history_saver=hist_clarify.save),
            }
        )
        r2 = asyncio.run(g_clarify.ainvoke(create_initial_query_state("去年净利润是多少？", session_id="s2")))
        assert r2["is_final"] is True
        assert "哪家上市公司" in r2["answer"]
        assert len(hist_clarify.messages) == 2

        # 3) 检索无有效证据 -> context_merge_node -> reject_node
        hist_empty = _FakeHistoryStore()

        async def _empty_rag(state: Dict[str, Any]) -> Dict[str, Any]:
            return {"rag_parent_blocks": [], "rag_top_score": 0.11}

        g_empty = create_query_graph(
            nodes={
                "query_analyze": QueryAnalyzeNode(
                    llm=_FakeStructuredLLM(
                        [QueryAnalysisOutput(route_type="rag_only", rewritten_query="火星科技2025年报净利润")]
                    ),
                    pg_repo=_FakePGRepo(),
                    history_fetcher=hist_empty.fetch,
                ),
                "rag_subgraph": _empty_rag,
                "reject_node": RejectNode(history_saver=hist_empty.save),
                "clarify_node": ClarifyNode(history_saver=hist_empty.save),
                "final_output_node": FinalOutputNode(history_saver=hist_empty.save),
            }
        )
        r3 = asyncio.run(g_empty.ainvoke(create_initial_query_state("火星科技2025年报净利润", session_id="s3")))
        assert r3["is_final"] is True
        assert r3["has_valid_evidence"] is False
        assert r3["answer"] == NO_EVIDENCE_REJECT_MESSAGE
        assert len(hist_empty.messages) == 2

    def test_tool_call_loop_circuit_breaker_stops_at_5_rounds(self) -> None:
        history_store = _FakeHistoryStore()
        # 故意配置 8 轮 tool_calls，验证在第 5 轮后强制熔断收敛
        endless_tool_msgs = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": f"tc_loop_{i}",
                        "name": "calc_expression",
                        "args": {"expression": f"{i} + 1"},
                    }
                ],
            )
            for i in range(1, 9)
        ]
        gen_llm = _FakeToolBoundLLM(
            tool_rounds=endless_tool_msgs,
            final_answer_text="已达到计算工具上限，综合现有计算结果与证据给出最终结论 [来源1]。",
        )

        async def _stub_rag(state: Dict[str, Any]) -> Dict[str, Any]:
            return {
                "rag_parent_blocks": [
                    {
                        "parent_id": "p_calc",
                        "block_type": "text_parent",
                        "source_file": "年报.pdf",
                        "content": "营业收入 100 亿元",
                        "score": 0.9,
                    }
                ],
                "rag_top_score": 0.9,
            }

        graph = create_query_graph(
            nodes={
                "query_analyze": QueryAnalyzeNode(
                    llm=_FakeStructuredLLM([QueryAnalysisOutput(route_type="rag_only", rewritten_query="复杂多步计算测试")]),
                    pg_repo=_FakePGRepo(),
                    history_fetcher=history_store.fetch,
                ),
                "rag_subgraph": _stub_rag,
                "generate_answer": GenerateAnswerNode(llm=gen_llm, max_tool_calls=5),
                "calc_tools_node": CalcToolsNode(),
                "final_output_node": FinalOutputNode(history_saver=history_store.save),
                "reject_node": RejectNode(history_saver=history_store.save),
                "clarify_node": ClarifyNode(history_saver=history_store.save),
            },
            max_tool_calls=5,
        )

        result = asyncio.run(graph.ainvoke(create_initial_query_state("复杂多步计算测试", session_id="s_loop")))
        assert result["is_final"] is True
        assert result["tool_call_count"] == 5
        assert gen_llm.bound_calls == 5
        assert gen_llm.unbound_calls == 1
        assert "最终结论" in result["answer"]
