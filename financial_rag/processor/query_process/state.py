"""检索工作流（Query Graph）及双路独立子图状态定义（T-11 / T-12）。

严格遵循 docs/DESIGN.md §5.1 与 AGENTS.md 红线 #3：
1. 主图 `QueryGraphState` 明确划分各支路写入边界；
2. `rag_subgraph` 与 `sql_subgraph` 使用独立的 `input_schema` / `output_schema`，
   保证 `hybrid` 模式下双路并行汇合时输出键集合绝对互斥：
   - RAG 支路仅输出：`rag_parent_blocks`, `rag_top_score`
   - SQL 支路仅输出：`generated_sql`, `sql_result_rows`, `sql_columns`, `sql_error`
   从根本上杜绝 LangGraph 并行分支共享键覆盖冲突（`InvalidUpdateError`）。
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from financial_rag.prompt.schemas import RouteType


class QueryGraphState(TypedDict, total=False):
    """金融检索与问答主图状态。"""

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
    rag_parent_blocks: List[Dict[str, Any]]
    rag_top_score: float

    # SQL 支路输出（仅 sql_subgraph 写入）
    generated_sql: str
    sql_result_rows: List[Dict[str, Any]]
    sql_columns: List[str]
    sql_error: str

    # context_merge_node 输出
    has_valid_evidence: bool
    evidence_blocks: List[Dict[str, Any]]
    citations: List[Dict[str, Any]]
    system_prompt: str
    context_prompt: str

    # generate_answer <-> calc_tools ReAct 循环状态
    messages: Annotated[List[BaseMessage], add_messages]
    tool_call_count: int

    # 终态输出（final_output_node / reject_node / clarify_node 写入）
    answer: str
    is_final: bool


# =============================================================================
# RAG 独立子图 Schema（与 SQL 子图输出严格互斥）
# =============================================================================


class RagSubgraphInput(TypedDict, total=False):
    """RAG 子图从主图读取的输入字段。"""

    task_id: str
    is_stream: bool
    original_query: str
    rewritten_query: str
    entity_codes: List[str]
    entity_names: List[str]
    years: List[int]
    doc_categories: List[str]


class RagSubgraphOutput(TypedDict, total=False):
    """RAG 子图向主图回写的唯一输出字段集合（严禁写入任何共享键）。"""

    rag_parent_blocks: List[Dict[str, Any]]
    rag_top_score: float


class RagSubgraphState(RagSubgraphInput, RagSubgraphOutput, total=False):
    """RAG 子图内部全量状态（包含子图私有中间产物，不会泄漏回主图）。"""

    query_dense_vector: List[float]
    query_sparse_vector: Dict[int, float]
    milvus_hits: List[Dict[str, Any]]
    filter_level: int
    reranked_chunks: List[Dict[str, Any]]


# =============================================================================
# SQL 独立子图 Schema（与 RAG 子图输出严格互斥）
# =============================================================================


class SqlSubgraphInput(TypedDict, total=False):
    """SQL 子图从主图读取的输入字段。"""

    task_id: str
    is_stream: bool
    original_query: str
    rewritten_query: str
    entity_codes: List[str]
    entity_names: List[str]
    years: List[int]


class SqlSubgraphOutput(TypedDict, total=False):
    """SQL 子图向主图回写的唯一输出字段集合（严禁写入任何共享键）。"""

    generated_sql: str
    sql_result_rows: List[Dict[str, Any]]
    sql_columns: List[str]
    sql_error: str


class SqlSubgraphState(SqlSubgraphInput, SqlSubgraphOutput, total=False):
    """SQL 子图内部全量状态（包含子图私有中间产物，不会泄漏回主图）。"""

    table_catalog_text: str
    retry_count: int
    sql_security_blocked: bool


def create_initial_query_state(
    original_query: str,
    *,
    session_id: str = "",
    task_id: str = "",
    is_stream: bool = False,
) -> QueryGraphState:
    """构造标准化的初始 `QueryGraphState` 字典。"""
    return QueryGraphState(
        session_id=str(session_id or "").strip(),
        task_id=str(task_id or "").strip(),
        original_query=str(original_query or "").strip(),
        is_stream=bool(is_stream),
        history=[],
        rewritten_query="",
        entity_codes=[],
        entity_names=[],
        years=[],
        doc_categories=[],
        reject_reason="",
        clarify_question="",
        rag_parent_blocks=[],
        rag_top_score=0.0,
        generated_sql="",
        sql_result_rows=[],
        sql_columns=[],
        sql_error="",
        has_valid_evidence=False,
        evidence_blocks=[],
        citations=[],
        system_prompt="",
        context_prompt="",
        messages=[],
        tool_call_count=0,
        answer="",
        is_final=False,
    )
