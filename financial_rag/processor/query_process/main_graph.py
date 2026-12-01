"""金融知识库异步检索与问答主图装配（T-13，对齐 docs/DESIGN.md §5.2）。

拓扑结构（5 态路由 + `hybrid` 严格 1 跳对称并行汇合 + 5 轮计算熔断 + 三类终态闭环）：
  __start__ -> query_analyze
    ├── reject    -> reject_node  -> __end__
    ├── clarify   -> clarify_node -> __end__
    ├── rag_only  -> rag_subgraph ──────────┐
    ├── sql_only  -> sql_subgraph ──────────┤
    └── hybrid    -> hybrid_dispatch        ├──> context_merge_node
                       ├── rag_subgraph_hybrid ──┘    ├── has_valid_evidence=False -> reject_node -> __end__
                       └── sql_subgraph_hybrid ──┘    └── has_valid_evidence=True  -> generate_answer
                                                                                       ├── tool_calls & count<5 -> calc_tools_node -> generate_answer
                                                                                       └── otherwise -> final_output_node -> __end__
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional, Union

from langchain_core.messages import AIMessage
from langchain_core.runnables.graph import MermaidDrawMethod
from langgraph.graph import END, START, StateGraph

from financial_rag.processor.query_process.nodes.merge_and_generate import (
    CalcToolsNode,
    ContextMergeNode,
    GenerateAnswerNode,
    MAX_TOOL_CALL_ROUNDS,
)
from financial_rag.processor.query_process.nodes.query_analyze import QueryAnalyzeNode
from financial_rag.processor.query_process.nodes.terminal_nodes import (
    ClarifyNode,
    FinalOutputNode,
    RejectNode,
)
from financial_rag.processor.query_process.state import QueryGraphState
from financial_rag.processor.query_process.subgraphs.rag_subgraph import (
    create_rag_subgraph,
)
from financial_rag.processor.query_process.subgraphs.sql_subgraph import (
    create_sql_subgraph,
)

QUERY_GRAPH_NODE_NAMES = (
    "query_analyze",
    "hybrid_dispatch",
    "rag_subgraph",
    "sql_subgraph",
    "rag_subgraph_hybrid",
    "sql_subgraph_hybrid",
    "context_merge_node",
    "generate_answer",
    "calc_tools_node",
    "final_output_node",
    "reject_node",
    "clarify_node",
)

_ROUTE_TYPE_TO_TARGET: Dict[str, str] = {
    "reject": "reject_node",
    "clarify": "clarify_node",
    "rag_only": "rag_subgraph",
    "sql_only": "sql_subgraph",
    "hybrid": "hybrid_dispatch",
}


async def _hybrid_dispatch_node(state: QueryGraphState) -> Dict[str, Any]:
    """`hybrid` 模式对称并行分发虚拟节点（严格返回空增量字典，不覆写任何字段）。"""
    return {}


def route_after_query_analyze(state: QueryGraphState) -> str:
    """5 态意图路由分发函数。"""
    route = str(state.get("route_type") or "").strip().lower()
    return _ROUTE_TYPE_TO_TARGET.get(route, "rag_subgraph")


def route_after_context_merge(state: QueryGraphState) -> str:
    """证据充分性校验路由：有有效证据进入推理，否则路由至无据拒答。"""
    return "generate_answer" if state.get("has_valid_evidence") else "reject_node"


def _make_route_after_generate(max_tool_calls: int):
    def route_after_generate_answer(state: QueryGraphState) -> str:
        messages = state.get("messages") or []
        tool_call_count = int(state.get("tool_call_count") or 0)
        if not messages:
            return "final_output_node"
        last_msg = messages[-1]
        tool_calls = getattr(last_msg, "tool_calls", None) if isinstance(last_msg, AIMessage) else None
        if tool_calls and tool_call_count < max_tool_calls:
            return "calc_tools_node"
        return "final_output_node"

    return route_after_generate_answer


def create_query_graph(
    nodes: Optional[Dict[str, Any]] = None,
    *,
    rag_subgraph_instance: Optional[Any] = None,
    sql_subgraph_instance: Optional[Any] = None,
    max_tool_calls: int = MAX_TOOL_CALL_ROUNDS,
) -> Any:
    """构建并编译异步金融检索与问答主图（支持通过 `nodes` 与子图实例覆盖注入）。"""
    rag_sub = rag_subgraph_instance if rag_subgraph_instance is not None else create_rag_subgraph()
    sql_sub = sql_subgraph_instance if sql_subgraph_instance is not None else create_sql_subgraph()

    default_nodes: Dict[str, Any] = {
        "query_analyze": QueryAnalyzeNode(),
        "hybrid_dispatch": _hybrid_dispatch_node,
        "rag_subgraph": rag_sub,
        "sql_subgraph": sql_sub,
        "rag_subgraph_hybrid": rag_sub,
        "sql_subgraph_hybrid": sql_sub,
        "context_merge_node": ContextMergeNode(),
        "generate_answer": GenerateAnswerNode(max_tool_calls=max_tool_calls),
        "calc_tools_node": CalcToolsNode(),
        "final_output_node": FinalOutputNode(),
        "reject_node": RejectNode(),
        "clarify_node": ClarifyNode(),
    }
    if nodes:
        default_nodes.update(nodes)

    graph = StateGraph(QueryGraphState)

    for node_name in QUERY_GRAPH_NODE_NAMES:
        graph.add_node(node_name, default_nodes[node_name])

    # 入口 -> 5 态意图分析
    graph.add_edge(START, "query_analyze")

    # 5 态条件分发
    graph.add_conditional_edges(
        "query_analyze",
        route_after_query_analyze,
        {
            "reject_node": "reject_node",
            "clarify_node": "clarify_node",
            "rag_subgraph": "rag_subgraph",
            "sql_subgraph": "sql_subgraph",
            "hybrid_dispatch": "hybrid_dispatch",
        },
    )

    # hybrid 严格 1 跳对称并行分发
    graph.add_edge("hybrid_dispatch", "rag_subgraph_hybrid")
    graph.add_edge("hybrid_dispatch", "sql_subgraph_hybrid")

    # 单路 / 对称并行双路汇合至 context_merge_node
    graph.add_edge("rag_subgraph", "context_merge_node")
    graph.add_edge("sql_subgraph", "context_merge_node")
    graph.add_edge("rag_subgraph_hybrid", "context_merge_node")
    graph.add_edge("sql_subgraph_hybrid", "context_merge_node")

    # 证据充分性分流
    graph.add_conditional_edges(
        "context_merge_node",
        route_after_context_merge,
        {
            "generate_answer": "generate_answer",
            "reject_node": "reject_node",
        },
    )

    # generate_answer <-> calc_tools_node ReAct 循环（上限 5 轮熔断）
    graph.add_conditional_edges(
        "generate_answer",
        _make_route_after_generate(int(max_tool_calls)),
        {
            "calc_tools_node": "calc_tools_node",
            "final_output_node": "final_output_node",
        },
    )
    graph.add_edge("calc_tools_node", "generate_answer")

    # 三类合法终态统一收口至 END
    graph.add_edge("final_output_node", END)
    graph.add_edge("reject_node", END)
    graph.add_edge("clarify_node", END)

    return graph.compile()


query_graph = create_query_graph()


def get_query_graph_ascii(compiled_graph: Optional[Any] = None, *, xray: bool = False) -> str:
    """输出检索工作流的 ASCII 骨架图（基于 LangGraph + grandalf）。"""
    target = compiled_graph if compiled_graph is not None else query_graph
    return target.get_graph(xray=xray).draw_ascii()


def get_query_graph_mermaid(compiled_graph: Optional[Any] = None, *, xray: bool = False) -> str:
    """输出检索工作流的 Mermaid 骨架图源码。"""
    target = compiled_graph if compiled_graph is not None else query_graph
    return target.get_graph(xray=xray).draw_mermaid()


def export_query_graph_png(
    output_path: Optional[Union[str, Path]] = None,
    compiled_graph: Optional[Any] = None,
    *,
    xray: bool = False,
    draw_method: Optional[MermaidDrawMethod] = None,
    max_retries: int = 2,
    retry_delay: float = 1.0,
) -> Path:
    """将检索工作流骨架图渲染并保存为 PNG 图片。

    - 默认使用 `MermaidDrawMethod.API`（mermaid.ink 渲染）；
    - 若未显式指定 `draw_method` 且 API 失败、同时本地已安装 `pyppeteer`，自动回退至 `MermaidDrawMethod.PYPPETEER`。
    """
    target = compiled_graph if compiled_graph is not None else query_graph
    docs_dir = Path(__file__).resolve().parents[2] / "docs"
    default_name = "query_graph_xray.png" if xray else "query_graph.png"
    save_path = Path(output_path) if output_path is not None else (docs_dir / default_name)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    graph_view = target.get_graph(xray=xray)
    method = draw_method or MermaidDrawMethod.API

    try:
        png_bytes = graph_view.draw_mermaid_png(
            draw_method=method,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
    except Exception:
        if draw_method is None and importlib.util.find_spec("pyppeteer") is not None:
            png_bytes = graph_view.draw_mermaid_png(
                draw_method=MermaidDrawMethod.PYPPETEER,
            )
        else:
            raise

    save_path.write_bytes(png_bytes)
    return save_path


if __name__ == "__main__":
    top_png = export_query_graph_png(xray=False)
    xray_png = export_query_graph_png(xray=True)
    print(f"已导出检索工作流顶层骨架图: {top_png}")
    print(f"已导出检索工作流展开骨架图: {xray_png}")
