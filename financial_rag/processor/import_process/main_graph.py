"""金融知识库异步导入主图装配（T-10，对齐 docs/DESIGN.md §4.2）。

拓扑结构：
  __start__ -> file_router
    ├── skip / error          -> __end__
    ├── pdf                   -> pdf_to_md_node -> md_img_node -> metadata_tag_node
    ├── md                    -> md_img_node    -> metadata_tag_node
    ├── faq_table             -> excel_to_faq_md -> metadata_tag_node
    │                                                └── table_summary_and_split_node
    │                                                      -> bge_embedding_node
    │                                                      -> import_milvus_node -> __end__
    └── excel                 -> excel_sql_loader -> __end__
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from langgraph.graph import END, START, StateGraph

from financial_rag.processor.import_process.nodes.excel_nodes import (
    ExcelSqlLoaderNode,
    ExcelToFaqMdNode,
)
from financial_rag.processor.import_process.nodes.file_router import FileRouterNode
from financial_rag.processor.import_process.nodes.meta_split_embed_milvus import (
    BgeEmbeddingNode,
    ImportMilvusNode,
    MetadataTagNode,
    TableSummaryAndSplitNode,
)
from financial_rag.processor.import_process.nodes.pdf_and_img import (
    MdImgNode,
    PdfToMdNode,
)
from financial_rag.processor.import_process.state import ImportGraphState

IMPORT_GRAPH_NODE_NAMES = (
    "file_router",
    "pdf_to_md_node",
    "md_img_node",
    "excel_to_faq_md",
    "metadata_tag_node",
    "table_summary_and_split_node",
    "bge_embedding_node",
    "import_milvus_node",
    "excel_sql_loader",
)

_ROUTE_BRANCH_TO_TARGET: Dict[str, str] = {
    "pdf": "pdf_to_md_node",
    "md": "md_img_node",
    "faq_table": "excel_to_faq_md",
    "excel": "excel_sql_loader",
    "skip": "END",
    "error": "END",
}


def route_after_file_router(state: ImportGraphState) -> str:
    """根据 `file_router` 产出的 `route_branch` 进行多分支条件路由。"""
    branch = str(state.get("route_branch") or "").strip().lower()
    return _ROUTE_BRANCH_TO_TARGET.get(branch, "END")


def create_import_graph(nodes: Optional[Dict[str, Any]] = None) -> Any:
    """构建并编译异步导入工作流图（支持通过 `nodes` 覆盖注入自定义节点实例）。"""
    default_nodes: Dict[str, Any] = {
        "file_router": FileRouterNode(),
        "pdf_to_md_node": PdfToMdNode(),
        "md_img_node": MdImgNode(),
        "excel_to_faq_md": ExcelToFaqMdNode(),
        "metadata_tag_node": MetadataTagNode(),
        "table_summary_and_split_node": TableSummaryAndSplitNode(),
        "bge_embedding_node": BgeEmbeddingNode(),
        "import_milvus_node": ImportMilvusNode(),
        "excel_sql_loader": ExcelSqlLoaderNode(),
    }
    if nodes:
        default_nodes.update(nodes)

    graph = StateGraph(ImportGraphState)

    for node_name in IMPORT_GRAPH_NODE_NAMES:
        graph.add_node(node_name, default_nodes[node_name])

    # 入口 -> 路由节点
    graph.add_edge(START, "file_router")

    # 6 路条件分发：pdf / md / faq_table / excel / skip|error -> END
    graph.add_conditional_edges(
        "file_router",
        route_after_file_router,
        {
            "pdf_to_md_node": "pdf_to_md_node",
            "md_img_node": "md_img_node",
            "excel_to_faq_md": "excel_to_faq_md",
            "excel_sql_loader": "excel_sql_loader",
            "END": END,
        },
    )

    # 非结构化与 FAQ 支路汇入 metadata_tag_node
    graph.add_edge("pdf_to_md_node", "md_img_node")
    graph.add_edge("md_img_node", "metadata_tag_node")
    graph.add_edge("excel_to_faq_md", "metadata_tag_node")

    # 非结构化入库主干
    graph.add_edge("metadata_tag_node", "table_summary_and_split_node")
    graph.add_edge("table_summary_and_split_node", "bge_embedding_node")
    graph.add_edge("bge_embedding_node", "import_milvus_node")
    graph.add_edge("import_milvus_node", END)

    # 结构化财务指标表入库终态
    graph.add_edge("excel_sql_loader", END)

    return graph.compile()


import_graph = create_import_graph()


def get_import_graph_ascii(compiled_graph: Optional[Any] = None) -> str:
    """输出导入工作流的 ASCII 骨架图（基于 LangGraph + grandalf）。"""
    target = compiled_graph if compiled_graph is not None else import_graph
    return target.get_graph().draw_ascii()


def get_import_graph_mermaid(compiled_graph: Optional[Any] = None) -> str:
    """输出导入工作流的 Mermaid 骨架图源码。"""
    target = compiled_graph if compiled_graph is not None else import_graph
    return target.get_graph().draw_mermaid()


if __name__ == "__main__":
    print("=== Financial RAG Import Graph (ASCII) ===")
    print(get_import_graph_ascii())
    print("\n=== Financial RAG Import Graph (Mermaid) ===")
    print(get_import_graph_mermaid())
