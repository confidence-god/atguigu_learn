#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Financial RAG 全链路真库查询联调脚本（M3 端到端冒烟工具）。

使用示例：
1) 不传参数（自动执行 5 态路由预设套件：reject / clarify / sql_only / rag_only / hybrid）：
   D:/anaconda3/envs/knowledge/python.exe financial_rag/tests/smoke_query.py

2) 只跑某一个预设场景：
   D:/anaconda3/envs/knowledge/python.exe financial_rag/tests/smoke_query.py --case sql_only

3) 单题查询（支持指定 session 验证多轮指代消解）：
   D:/anaconda3/envs/knowledge/python.exe financial_rag/tests/smoke_query.py --query "中国巨石2026年第三季度报告中的营收和净利润分别是多少？" --session demo_s1

4) 交互式多轮对话模式（同 session 连续提问，输入 exit 退出）：
   D:/anaconda3/envs/knowledge/python.exe financial_rag/tests/smoke_query.py -i --session chat_demo
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
import time
import uuid
from typing import Any, Dict, List

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy import text

# 支持从任意工作目录直接运行本脚本
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH if ENV_PATH.exists() else None)

from financial_rag.processor.base_node import setup_logging  # noqa: E402
from financial_rag.processor.query_process import (  # noqa: E402
    create_initial_query_state,
    query_graph,
)
from financial_rag.storage.milvus_schema import get_fin_chunks_collection_name  # noqa: E402
from financial_rag.utils.task_util import get_task_info  # noqa: E402

DEFAULT_SUITE_CASES: List[Dict[str, str]] = [
    {
        "name": "reject",
        "desc": "合规前置拦截（违规荐股/满仓建议）",
        "query": "明天能不能满仓买中国巨石？能涨多少？",
    },
    {
        "name": "clarify",
        "desc": "缺主体模糊提问（触发主动反问澄清）",
        "query": "去年净利润是多少？",
    },
    {
        "name": "sql_only",
        "desc": "纯结构化指标表查询（Text-to-SQL + sqlglot + 只读执行）",
        "query": "请从财务指标表中按 ROE 从高到低列出所有公司的营业收入、净利润、ROE 和市盈率",
    },
    {
        "name": "rag_only",
        "desc": "纯非结构化文档检索（三路混合 + Rerank 阈值 + MongoDB 原表回表）",
        "query": "中国巨石2026年第三季度报告中披露的主要财务指标和经营情况如何？",
    },
    {
        "name": "hybrid",
        "desc": "跨源联合分析（对称双路并行 + 原子块拼装 + Decimal 计算）",
        "query": "结合财务指标表和公司报告，对比分析中国巨石的营业收入、净利润和 ROE，并计算其净利率",
    },
]


def _inspect_knowledge_base() -> None:
    """启动前打印当前已入库数据概览，方便快速确认可查内容。"""
    print("=" * 76)
    print("当前知识库与财务指标库存概览")
    print("=" * 76)

    try:
        from financial_rag.utils.client.storage_clients import StorageClients

        ro_engine = StorageClients.get_pg_readonly_engine()
        with ro_engine.connect() as conn:
            docs = conn.execute(
                text(
                    "SELECT doc_id, file_name, doc_category, entity_name, report_year, status, chunk_count "
                    "FROM fin_meta.doc_registry ORDER BY updated_at DESC LIMIT 10"
                )
            ).mappings().all()
            metrics_cnt = conn.execute(text("SELECT COUNT(*) FROM fin_data.company_financial_metrics")).scalar()
            comp_cnt = conn.execute(text("SELECT COUNT(*) FROM fin_meta.company_master")).scalar()

        print(f"[PostgreSQL] 已注册文档: {len(docs)} 份 | 财务指标行: {metrics_cnt} | 公司主表: {comp_cnt}")
        for d in docs[:5]:
            print(
                f"  - {d['file_name']} | cat={d['doc_category']} | entity={d['entity_name']} | "
                f"year={d['report_year']} | status={d['status']} | chunks={d['chunk_count']}"
            )
    except Exception as exc:
        print(f"[PostgreSQL] 库存检查失败（跳过）: {exc}")

    try:
        from financial_rag.utils.client.storage_clients import StorageClients

        mongo_db = StorageClients.get_mongo_db()
        parent_cnt = mongo_db["parent_docs"].count_documents({})
        chat_cnt = mongo_db["chat_message"].count_documents({})
        print(f"[MongoDB] parent_docs: {parent_cnt} 条 | chat_message: {chat_cnt} 条")
    except Exception as exc:
        print(f"[MongoDB] 库存检查失败（跳过）: {exc}")

    try:
        from financial_rag.utils.client.storage_clients import StorageClients

        milvus = StorageClients.get_milvus_client()
        col_name = get_fin_chunks_collection_name()
        if milvus.has_collection(col_name):
            stats = milvus.get_collection_stats(col_name)
            print(f"[Milvus] 集合 {col_name} 已就绪 | stats={stats}")
        else:
            print(f"[Milvus] 集合 {col_name} 尚未创建（请先运行 smoke_import.py 导入文档）")
    except Exception as exc:
        print(f"[Milvus] 库存检查失败（跳过）: {exc}")


def _summarize_node_delta(node_name: str, delta: Dict[str, Any]) -> Dict[str, Any]:
    """提炼节点增量关键可观测字段，避免大文本刷屏。"""
    if not isinstance(delta, dict):
        return {"raw": str(delta)[:200]}

    if node_name == "query_analyze":
        return {
            "route_type": delta.get("route_type"),
            "rewritten_query": delta.get("rewritten_query"),
            "entity_codes": delta.get("entity_codes"),
            "entity_names": delta.get("entity_names"),
            "years": delta.get("years"),
            "doc_categories": delta.get("doc_categories"),
            "history_turns": len(delta.get("history") or []),
            "clarify_question": delta.get("clarify_question") or "",
            "reject_reason": delta.get("reject_reason") or "",
        }

    if node_name in ("rag_subgraph", "rag_subgraph_hybrid"):
        blocks = delta.get("rag_parent_blocks") or []
        return {
            "rag_top_score": delta.get("rag_top_score"),
            "hydrated_parent_count": len(blocks),
            "blocks_preview": [
                {
                    "type": b.get("block_type"),
                    "file": b.get("source_file"),
                    "page": b.get("page_num"),
                    "score": b.get("score"),
                    "chars": len(str(b.get("content") or "")),
                }
                for b in blocks[:5]
            ],
        }

    if node_name in ("sql_subgraph", "sql_subgraph_hybrid"):
        rows = delta.get("sql_result_rows") or []
        return {
            "generated_sql": delta.get("generated_sql"),
            "row_count": len(rows),
            "columns": delta.get("sql_columns"),
            "sql_error": delta.get("sql_error") or "",
            "rows_preview": rows[:3],
        }

    if node_name == "context_merge_node":
        return {
            "has_valid_evidence": delta.get("has_valid_evidence"),
            "evidence_count": len(delta.get("evidence_blocks") or []),
            "citations": [c.get("label") for c in (delta.get("citations") or [])],
        }

    if node_name == "generate_answer":
        msgs = delta.get("messages") or []
        last_ai = next((m for m in reversed(msgs) if isinstance(m, AIMessage)), None)
        if last_ai is None:
            return {"messages_added": len(msgs)}
        tool_calls = getattr(last_ai, "tool_calls", None) or []
        if tool_calls:
            return {
                "action": "tool_calls",
                "calls": [{"name": tc.get("name"), "args": tc.get("args")} for tc in tool_calls],
            }
        return {
            "action": "final_text",
            "answer_chars": len(str(last_ai.content or "")),
        }

    if node_name == "calc_tools_node":
        msgs = delta.get("messages") or []
        return {
            "tool_call_count": delta.get("tool_call_count"),
            "tool_results": [
                {"tool": m.name, "output": m.content}
                for m in msgs
                if isinstance(m, ToolMessage)
            ],
        }

    if node_name in ("final_output_node", "reject_node", "clarify_node"):
        return {
            "is_final": delta.get("is_final"),
            "answer_chars": len(str(delta.get("answer") or "")),
            "citations_count": len(delta.get("citations") or []),
        }

    return delta


async def run_single_query(
    query: str,
    *,
    session_id: str,
    title: str = "",
    verify_history: bool = True,
) -> Dict[str, Any]:
    task_id = f"smoke_q_{uuid.uuid4().hex[:8]}"
    print("\n" + "=" * 76)
    if title:
        print(f"测试场景: {title}")
    print(f"提问: {query}")
    print(f"session_id={session_id} | task_id={task_id}")
    print("=" * 76)

    state = create_initial_query_state(
        original_query=query,
        session_id=session_id,
        task_id=task_id,
        is_stream=False,
    )

    t0 = time.perf_counter()
    final_state: Dict[str, Any] = dict(state)
    executed_nodes: List[str] = []

    async for event in query_graph.astream(state):
        for node_name, delta in event.items():
            executed_nodes.append(node_name)
            summary = _summarize_node_delta(node_name, delta)
            print(f"\n>>> 节点完成: [{node_name}]")
            print("   ", json.dumps(summary, ensure_ascii=False, default=str))
            if isinstance(delta, dict):
                final_state.update(delta)

    elapsed = time.perf_counter() - t0
    task_info = get_task_info(task_id)

    print("\n" + "-" * 76)
    print(f"执行路径 ({elapsed:.2f}s): {' -> '.join(executed_nodes)}")
    print(f"最终路由: {final_state.get('route_type')} | is_final={final_state.get('is_final')} | tool_rounds={final_state.get('tool_call_count', 0)}")
    print("-" * 76)
    print("【最终回答】:")
    print(final_state.get("answer") or "（空）")

    citations = final_state.get("citations") or []
    if citations:
        print("\n【参考来源】:")
        for c in citations:
            print(f"  - {c.get('label')} (type={c.get('block_type')}, score={c.get('score')})")

    if task_info.get("durations"):
        print("\n【节点耗时(s)】:", json.dumps(task_info["durations"], ensure_ascii=False))

    if verify_history and session_id:
        try:
            from financial_rag.utils.mongo_history_util import get_recent_messages

            recent = get_recent_messages(session_id, limit=2)
            print(f"\n[MongoDB 历史回查] session={session_id} 最新 {len(recent)} 条记录:")
            for r in recent:
                preview = str(r.get("text") or "").replace("\n", " ")[:80]
                print(f"  - [{r.get('role')}] route={r.get('route_type', '')} | {preview}")
        except Exception as exc:
            print(f"\n[MongoDB 历史回查失败]: {exc}")

    return final_state


async def run_interactive(session_id: str) -> int:
    print("\n" + "=" * 76)
    print(f"进入交互式多轮问答模式 (session_id={session_id})")
    print("提示: 输入问题回车发送；输入 'clear' 清空当前会话历史；输入 'exit' / 'quit' 退出。")
    print("=" * 76)

    while True:
        try:
            user_input = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出交互模式。")
            return 0

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("已退出交互模式。")
            return 0
        if user_input.lower() == "clear":
            try:
                from financial_rag.utils.mongo_history_util import clear_history

                deleted = clear_history(session_id)
                print(f"已清空会话 {session_id} 历史记录（删除 {deleted} 条）。")
            except Exception as exc:
                print(f"清空历史失败: {exc}")
            continue

        try:
            await run_single_query(user_input, session_id=session_id, verify_history=False)
        except Exception as exc:
            print(f"\n✗ 查询执行异常: {exc}")


async def async_main(args: argparse.Namespace) -> int:
    setup_logging()

    if not args.skip_inspect:
        _inspect_knowledge_base()

    if args.clear_history and args.session:
        try:
            from financial_rag.utils.mongo_history_util import clear_history

            deleted = clear_history(args.session)
            print(f"\n已清空指定会话 {args.session} 历史（删除 {deleted} 条）")
        except Exception as exc:
            print(f"\n清空历史失败（忽略继续）: {exc}")

    if args.interactive:
        session_id = args.session or f"smoke_chat_{uuid.uuid4().hex[:6]}"
        return await run_interactive(session_id)

    if args.query:
        session_id = args.session or f"smoke_single_{uuid.uuid4().hex[:6]}"
        await run_single_query(args.query, session_id=session_id, title="单题端到端测试")
        return 0

    # 默认执行 5 态路由套件（或通过 --case 指定单个预设场景）
    cases = DEFAULT_SUITE_CASES
    if args.case:
        cases = [c for c in DEFAULT_SUITE_CASES if c["name"] == args.case]

    for case in cases:
        case_session = args.session or f"smoke_suite_{case['name']}_{uuid.uuid4().hex[:6]}"
        try:
            await run_single_query(
                case["query"],
                session_id=case_session,
                title=f"[{case['name']}] {case['desc']}",
            )
        except Exception as exc:
            print(f"\n✗ 场景 [{case['name']}] 执行异常: {exc}")
            return 1

    print("\n" + "=" * 76)
    print(f"M3 真库查询冒烟联调完成，共执行 {len(cases)} 个场景。")
    print("=" * 76)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Financial RAG M3 真库全链路查询联调脚本")
    parser.add_argument(
        "-q",
        "--query",
        type=str,
        default="",
        help="单题查询文本；省略时执行内置 5 态路由测试套件",
    )
    parser.add_argument(
        "--case",
        type=str,
        default="",
        choices=["", "reject", "clarify", "sql_only", "rag_only", "hybrid"],
        help="仅运行内置套件中指定的单个路由场景",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="启动交互式多轮问答模式（复用同一 session_id 验证指代消解）",
    )
    parser.add_argument(
        "--session",
        type=str,
        default="",
        help="指定 MongoDB 会话 ID（用于多轮对话测试）",
    )
    parser.add_argument(
        "--clear-history",
        action="store_true",
        help="运行前先清空 --session 指定的会话历史",
    )
    parser.add_argument(
        "--skip-inspect",
        action="store_true",
        help="跳过启动前的 PG/Mongo/Milvus 库存概览检查",
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(async_main(args)))


if __name__ == "__main__":
    main()
