"""智能问答业务服务与 `astream_events(version="v2")` → SSE 桥接（T-14）。

严格遵循 docs/DESIGN.md §2.2 与 AGENTS.md 红线 #1 / #9：
1. **Token 隔离防泄漏**：`on_chat_model_stream` 仅转发 `langgraph_node == "generate_answer"`
   且无 `tool_call_chunks` / `tool_calls` 的非空正文增量，杜绝结构化路由 JSON 与工具参数泄漏；
2. **三类终态完整闭环**：`final_output_node`、`reject_node`、`clarify_node` 任一结束
   (`is_final=True`) 均推送 `SSEEvent.FINAL`（携带 `answer`、`citations`、`route_type`、`session_id`）；
3. **异常与 `finally` 兜底**：异常或未产出终态的意外中止必推 `SSEEvent.ERROR`（同时提供 `error`/`message`），
   确保前端 SSE 绝不挂死；
4. 提供同步问答 (`run_query_sync`)、流式任务提交 (`submit_query_stream`) 及会话历史查询/清空。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Dict, List, Optional, Set
import uuid

from financial_rag.processor.query_process import (
    create_initial_query_state,
    query_graph as default_query_graph,
)
from financial_rag.schema.query_schema import (
    ClearHistoryResponse,
    HistoryItem,
    HistoryResponse,
    QueryResponse,
    StreamSubmitResponse,
)
from financial_rag.utils.sse_util import (
    SSEEvent,
    create_sse_queue,
    push_sse_event_async,
)
from financial_rag.utils.task_util import (
    TASK_STATUS_COMPLETED,
    TASK_STATUS_FAILED,
    TASK_STATUS_PROCESSING,
    _NODE_NAME_TO_CN,
    get_done_task_list,
    set_task_error,
    update_task_status,
)

logger = logging.getLogger(__name__)

STREAM_ANSWER_NODE = "generate_answer"
TERMINAL_NODE_NAMES = frozenset({"final_output_node", "reject_node", "clarify_node"})
PROGRESS_TRACKED_NODES = frozenset(
    {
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
    }
)


def _node_cn(node_name: str) -> str:
    return _NODE_NAME_TO_CN.get(node_name, node_name)


def extract_stream_delta_text(chunk: Any) -> str:
    """从 LangChain `AIMessageChunk` 安全提取纯文本增量（严格过滤工具调用分片）。"""
    if chunk is None:
        return ""

    # 红线：工具调用轮次的参数/名称 JSON 严禁泄漏到前端 DELTA
    if getattr(chunk, "tool_call_chunks", None):
        return ""
    if getattr(chunk, "tool_calls", None):
        return ""

    additional_kwargs = getattr(chunk, "additional_kwargs", None)
    if isinstance(additional_kwargs, dict):
        if additional_kwargs.get("tool_calls") or additional_kwargs.get("function_call"):
            return ""

    content = getattr(chunk, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type", "text") == "text" and item.get("text"):
                parts.append(str(item["text"]))
        return "".join(parts)
    return ""


def _is_top_level_node_event(event_name: str, metadata: Dict[str, Any]) -> bool:
    """判断 `on_chain_start` / `on_chain_end` 是否对应主图节点本身，避免内部 Runnable 重复推送。"""
    if event_name not in PROGRESS_TRACKED_NODES:
        return False
    langgraph_node = str(metadata.get("langgraph_node") or "")
    return not langgraph_node or langgraph_node == event_name


class QueryService:
    """智能问答同步执行、流式 SSE 桥接与会话历史管理服务。"""

    def __init__(
        self,
        *,
        graph: Optional[Any] = None,
        history_getter: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
        history_clearer: Optional[Callable[[str], int]] = None,
    ) -> None:
        self._graph = graph
        self._history_getter = history_getter
        self._history_clearer = history_clearer
        self._background_tasks: Set[asyncio.Task[Any]] = set()

    def _get_graph(self) -> Any:
        return self._graph if self._graph is not None else default_query_graph

    def _get_history_getter(self) -> Callable[[str, int], List[Dict[str, Any]]]:
        if self._history_getter is not None:
            return self._history_getter
        from financial_rag.utils.mongo_history_util import get_recent_messages

        return get_recent_messages

    def _get_history_clearer(self) -> Callable[[str], int]:
        if self._history_clearer is not None:
            return self._history_clearer
        from financial_rag.utils.mongo_history_util import clear_history

        return clear_history

    def _track_task(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    @staticmethod
    def _resolve_session_id(session_id: Optional[str]) -> str:
        clean = str(session_id or "").strip()
        return clean if clean else f"sess_{uuid.uuid4().hex[:12]}"

    async def run_query_sync(
        self,
        query: str,
        *,
        session_id: Optional[str] = None,
    ) -> QueryResponse:
        """同步模式执行查询主图，直接返回完整答案与结构化溯源列表。"""
        clean_query = str(query or "").strip()
        if not clean_query:
            raise ValueError("查询问题不能为空")

        resolved_session = self._resolve_session_id(session_id)
        task_id = f"q_{uuid.uuid4().hex[:12]}"

        await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_PROCESSING)
        state = create_initial_query_state(
            original_query=clean_query,
            session_id=resolved_session,
            task_id=task_id,
            is_stream=False,
        )

        try:
            final_state = await self._get_graph().ainvoke(state)
            await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_COMPLETED)
            done_list = await asyncio.to_thread(get_done_task_list, task_id)
            return QueryResponse(
                message="查询完成",
                session_id=resolved_session,
                answer=str(final_state.get("answer") or ""),
                citations=list(final_state.get("citations") or []),
                route_type=str(final_state.get("route_type") or ""),
                done_list=done_list,
            )
        except Exception as exc:
            logger.exception("同步问答执行失败 (task_id=%s, session_id=%s)", task_id, resolved_session)
            await asyncio.to_thread(set_task_error, task_id, str(exc))
            await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_FAILED)
            raise

    async def submit_query_stream(
        self,
        query: str,
        *,
        session_id: Optional[str] = None,
    ) -> StreamSubmitResponse:
        """流式模式提交问答任务：预先创建 `asyncio.Queue` 并派发后台消费协程。"""
        clean_query = str(query or "").strip()
        if not clean_query:
            raise ValueError("查询问题不能为空")

        resolved_session = self._resolve_session_id(session_id)
        task_id = f"q_{uuid.uuid4().hex[:12]}"

        # 必须在返回 task_id 前建好 SSE 队列，避免客户端抢先连接 /stream/{task_id} 时 404
        create_sse_queue(task_id)
        await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_PROCESSING)

        task = asyncio.create_task(
            self.run_query_stream(
                task_id=task_id,
                query=clean_query,
                session_id=resolved_session,
            ),
            name=f"query-stream-{task_id}",
        )
        self._track_task(task)

        logger.info("已提交流式问答任务 (task_id=%s, session_id=%s)", task_id, resolved_session)
        return StreamSubmitResponse(
            message="流式问答任务已创建",
            session_id=resolved_session,
            task_id=task_id,
        )

    async def run_query_stream(
        self,
        *,
        task_id: str,
        query: str,
        session_id: str,
    ) -> None:
        """消费 `query_graph.astream_events(state, version="v2")` 并向 SSE 队列推送标准事件。"""
        state = create_initial_query_state(
            original_query=str(query or "").strip(),
            session_id=session_id,
            task_id=task_id,
            is_stream=True,
        )

        final_sent = False
        route_type = ""
        done_nodes: List[str] = []
        running_nodes: List[str] = []

        try:
            async for ev in self._get_graph().astream_events(state, version="v2"):
                event_kind = str(ev.get("event") or "")
                event_name = str(ev.get("name") or "")
                metadata = ev.get("metadata") or {}
                data = ev.get("data") or {}
                langgraph_node = str(metadata.get("langgraph_node") or "")

                # 1. 节点开始 -> 推送 PROGRESS
                if event_kind == "on_chain_start" and _is_top_level_node_event(event_name, metadata):
                    if event_name not in running_nodes:
                        running_nodes.append(event_name)
                    await push_sse_event_async(
                        task_id,
                        SSEEvent.PROGRESS,
                        {
                            "stage": _node_cn(event_name),
                            "node": event_name,
                            "status": TASK_STATUS_PROCESSING,
                            "done_list": [_node_cn(n) for n in done_nodes],
                            "running_list": [_node_cn(n) for n in running_nodes],
                        },
                    )
                    continue

                # 2. LLM 流式增量 -> 严格仅放行 generate_answer 的非工具调用纯文本
                if event_kind == "on_chat_model_stream":
                    if langgraph_node != STREAM_ANSWER_NODE:
                        continue
                    delta_text = extract_stream_delta_text(data.get("chunk"))
                    if delta_text:
                        await push_sse_event_async(
                            task_id,
                            SSEEvent.DELTA,
                            {"delta": delta_text},
                        )
                    continue

                # 3. 节点结束 -> 捕获 route_type / 更新进度 / 终态推送 FINAL
                if event_kind == "on_chain_end":
                    output = data.get("output")

                    if event_name == "query_analyze" and isinstance(output, dict):
                        if output.get("route_type"):
                            route_type = str(output["route_type"])

                    if _is_top_level_node_event(event_name, metadata):
                        if event_name in running_nodes:
                            running_nodes.remove(event_name)
                        if event_name not in done_nodes:
                            done_nodes.append(event_name)

                        if (
                            event_name in TERMINAL_NODE_NAMES
                            and isinstance(output, dict)
                            and output.get("is_final")
                        ):
                            final_route = str(output.get("route_type") or route_type or "")
                            final_answer = str(output.get("answer") or "")
                            final_citations = list(output.get("citations") or [])

                            await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_COMPLETED)
                            await push_sse_event_async(
                                task_id,
                                SSEEvent.FINAL,
                                {
                                    "answer": final_answer,
                                    "citations": final_citations,
                                    "route_type": final_route,
                                    "session_id": session_id,
                                    "done_list": [_node_cn(n) for n in done_nodes],
                                },
                            )
                            final_sent = True
                        else:
                            await push_sse_event_async(
                                task_id,
                                SSEEvent.PROGRESS,
                                {
                                    "stage": _node_cn(event_name),
                                    "node": event_name,
                                    "status": TASK_STATUS_PROCESSING,
                                    "done_list": [_node_cn(n) for n in done_nodes],
                                    "running_list": [_node_cn(n) for n in running_nodes],
                                },
                            )

        except asyncio.CancelledError:
            err_msg = "流式问答任务已取消"
            await asyncio.to_thread(set_task_error, task_id, err_msg)
            await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_FAILED)
            if not final_sent:
                await push_sse_event_async(
                    task_id,
                    SSEEvent.ERROR,
                    {"error": err_msg, "message": err_msg, "session_id": session_id},
                )
                final_sent = True
            raise
        except Exception as exc:
            logger.exception("流式问答执行异常 (task_id=%s, session_id=%s)", task_id, session_id)
            err_msg = str(exc) or "流式问答执行发生未知错误"
            await asyncio.to_thread(set_task_error, task_id, err_msg)
            await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_FAILED)
            await push_sse_event_async(
                task_id,
                SSEEvent.ERROR,
                {"error": err_msg, "message": err_msg, "session_id": session_id},
            )
            final_sent = True
        finally:
            # 兜底：若事件流结束但未触发三类终态节点，强制推送 ERROR 关闭前端 SSE 连接
            if not final_sent:
                fallback_err = "问答流程意外结束，未产出终态结果"
                logger.error("%s (task_id=%s, session_id=%s)", fallback_err, task_id, session_id)
                await asyncio.to_thread(set_task_error, task_id, fallback_err)
                await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_FAILED)
                await push_sse_event_async(
                    task_id,
                    SSEEvent.ERROR,
                    {"error": fallback_err, "message": fallback_err, "session_id": session_id},
                )

    async def get_history(self, session_id: str, limit: int = 20) -> HistoryResponse:
        """读取指定会话最近历史消息（按时间正序返回）。"""
        clean_sid = str(session_id or "").strip()
        if not clean_sid:
            return HistoryResponse(session_id="", items=[])

        safe_limit = max(1, min(int(limit), 200))
        raw_records = await asyncio.to_thread(self._get_history_getter(), clean_sid, safe_limit)
        items: List[HistoryItem] = []
        for rec in raw_records or []:
            normalized = dict(rec)
            if "_id" in normalized and normalized["_id"] is not None:
                normalized["_id"] = str(normalized["_id"])
            elif "id" in normalized and normalized["id"] is not None:
                normalized["_id"] = str(normalized["id"])
            else:
                normalized["_id"] = ""
            items.append(HistoryItem.model_validate(normalized))
        return HistoryResponse(session_id=clean_sid, items=items)

    async def clear_session_history(self, session_id: str) -> ClearHistoryResponse:
        """清空指定会话的历史消息。"""
        clean_sid = str(session_id or "").strip()
        if not clean_sid:
            return ClearHistoryResponse(message="会话 ID 为空，未执行删除", deleted_count=0)

        deleted_count = int(await asyncio.to_thread(self._get_history_clearer(), clean_sid) or 0)
        return ClearHistoryResponse(
            message=f"已清空会话 {clean_sid} 的历史记录",
            deleted_count=deleted_count,
        )

    async def shutdown(self) -> None:
        """优雅关闭仍在运行的后台问答任务。"""
        if not self._background_tasks:
            return
        tasks = list(self._background_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


default_query_service = QueryService()
