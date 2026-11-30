"""全异步 SSE 流式推送工具（基于 asyncio.Queue，对齐 docs/DESIGN.md §2.2）。

核心升级（T-02）：
1. 底层队列从同步 queue.Queue 升级为原生 asyncio.Queue，零线程切换开销；
2. 支持 15s 默认心跳保活（`: ping\n\n`），避免复杂 SQL + 计算超过网关空闲超时；
3. 收到 FINAL 或 ERROR 终态事件后立即退出循环并在 finally 中释放队列，彻底杜绝连接挂死与泄漏；
4. 提供 `push_sse_event_async`（协程推荐）与 `push_sse_event`（支持同循环与跨线程安全调用）。
"""

import asyncio
import json
import logging
from typing import Any, AsyncGenerator, Dict, Optional

from fastapi import Request

logger = logging.getLogger(__name__)

DEFAULT_HEARTBEAT_INTERVAL = 15.0
SSE_HEARTBEAT_FRAME = ": ping\n\n"


class SSEEvent:
    PROGRESS = "progress"  # 节点执行进度（含 rag_subgraph / sql_subgraph / calc_tools 等）
    DELTA = "delta"        # 最终答案流式增量文本
    FINAL = "final"        # 最终完整答案（覆盖 final_output_node / reject_node / clarify_node）
    ERROR = "error"        # 异常终止事件


_task_stream: Dict[str, asyncio.Queue] = {}
_task_loops: Dict[str, asyncio.AbstractEventLoop] = {}


def get_sse_queue(task_id: str) -> Optional[asyncio.Queue]:
    """获取指定任务对应的 asyncio.Queue。"""
    return _task_stream.get(task_id)


def create_sse_queue(task_id: str) -> asyncio.Queue:
    """为指定任务创建并注册 asyncio.Queue（若处于运行中事件循环则绑定循环引用）。"""
    q: asyncio.Queue = asyncio.Queue()
    _task_stream[task_id] = q
    try:
        _task_loops[task_id] = asyncio.get_running_loop()
    except RuntimeError:
        _task_loops.pop(task_id, None)
    return q


def remove_sse_queue(task_id: str) -> None:
    """移除并释放指定任务的 SSE 队列。"""
    _task_stream.pop(task_id, None)
    _task_loops.pop(task_id, None)


def _sse_pack(event: str, data: Dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


def push_sse_event(task_id: str, event: str, data: Dict[str, Any]) -> bool:
    """推送事件到 SSE 队列（兼容同事件循环调用与工作线程跨线程安全投递）。"""
    stream_queue = get_sse_queue(task_id)
    if stream_queue is None:
        return False

    item = {"event": event, "data": data}
    target_loop = _task_loops.get(task_id)

    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None

    if target_loop is not None and target_loop.is_running() and current_loop is not target_loop:
        target_loop.call_soon_threadsafe(stream_queue.put_nowait, item)
        return True

    stream_queue.put_nowait(item)
    return True


async def push_sse_event_async(task_id: str, event: str, data: Dict[str, Any]) -> bool:
    """协程内异步推送事件到 SSE 队列。"""
    stream_queue = get_sse_queue(task_id)
    if stream_queue is None:
        return False
    await stream_queue.put({"event": event, "data": data})
    return True


async def sse_generator(
    task_id: str,
    request: Request,
    *,
    heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
) -> AsyncGenerator[str, None]:
    """SSE 异步事件流消费者，支持心跳保活与终态自动收尾释放队列。"""
    sse_queue = _task_stream.get(task_id)
    if sse_queue is None:
        yield _sse_pack(SSEEvent.ERROR, {"message": f"未找到任务流: {task_id}"})
        return

    # 消费侧绑定当前运行中的事件循环，便于外部工作线程安全投递
    _task_loops[task_id] = asyncio.get_running_loop()

    try:
        while True:
            if await request.is_disconnected():
                logger.info("SSE 客户端已断开连接 (task_id=%s)", task_id)
                return

            try:
                msg = await asyncio.wait_for(sse_queue.get(), timeout=heartbeat_interval)
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    return
                yield SSE_HEARTBEAT_FRAME
                continue

            event_type = msg.get("event", SSEEvent.PROGRESS)
            event_data = msg.get("data", {})
            yield _sse_pack(event_type, event_data)

            # 终态事件发送后立即退出，避免连接泄漏或前端挂死
            if event_type in (SSEEvent.FINAL, SSEEvent.ERROR):
                break
    except (ConnectionResetError, BrokenPipeError):
        return
    except asyncio.CancelledError:
        raise
    finally:
        remove_sse_queue(task_id)
