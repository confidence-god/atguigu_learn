"""SSE 流式推送工具（迁移自 knowledge/utils/sse_util.py）。

修复项：
1. 新增 SSEEvent.ERROR 事件类型；
2. 收到 FINAL 或 ERROR 事件后自动跳出消费循环并释放队列，避免前端断连前连接泄漏。
"""

import asyncio
import json
import logging
import queue
from typing import Any, AsyncGenerator, Dict, Optional

from fastapi import Request

logger = logging.getLogger(__name__)


class SSEEvent:
    PROGRESS = "progress"  # 节点执行进度（含 calc_tools / sql_query 中间状态）
    DELTA = "delta"        # 最终答案流式增量文本
    FINAL = "final"        # 最终完整答案（含正常回答与 reject_node 合规拒答）
    ERROR = "error"        # 异常终止事件


_task_stream: Dict[str, queue.Queue] = {}


def get_sse_queue(task_id: str) -> Optional[queue.Queue]:
    return _task_stream.get(task_id)


def create_sse_queue(task_id: str) -> queue.Queue:
    q: queue.Queue = queue.Queue()
    _task_stream[task_id] = q
    return q


def remove_sse_queue(task_id: str) -> None:
    _task_stream.pop(task_id, None)


def _sse_pack(event: str, data: Dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def push_sse_event(task_id: str, event: str, data: Dict[str, Any]) -> None:
    """通过 task_id 推送事件到 SSE 队列。"""
    stream_queue = get_sse_queue(task_id)
    if stream_queue is not None:
        stream_queue.put({"event": event, "data": data})


async def sse_generator(task_id: str, request: Request) -> AsyncGenerator[str, None]:
    """SSE 事件流消费者。"""
    sse_queue = _task_stream.get(task_id)
    if sse_queue is None:
        yield _sse_pack(SSEEvent.ERROR, {"message": f"未找到任务流: {task_id}"})
        return

    loop = asyncio.get_running_loop()
    try:
        while True:
            if await request.is_disconnected():
                return
            try:
                msg = await loop.run_in_executor(None, sse_queue.get, True, 1)
                event_type = msg.get("event", SSEEvent.PROGRESS)
                event_data = msg.get("data", {})
                yield _sse_pack(event_type, event_data)

                # 终态事件发送后立即正常结束生成器，释放服务端资源
                if event_type in (SSEEvent.FINAL, SSEEvent.ERROR):
                    break
            except queue.Empty:
                continue
    except (ConnectionResetError, BrokenPipeError):
        return
    except asyncio.CancelledError:
        raise
    finally:
        remove_sse_queue(task_id)
