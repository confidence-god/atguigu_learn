"""全异步 LangGraph 节点基类（对齐 docs/DESIGN.md §2.1 & AGENTS.md 红线 1）。

设计要点：
1. 导入工作流与查询工作流共用同一异步基类，`__call__` 与 `process()` 全部为 `async def`；
2. 内部所有同步任务追踪读写（`task_util` 底层可能访问同步 Redis SDK）统一经
   `await asyncio.to_thread(...)` 执行，绝不阻塞 FastAPI 事件循环；
3. 严守并行分支增量返回红线：子类 `process()` 仅返回本节点负责修改的字段字典。
"""

from abc import ABC, abstractmethod
import asyncio
import logging
import time
from typing import Any, Dict, Optional, TypeVar

from financial_rag.core.exceptions import FinancialRAGError
from financial_rag.utils.sse_util import SSEEvent, push_sse_event_async
from financial_rag.utils.task_util import (
    add_done_task,
    add_node_duration,
    add_running_task,
    get_task_info,
)

T = TypeVar("T", bound=Dict[str, Any])


class BaseNode(ABC):
    """LangGraph 全异步通用节点基类。"""

    name: str = "base_node"
    namespace: str = "finrag"

    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self.logger = logging.getLogger(f"{self.namespace}.{self.name}")

    async def __call__(self, state: T) -> Dict[str, Any]:
        task_id = state.get("task_id", "") if isinstance(state, dict) else ""
        is_stream = bool(state.get("is_stream", False)) if isinstance(state, dict) else False
        start_time = time.perf_counter()

        try:
            self.logger.info("--- %s 开始 ---", self.name)
            if task_id:
                await asyncio.to_thread(add_running_task, task_id, self.name)
                if is_stream:
                    await self._push_progress(task_id)

            result = await self.process(state)
            elapsed = time.perf_counter() - start_time

            if task_id:
                await asyncio.to_thread(add_node_duration, task_id, self.name, elapsed)
                await asyncio.to_thread(add_done_task, task_id, self.name)
                if is_stream:
                    await self._push_progress(task_id)

            self.logger.info("--- %s 完成 (耗时 %.2fs) ---", self.name, elapsed)
            return result
        except FinancialRAGError:
            raise
        except Exception as e:
            self.logger.error("%s 执行失败: %s", self.name, e, exc_info=True)
            raise FinancialRAGError(
                message=str(e),
                node_name=self.name,
                cause=e,
            ) from e

    @abstractmethod
    async def process(self, state: T) -> Dict[str, Any]:
        """子类异步实现业务逻辑，仅返回本节点增量更新的状态字典。"""

    def log_step(self, step_name: str, message: str = "") -> None:
        log_msg = f"[{step_name}]"
        if message:
            log_msg += f" {message}"
        self.logger.info(log_msg)

    async def _push_progress(self, task_id: str) -> None:
        info = await asyncio.to_thread(get_task_info, task_id)
        await push_sse_event_async(
            task_id=task_id,
            event=SSEEvent.PROGRESS,
            data={
                "node": self.name,
                "status": info.get("status", ""),
                "done_list": info.get("done_list", []),
                "running_list": info.get("running_list", []),
            },
        )


def setup_logging(level: int = logging.INFO) -> None:
    """统一配置日志格式。"""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
