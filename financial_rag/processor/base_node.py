"""统一 LangGraph 节点基类（合并自 knowledge 导入/查询两套 BaseNode）。

改进项：
1. 导入流程与查询流程共用一套基类，统一接入任务追踪（running/done）、节点耗时统计（duration）与 SSE 进度推送；
2. 强调 LangGraph 并行分支增量返回规范：子类 process() 只需返回本节点更新的字段 dict，禁止在并行分支原样 return 完整 state。
"""

from abc import ABC, abstractmethod
import logging
import time
from typing import Any, Dict, Optional, TypeVar

from financial_rag.core.exceptions import FinancialRAGError
from financial_rag.utils.sse_util import SSEEvent, push_sse_event
from financial_rag.utils.task_util import (
    add_done_task,
    add_node_duration,
    add_running_task,
    get_done_task_list,
    get_running_task_list,
    get_task_status,
)

T = TypeVar("T", bound=Dict[str, Any])


class BaseNode(ABC):
    """LangGraph 通用节点基类。"""

    name: str = "base_node"
    namespace: str = "finrag"

    def __init__(self, config: Optional[Any] = None):
        self.config = config
        self.logger = logging.getLogger(f"{self.namespace}.{self.name}")

    def __call__(self, state: T) -> Dict[str, Any]:
        task_id = state.get("task_id", "") if isinstance(state, dict) else ""
        is_stream = bool(state.get("is_stream", False)) if isinstance(state, dict) else False
        start_time = time.perf_counter()

        try:
            self.logger.info(f"--- {self.name} 开始 ---")
            if task_id:
                add_running_task(task_id, self.name)
                if is_stream:
                    self._push_progress(task_id)

            result = self.process(state)
            elapsed = time.perf_counter() - start_time

            if task_id:
                add_node_duration(task_id, self.name, elapsed)
                add_done_task(task_id, self.name)
                if is_stream:
                    self._push_progress(task_id)

            self.logger.info(f"--- {self.name} 完成 (耗时 {elapsed:.2f}s) ---")
            return result
        except FinancialRAGError:
            raise
        except Exception as e:
            self.logger.error(f"{self.name} 执行失败: {e}", exc_info=True)
            raise FinancialRAGError(
                message=str(e),
                node_name=self.name,
                cause=e,
            ) from e

    @abstractmethod
    def process(self, state: T) -> Dict[str, Any]:
        """子类实现具体业务逻辑，返回增量更新的状态字典。"""

    def log_step(self, step_name: str, message: str = "") -> None:
        log_msg = f"[{step_name}]"
        if message:
            log_msg += f" {message}"
        self.logger.info(log_msg)

    def _push_progress(self, task_id: str) -> None:
        push_sse_event(
            task_id=task_id,
            event=SSEEvent.PROGRESS,
            data={
                "status": get_task_status(task_id),
                "done_list": get_done_task_list(task_id),
                "running_list": get_running_task_list(task_id),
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
