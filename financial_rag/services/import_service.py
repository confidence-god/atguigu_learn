"""文档异步导入业务服务（T-14，对齐 docs/DESIGN.md §4 & §7.1）。

核心职责：
1. `submit_upload`：校验扩展名白名单与安全文件名，将上传文件落盘至暂存目录，
   初始化 Redis/内存任务状态，并派发后台 `asyncio.Task` 异步运行 `import_graph`；
2. `get_task_status`：查询导入任务进度、已完成/运行中节点列表、各节点耗时与错误信息；
3. 严格持有后台 `asyncio.Task` 强引用避免中途被 GC 回收，支持优雅 `shutdown()`。
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import re
import shutil
from typing import Any, Optional, Set
import uuid

from financial_rag.core.paths import get_local_base_dir
from financial_rag.processor.import_process import (
    SUPPORTED_IMPORT_EXTENSIONS,
    create_initial_import_state,
    import_graph as default_import_graph,
)
from financial_rag.schema.upload_schema import TaskStatusResponse, UploadResponse
from financial_rag.utils.task_util import (
    TASK_STATUS_COMPLETED,
    TASK_STATUS_FAILED,
    TASK_STATUS_PROCESSING,
    TASK_STATUS_SKIPPED,
    add_done_task,
    get_task_info,
    get_task_result,
    set_task_error,
    set_task_result,
    update_task_status,
)

logger = logging.getLogger(__name__)

_SAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_upload_filename(raw_name: str) -> str:
    """清洗上传文件名，彻底防止路径穿越（如 `../../etc/passwd`）与非法 Windows 字符。"""
    normalized = str(raw_name or "").replace("\\", "/").strip()
    base = Path(normalized).name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip(" .")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("无效的上传文件名")
    return cleaned


class ImportService:
    """异步文档导入编排服务。"""

    def __init__(
        self,
        *,
        graph: Optional[Any] = None,
        local_base_dir: Optional[str] = None,
    ) -> None:
        self._graph = graph
        self._local_base_dir = local_base_dir
        self._background_tasks: Set[asyncio.Task[Any]] = set()

    def _get_graph(self) -> Any:
        return self._graph if self._graph is not None else default_import_graph

    def _get_staging_root(self) -> Path:
        base = Path(self._local_base_dir) if self._local_base_dir else Path(get_local_base_dir())
        return base / "_uploads"

    def _track_task(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def submit_upload(
        self,
        file_name: str,
        file_bytes: bytes,
        *,
        doc_category: str = "auto",
        overwrite: bool = False,
    ) -> UploadResponse:
        """接收上传文件、校验格式并异步启动导入工作流。"""
        safe_name = sanitize_upload_filename(file_name)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_IMPORT_EXTENSIONS:
            raise ValueError(
                f"不支持的文件格式 '{ext or '无扩展名'}'，仅支持: {', '.join(sorted(SUPPORTED_IMPORT_EXTENSIONS))}"
            )
        if not file_bytes:
            raise ValueError("上传文件内容为空")

        task_id = f"imp_{uuid.uuid4().hex[:12]}"
        staging_dir = self._get_staging_root() / task_id
        staging_file = staging_dir / safe_name

        def _write_staging_file() -> None:
            staging_dir.mkdir(parents=True, exist_ok=True)
            staging_file.write_bytes(file_bytes)

        await asyncio.to_thread(_write_staging_file)
        await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_PROCESSING)
        await asyncio.to_thread(add_done_task, task_id, "upload_file")

        task = asyncio.create_task(
            self.run_import_task(
                task_id=task_id,
                raw_file_path=str(staging_file),
                file_name=safe_name,
                requested_category=(doc_category or "auto").strip().lower(),
                overwrite=bool(overwrite),
                staging_dir=staging_dir,
            ),
            name=f"import-{task_id}",
        )
        self._track_task(task)

        logger.info(
            "已提交异步导入任务 (task_id=%s, file=%s, category=%s, overwrite=%s)",
            task_id,
            safe_name,
            doc_category,
            overwrite,
        )
        return UploadResponse(message="文档已上传，正在后台异步解析入库", task_id=task_id)

    async def run_import_task(
        self,
        *,
        task_id: str,
        raw_file_path: str,
        file_name: str,
        requested_category: str = "auto",
        overwrite: bool = False,
        staging_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        """执行异步导入工作流并回写任务终态，最终清理上传暂存目录。"""
        initial_state = create_initial_import_state(
            raw_file_path=raw_file_path,
            task_id=task_id,
            file_name=file_name,
            requested_category=requested_category,
            overwrite=overwrite,
        )

        try:
            final_state = await self._get_graph().ainvoke(initial_state)
            if not isinstance(final_state, dict):
                final_state = {}

            doc_id = str(final_state.get("doc_id") or "")
            if doc_id:
                await asyncio.to_thread(set_task_result, task_id, "doc_id", doc_id)

            status = str(final_state.get("status") or "").strip().lower()
            route_branch = str(final_state.get("route_branch") or "").strip().lower()

            if status == TASK_STATUS_SKIPPED or route_branch == "skip":
                reason = str(final_state.get("skip_reason") or "文档内容已存在，跳过重复导入")
                await asyncio.to_thread(set_task_error, task_id, reason)
                await asyncio.to_thread(add_done_task, task_id, "__end__")
                await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_SKIPPED)
            elif status == TASK_STATUS_FAILED or route_branch == "error":
                err = str(final_state.get("error_message") or "导入工作流执行失败")
                await asyncio.to_thread(set_task_error, task_id, err)
                await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_FAILED)
            else:
                await asyncio.to_thread(add_done_task, task_id, "__end__")
                await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_COMPLETED)

            return final_state
        except asyncio.CancelledError:
            await asyncio.to_thread(set_task_error, task_id, "导入任务已取消")
            await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_FAILED)
            raise
        except Exception as exc:
            logger.exception("异步导入任务执行失败 (task_id=%s, file=%s)", task_id, file_name)
            await asyncio.to_thread(set_task_error, task_id, str(exc))
            await asyncio.to_thread(update_task_status, task_id, TASK_STATUS_FAILED)
            return {"status": TASK_STATUS_FAILED, "error_message": str(exc)}
        finally:
            if staging_dir is not None:
                await asyncio.to_thread(shutil.rmtree, staging_dir, True)

    async def get_task_status(self, task_id: str) -> Optional[TaskStatusResponse]:
        """获取导入任务聚合状态；任务不存在时返回 None。"""
        clean_id = str(task_id or "").strip()
        if not clean_id:
            return None

        info = await asyncio.to_thread(get_task_info, clean_id)
        if not info.get("status") and not info.get("done_list") and not info.get("running_list"):
            return None

        doc_id = str(await asyncio.to_thread(get_task_result, clean_id, "doc_id", "") or "")
        return TaskStatusResponse(
            status=str(info.get("status") or TASK_STATUS_PROCESSING),
            done_list=list(info.get("done_list") or []),
            running_list=list(info.get("running_list") or []),
            durations=dict(info.get("durations") or {}),
            error_message=str(info.get("error_message") or ""),
            doc_id=doc_id,
        )

    async def shutdown(self) -> None:
        """优雅关闭仍在运行的后台导入任务。"""
        if not self._background_tasks:
            return
        tasks = list(self._background_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


default_import_service = ImportService()
