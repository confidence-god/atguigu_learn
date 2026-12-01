"""导入工作流入口路由节点（T-09：`file_router`）。

职责（对齐 docs/DESIGN.md §4.3）：
1. 校验输入文件路径与扩展名（`.pdf` / `.md` / `.xlsx` / `.xls` / `.csv`）；
2. 流式计算文件 SHA-256 哈希，查询 `fin_meta.doc_registry` 实现重复上传拦截；
   - 已存在且 `overwrite=False` -> `route_branch="skip", status="skipped"`；
   - 已存在且 `overwrite=True` -> 复用原 `doc_id`，按 Milvus → MongoDB → PG 指标表顺序级联清理旧数据（严禁 `drop_collection`）；
3. 上传原始文件至 MinIO `raw/{doc_id}/{file_name}`，创建本地工作目录 `temp_data/{doc_id}/`；
4. 登记/更新 `fin_meta.doc_registry` 状态为 `processing`，并按文件类型与 `requested_category` 分流：
   `pdf` / `md` / `excel` / `faq_table` / `skip` / `error`。
"""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Dict, Optional
import uuid

from financial_rag.core.paths import get_local_base_dir
from financial_rag.processor.base_node import BaseNode
from financial_rag.processor.import_process.state import (
    ImportGraphState,
    SUPPORTED_IMPORT_EXTENSIONS,
)
from financial_rag.prompt.schemas import VALID_DOC_CATEGORIES
from financial_rag.storage.milvus_schema import delete_doc_chunks
from financial_rag.storage.pg_repository import PGRepository

_TABULAR_EXTS = frozenset({".xlsx", ".xls", ".csv"})


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """流式计算大文件 SHA-256，避免一次性读入内存。"""
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


class FileRouterNode(BaseNode):
    """文件格式校验、SHA-256 去重、MinIO 归档与多分支路由节点。"""

    name: str = "file_router"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        pg_repo: Optional[PGRepository] = None,
        minio_client: Optional[Any] = None,
        milvus_client: Optional[Any] = None,
        delete_parents_fn: Optional[Callable[[str], int]] = None,
        delete_milvus_fn: Optional[Callable[..., Any]] = None,
        local_base_dir: Optional[str] = None,
        minio_bucket: Optional[str] = None,
    ) -> None:
        super().__init__(config=config)
        self._pg_repo = pg_repo
        self._minio_client = minio_client
        self._milvus_client = milvus_client
        self._delete_parents_fn = delete_parents_fn
        self._delete_milvus_fn = delete_milvus_fn
        self._local_base_dir = local_base_dir
        self._minio_bucket = minio_bucket

    def _get_pg_repo(self) -> PGRepository:
        return self._pg_repo if self._pg_repo is not None else PGRepository()

    def _get_minio_bucket(self) -> str:
        if self._minio_bucket:
            return self._minio_bucket
        return os.getenv("MINIO_BUCKET_NAME", "finance-rag-files").strip() or "finance-rag-files"

    def _get_minio_client(self) -> Optional[Any]:
        if self._minio_client is not None:
            return self._minio_client
        from financial_rag.utils.client.storage_clients import StorageClients

        return StorageClients.get_minio_client()

    def _cleanup_existing_doc(self, doc_id: str, pg_repo: PGRepository) -> None:
        """overwrite=True 覆盖重导时按安全顺序级联清理旧数据（绝对禁止 drop_collection）。"""
        # 1. Milvus（按 doc_id 过滤删除）
        try:
            if self._delete_milvus_fn is not None:
                self._delete_milvus_fn(doc_id)
            else:
                delete_doc_chunks(doc_id=doc_id, milvus_client=self._milvus_client)
        except Exception as e:
            self.logger.warning("覆盖清理 Milvus 旧切片跳过/告警 (doc_id=%s): %s", doc_id, e)

        # 2. MongoDB parent_docs
        try:
            if self._delete_parents_fn is not None:
                self._delete_parents_fn(doc_id)
            else:
                from financial_rag.utils.docstore_util import delete_parent_docs_by_doc_id

                delete_parent_docs_by_doc_id(doc_id)
        except Exception as e:
            self.logger.warning("覆盖清理 MongoDB 旧父块跳过/告警 (doc_id=%s): %s", doc_id, e)

        # 3. PostgreSQL 核心财务指标行
        try:
            pg_repo.delete_financial_metrics_by_doc_id(doc_id)
        except Exception as e:
            self.logger.warning("覆盖清理 PG 旧财务指标行跳过/告警 (doc_id=%s): %s", doc_id, e)

    def _upload_raw_to_minio(self, raw_path: Path, object_name: str) -> str:
        try:
            client = self._get_minio_client()
            if client is None:
                return ""
            bucket = self._get_minio_bucket()
            client.fput_object(bucket, object_name, str(raw_path))
            return object_name
        except Exception as e:
            self.logger.warning("原始文件归档 MinIO 失败，继续本地处理 (%s): %s", object_name, e)
            return ""

    async def process(self, state: ImportGraphState) -> Dict[str, Any]:
        raw_file_path = str(state.get("raw_file_path") or "").strip()
        if not raw_file_path:
            return {
                "route_branch": "error",
                "status": "failed",
                "error_message": "缺少 raw_file_path，无法执行导入",
            }

        raw_path = Path(raw_file_path)
        if not raw_path.exists() or not raw_path.is_file():
            return {
                "route_branch": "error",
                "status": "failed",
                "error_message": f"待导入文件不存在: {raw_file_path}",
            }

        file_name = str(state.get("file_name") or raw_path.name).strip()
        file_ext = Path(file_name).suffix.lower() or raw_path.suffix.lower()
        if file_ext not in SUPPORTED_IMPORT_EXTENSIONS:
            return {
                "file_name": file_name,
                "file_ext": file_ext,
                "route_branch": "error",
                "status": "failed",
                "error_message": f"不支持的文件格式 '{file_ext}'，仅支持: {sorted(SUPPORTED_IMPORT_EXTENSIONS)}",
            }

        # 1. 计算 SHA-256 并检查 doc_registry 幂等去重
        file_hash = await asyncio.to_thread(compute_file_sha256, raw_path)
        pg_repo = self._get_pg_repo()
        existing = await asyncio.to_thread(pg_repo.get_doc_by_hash, file_hash)
        overwrite = bool(state.get("overwrite", False))

        if existing is not None:
            existing_doc_id = str(existing.get("doc_id") or "")
            if not overwrite:
                reason = f"文档内容已存在（SHA-256 重复，原 doc_id={existing_doc_id}），已跳过导入"
                self.logger.info(reason)
                return {
                    "doc_id": existing_doc_id,
                    "file_name": file_name,
                    "file_ext": file_ext,
                    "file_hash": file_hash,
                    "route_branch": "skip",
                    "skip_reason": reason,
                    "status": "skipped",
                }
            # overwrite=True：复用原 doc_id 并级联清理旧数据
            doc_id = existing_doc_id or f"doc_{uuid.uuid4().hex[:16]}"
            self.log_step("overwrite_cleanup", f"覆盖重导，清理旧 doc_id={doc_id} 的历史数据")
            await asyncio.to_thread(self._cleanup_existing_doc, doc_id, pg_repo)
        else:
            doc_id = str(state.get("doc_id") or "").strip() or f"doc_{uuid.uuid4().hex[:16]}"

        # 2. 创建本地 Claim-Check 工作目录 temp_data/{doc_id}/
        base_dir = Path(self._local_base_dir) if self._local_base_dir else Path(get_local_base_dir())
        work_dir = base_dir / doc_id
        await asyncio.to_thread(work_dir.mkdir, parents=True, exist_ok=True)

        # 3. 上传原文件至 MinIO 归档
        minio_object_key = f"raw/{doc_id}/{file_name}"
        minio_object = await asyncio.to_thread(self._upload_raw_to_minio, raw_path, minio_object_key)

        # 4. 确定分类与路由分支
        requested_category = str(state.get("requested_category") or "auto").strip().lower()
        initial_category = (
            requested_category if requested_category in VALID_DOC_CATEGORIES else "financial_report"
        )

        if file_ext == ".pdf":
            route_branch = "pdf"
        elif file_ext == ".md":
            route_branch = "md"
        elif file_ext in _TABULAR_EXTS:
            route_branch = "faq_table" if requested_category == "faq" else "excel"
        else:
            return {
                "doc_id": doc_id,
                "file_name": file_name,
                "file_ext": file_ext,
                "file_hash": file_hash,
                "route_branch": "error",
                "status": "failed",
                "error_message": f"无法路由文件格式: {file_ext}",
            }

        # 5. 登记 doc_registry（processing）
        await asyncio.to_thread(
            pg_repo.upsert_doc_registry,
            {
                "doc_id": doc_id,
                "file_name": file_name,
                "file_ext": file_ext,
                "file_hash": file_hash,
                "minio_object": minio_object,
                "doc_category": initial_category,
                "status": "processing",
                "error_message": "",
            },
        )

        delta: Dict[str, Any] = {
            "doc_id": doc_id,
            "file_name": file_name,
            "file_ext": file_ext,
            "file_hash": file_hash,
            "minio_object": minio_object,
            "work_dir": str(work_dir),
            "requested_category": requested_category,
            "doc_category": initial_category,
            "route_branch": route_branch,
            "status": "processing",
            "skip_reason": "",
            "error_message": "",
        }

        # 原生 .md 提前复制到工作目录，设置 md_file_path 供 md_img_node 直接消费
        if route_branch == "md":
            target_md = work_dir / file_name
            if raw_path.resolve() != target_md.resolve():
                await asyncio.to_thread(shutil.copy2, raw_path, target_md)
                # 若同级存在 images/ 文件夹，一并软链或复制，便于 md_img_node 识别本地图
                src_images = raw_path.parent / "images"
                dst_images = work_dir / "images"
                if src_images.exists() and src_images.is_dir() and not dst_images.exists():
                    await asyncio.to_thread(shutil.copytree, src_images, dst_images)
            delta["md_file_path"] = str(target_md)

        self.logger.info(
            "文件路由完成: doc_id=%s, file=%s, branch=%s",
            doc_id,
            file_name,
            route_branch,
        )
        return delta
