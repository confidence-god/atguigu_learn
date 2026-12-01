"""文档管理业务服务（T-14，对齐 docs/DESIGN.md §7.1 & §7.2）。

核心职责：
1. `list_documents`：分页读取 `fin_meta.doc_registry` 已入库文档列表（支持分类与状态筛选）；
2. `delete_document`：严格按容错顺序执行 5 步跨库级联删除（均通过 `asyncio.to_thread` 卸载阻塞 I/O）：
   - Step 1: Milvus 按 `doc_id` 过滤删除（严禁 `drop_collection()`）
   - Step 2: MongoDB `parent_docs` 按 `doc_id` 删除
   - Step 3: PostgreSQL `fin_data.company_financial_metrics` 按 `doc_id` 删除
   - Step 4: MinIO 删除 `raw/{doc_id}/` 与 `images/{doc_id}/` 前缀下对象
   - Step 5: 仅当前 4 步全部成功时，删除 `fin_meta.doc_registry` 记录；若前 4 步任一步失败，保留注册记录以便重试清理。
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime
import logging
import os
from typing import Any, Callable, Dict, List, Optional

from financial_rag.core.exceptions import StorageError
from financial_rag.schema.document_schema import (
    CascadeDeleteDetail,
    DocumentDeleteResponse,
    DocumentItem,
    DocumentListResponse,
)
from financial_rag.storage.milvus_schema import (
    delete_doc_chunks,
    get_fin_chunks_collection_name,
)
from financial_rag.storage.pg_repository import PGRepository

logger = logging.getLogger(__name__)


def _to_iso_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    return str(val)


def _extract_milvus_delete_count(result: Any) -> int:
    if result is None:
        return 0
    if isinstance(result, int):
        return max(0, result)
    if isinstance(result, dict):
        for key in ("delete_count", "deleted", "count"):
            if key in result and result[key] is not None:
                try:
                    return max(0, int(result[key]))
                except (TypeError, ValueError):
                    return 0
    return 0


class DocumentService:
    """文档列表查询与 5 步跨库级联删除服务。"""

    def __init__(
        self,
        *,
        pg_repo: Optional[PGRepository] = None,
        milvus_client: Optional[Any] = None,
        minio_client: Optional[Any] = None,
        delete_milvus_fn: Optional[Callable[[str], Any]] = None,
        delete_parents_fn: Optional[Callable[[str], int]] = None,
        minio_bucket: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self._pg_repo = pg_repo
        self._milvus_client = milvus_client
        self._minio_client = minio_client
        self._delete_milvus_fn = delete_milvus_fn
        self._delete_parents_fn = delete_parents_fn
        self._minio_bucket = minio_bucket
        self._collection_name = collection_name

    def _get_pg_repo(self) -> PGRepository:
        return self._pg_repo if self._pg_repo is not None else PGRepository()

    def _get_minio_bucket(self) -> str:
        if self._minio_bucket:
            return self._minio_bucket
        return os.getenv("MINIO_BUCKET_NAME", "finance-rag-files").strip() or "finance-rag-files"

    def _get_minio_client(self) -> Any:
        if self._minio_client is not None:
            return self._minio_client
        from financial_rag.utils.client.storage_clients import StorageClients

        return StorageClients.get_minio_client()

    def _get_milvus_client(self) -> Any:
        if self._milvus_client is not None:
            return self._milvus_client
        from financial_rag.utils.client.storage_clients import StorageClients

        return StorageClients.get_milvus_client()

    def _delete_milvus_sync(self, doc_id: str) -> int:
        """Step 1: 按 doc_id 幂等删除 Milvus 切片（绝对禁止 drop_collection）。"""
        if self._delete_milvus_fn is not None:
            return _extract_milvus_delete_count(self._delete_milvus_fn(doc_id))

        client = self._get_milvus_client()
        col_name = get_fin_chunks_collection_name(self._collection_name)
        # 集合尚未创建时视为幂等空删除，不报错
        if hasattr(client, "has_collection") and not client.has_collection(col_name):
            logger.info("Milvus 集合 %s 尚不存在，跳过切片删除 (doc_id=%s)", col_name, doc_id)
            return 0
        res = delete_doc_chunks(doc_id=doc_id, milvus_client=client, collection_name=col_name)
        return _extract_milvus_delete_count(res)

    def _delete_mongo_parents_sync(self, doc_id: str) -> int:
        """Step 2: 按 doc_id 幂等删除 MongoDB parent_docs。"""
        if self._delete_parents_fn is not None:
            return max(0, int(self._delete_parents_fn(doc_id) or 0))
        from financial_rag.utils.docstore_util import delete_parent_docs_by_doc_id

        return max(0, int(delete_parent_docs_by_doc_id(doc_id) or 0))

    def _delete_pg_metrics_sync(self, doc_id: str) -> int:
        """Step 3: 按 doc_id 幂等删除 PostgreSQL 核心财务指标行。"""
        return max(0, int(self._get_pg_repo().delete_financial_metrics_by_doc_id(doc_id) or 0))

    def _delete_minio_objects_sync(self, doc_id: str) -> int:
        """Step 4: 删除 MinIO 下 raw/{doc_id}/ 与 images/{doc_id}/ 前缀的全部对象。"""
        client = self._get_minio_client()
        bucket = self._get_minio_bucket()
        if hasattr(client, "bucket_exists") and not client.bucket_exists(bucket):
            logger.info("MinIO 存储桶 %s 不存在，跳过对象清理 (doc_id=%s)", bucket, doc_id)
            return 0

        deleted_count = 0
        for prefix in (f"raw/{doc_id}/", f"images/{doc_id}/"):
            objects = list(client.list_objects(bucket, prefix=prefix, recursive=True) or [])
            for obj in objects:
                obj_name = getattr(obj, "object_name", None) or (
                    obj.get("object_name") if isinstance(obj, dict) else str(obj)
                )
                if not obj_name:
                    continue
                client.remove_object(bucket, obj_name)
                deleted_count += 1
        logger.info("已清理 MinIO 对象 (doc_id=%s, count=%d)", doc_id, deleted_count)
        return deleted_count

    async def list_documents(
        self,
        *,
        doc_category: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> DocumentListResponse:
        """查询已入库文档列表。"""
        cat = doc_category.strip() if isinstance(doc_category, str) and doc_category.strip() else None
        if cat == "all":
            cat = None
        st = status.strip() if isinstance(status, str) and status.strip() else None

        rows: List[Dict[str, Any]] = await asyncio.to_thread(
            self._get_pg_repo().list_docs,
            doc_category=cat,
            status=st,
            limit=limit,
            offset=offset,
        )

        items: List[DocumentItem] = []
        for row in rows:
            covered = row.get("covered_years") or []
            items.append(
                DocumentItem(
                    doc_id=str(row.get("doc_id") or ""),
                    file_name=str(row.get("file_name") or ""),
                    file_ext=str(row.get("file_ext") or ""),
                    file_hash=str(row.get("file_hash") or ""),
                    minio_object=str(row.get("minio_object") or ""),
                    doc_category=str(row.get("doc_category") or "financial_report"),
                    entity_type=str(row.get("entity_type") or "general"),
                    entity_code=str(row.get("entity_code") or ""),
                    entity_name=str(row.get("entity_name") or ""),
                    report_year=int(row.get("report_year") or 0),
                    covered_years=[int(y) for y in covered if y is not None],
                    status=str(row.get("status") or "processing"),
                    chunk_count=int(row.get("chunk_count") or 0),
                    parent_count=int(row.get("parent_count") or 0),
                    error_message=str(row.get("error_message") or ""),
                    created_at=_to_iso_str(row.get("created_at")),
                    updated_at=_to_iso_str(row.get("updated_at")),
                )
            )
        return DocumentListResponse(total=len(items), items=items)

    async def delete_document(self, doc_id: str) -> DocumentDeleteResponse:
        """严格按 5 步容错顺序执行跨库级联删除（幂等，单项为空不报错）。

        顺序：Milvus → MongoDB → PostgreSQL 指标表 → MinIO → PostgreSQL doc_registry。
        若前 4 步任意一步失败，严禁删除 doc_registry 记录，保留现场供后续重试。
        """
        clean_doc_id = str(doc_id or "").strip()
        if not clean_doc_id:
            raise ValueError("doc_id 不能为空")

        # Step 1: Milvus
        try:
            milvus_deleted = await asyncio.to_thread(self._delete_milvus_sync, clean_doc_id)
        except Exception as exc:
            logger.error("级联删除 Step 1 (Milvus) 失败，保留 doc_registry 记录 (doc_id=%s): %s", clean_doc_id, exc)
            raise StorageError(f"级联删除 Milvus 切片失败 (doc_id={clean_doc_id}): {exc}", node_name="document_service", cause=exc) from exc

        # Step 2: MongoDB parent_docs
        try:
            mongo_deleted = await asyncio.to_thread(self._delete_mongo_parents_sync, clean_doc_id)
        except Exception as exc:
            logger.error("级联删除 Step 2 (MongoDB) 失败，保留 doc_registry 记录 (doc_id=%s): %s", clean_doc_id, exc)
            raise StorageError(f"级联删除 MongoDB 父块失败 (doc_id={clean_doc_id}): {exc}", node_name="document_service", cause=exc) from exc

        # Step 3: PostgreSQL company_financial_metrics
        try:
            pg_metrics_deleted = await asyncio.to_thread(self._delete_pg_metrics_sync, clean_doc_id)
        except Exception as exc:
            logger.error("级联删除 Step 3 (PG 指标表) 失败，保留 doc_registry 记录 (doc_id=%s): %s", clean_doc_id, exc)
            raise StorageError(f"级联删除 PG 财务指标失败 (doc_id={clean_doc_id}): {exc}", node_name="document_service", cause=exc) from exc

        # Step 4: MinIO raw/ + images/
        try:
            minio_deleted = await asyncio.to_thread(self._delete_minio_objects_sync, clean_doc_id)
        except Exception as exc:
            logger.error("级联删除 Step 4 (MinIO) 失败，保留 doc_registry 记录 (doc_id=%s): %s", clean_doc_id, exc)
            raise StorageError(f"级联删除 MinIO 对象失败 (doc_id={clean_doc_id}): {exc}", node_name="document_service", cause=exc) from exc

        # Step 5: 仅当前 4 步全部成功后，删除 doc_registry 记录
        try:
            await asyncio.to_thread(self._get_pg_repo().delete_doc_registry, clean_doc_id)
        except Exception as exc:
            logger.error("级联删除 Step 5 (doc_registry) 失败 (doc_id=%s): %s", clean_doc_id, exc)
            raise StorageError(f"删除 doc_registry 记录失败 (doc_id={clean_doc_id}): {exc}", node_name="document_service", cause=exc) from exc

        logger.info(
            "文档 5 步跨库级联删除完成 (doc_id=%s, milvus=%d, mongo=%d, pg_metrics=%d, minio=%d)",
            clean_doc_id,
            milvus_deleted,
            mongo_deleted,
            pg_metrics_deleted,
            minio_deleted,
        )
        return DocumentDeleteResponse(
            message="文档及关联存储数据已级联删除",
            doc_id=clean_doc_id,
            deleted=CascadeDeleteDetail(
                milvus=milvus_deleted,
                mongo_parents=mongo_deleted,
                pg_metrics=pg_metrics_deleted,
                minio=minio_deleted,
            ),
        )


default_document_service = DocumentService()
