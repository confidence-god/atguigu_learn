"""文档管理路由（T-15，对齐 docs/DESIGN.md §7.1 & §7.2）。

端点清单：
- GET    /api/documents          已入库文档列表查询（支持 doc_category / status 筛选）
- DELETE /api/documents/{doc_id} 5 步跨库级联删除（Milvus → MongoDB → PG 指标 → MinIO → doc_registry）
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from financial_rag.core.exceptions import StorageError
from financial_rag.schema.document_schema import (
    DocumentDeleteResponse,
    DocumentListResponse,
)
from financial_rag.services.document_service import (
    DocumentService,
    default_document_service,
)

router = APIRouter(prefix="/api/documents", tags=["documents"])


def get_document_service() -> DocumentService:
    return default_document_service


@router.get("", response_model=DocumentListResponse, summary="获取已入库文档列表")
async def list_documents(
    doc_category: Optional[str] = Query(None, description="按文档分类筛选"),
    status: Optional[str] = Query(None, description="按状态筛选: processing|completed|failed"),
    limit: int = Query(200, ge=1, le=500),
    offset: int = Query(0, ge=0),
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    try:
        return await service.list_documents(
            doc_category=doc_category,
            status=status,
            limit=limit,
            offset=offset,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"查询文档列表失败: {exc}") from exc


@router.delete("/{doc_id}", response_model=DocumentDeleteResponse, summary="按 doc_id 跨库级联删除文档")
async def delete_document(
    doc_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentDeleteResponse:
    try:
        return await service.delete_document(doc_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except StorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"级联删除文档失败: {exc}") from exc
