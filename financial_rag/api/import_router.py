"""文档导入路由（T-15，对齐 docs/DESIGN.md §7.1）。

端点清单：
- POST /api/import/upload          上传文件（支持 doc_category / overwrite），后台异步运行 Import Graph
- GET  /api/import/tasks/{task_id} 轮询导入任务状态与节点耗时
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from financial_rag.schema.upload_schema import TaskStatusResponse, UploadResponse
from financial_rag.services.import_service import ImportService, default_import_service

router = APIRouter(prefix="/api/import", tags=["import"])


def get_import_service() -> ImportService:
    return default_import_service


@router.post("/upload", response_model=UploadResponse, summary="上传金融文档并触发异步导入")
async def upload_document(
    file: UploadFile = File(..., description="支持 .pdf / .md / .xlsx / .xls / .csv"),
    doc_category: str = Form("auto", description="文档分类：auto|financial_report|fund_doc|policy|faq|risk_disclosure"),
    overwrite: bool = Form(False, description="SHA-256 重复时是否覆盖重导"),
    service: ImportService = Depends(get_import_service),
) -> UploadResponse:
    file_name = file.filename or ""
    file_bytes = await file.read()
    try:
        return await service.submit_upload(
            file_name=file_name,
            file_bytes=file_bytes,
            doc_category=doc_category,
            overwrite=overwrite,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"文件上传提交失败: {exc}") from exc


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse, summary="查询导入任务进度与各节点耗时")
async def get_import_task_status(
    task_id: str,
    service: ImportService = Depends(get_import_service),
) -> TaskStatusResponse:
    status_resp = await service.get_task_status(task_id)
    if status_resp is None:
        raise HTTPException(status_code=404, detail=f"未找到导入任务: {task_id}")
    return status_resp
