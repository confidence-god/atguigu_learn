"""文档管理与健康检查响应模型（对齐 docs/DESIGN.md §7.1 & §7.2）。"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class DocumentItem(BaseModel):
    """已入库文档列表项（映射 fin_meta.doc_registry）。"""

    doc_id: str
    file_name: str
    file_ext: str = ""
    file_hash: str = ""
    minio_object: str = ""
    doc_category: str = "financial_report"
    entity_type: str = "general"
    entity_code: str = ""
    entity_name: str = ""
    report_year: int = 0
    covered_years: List[int] = Field(default_factory=list)
    status: str = "processing"
    chunk_count: int = 0
    parent_count: int = 0
    error_message: str = ""
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    """已入库文档列表响应。"""

    total: int = Field(0, description="返回文档总数")
    items: List[DocumentItem] = Field(default_factory=list, description="文档记录列表")


class CascadeDeleteDetail(BaseModel):
    """跨库级联删除各引擎清理明细。"""

    milvus: int = Field(0, description="Milvus 清理切片数（部分驱动返回 0 或影响行数）")
    mongo_parents: int = Field(0, description="MongoDB parent_docs 清理条数")
    pg_metrics: int = Field(0, description="PostgreSQL 财务指标表清理行数")
    minio: int = Field(0, description="MinIO 清理对象数")


class DocumentDeleteResponse(BaseModel):
    """文档级联删除响应。"""

    message: str = Field(..., description="操作结果提示")
    doc_id: str = Field(..., description="已删除文档 ID")
    deleted: CascadeDeleteDetail = Field(default_factory=CascadeDeleteDetail)


class HealthResponse(BaseModel):
    """系统健康检查响应。"""

    status: str = Field(..., description="整体状态: ok / degraded")
    dependencies: Dict[str, str] = Field(
        default_factory=dict,
        description="五引擎状态（milvus / mongo / postgres / redis / minio）",
    )
