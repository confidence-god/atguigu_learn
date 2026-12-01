"""统一 FastAPI 路由包（T-15）。"""

from financial_rag.api.document_router import get_document_service, router as document_router
from financial_rag.api.import_router import get_import_service, router as import_router
from financial_rag.api.query_router import get_query_service, router as query_router

__all__ = [
    "document_router",
    "get_document_service",
    "get_import_service",
    "get_query_service",
    "import_router",
    "query_router",
]
