"""Financial RAG 统一 FastAPI 后端服务入口（T-15，端口 8002，对齐 docs/DESIGN.md §7.1）。

集成能力：
1. 统一托管导入路由 (`/api/import/*`)、文档管理路由 (`/api/documents/*`)、
   问答与历史路由 (`/api/query*`、`/api/history/*`) 与五存储健康检查 (`/api/health`)；
2. 同源托管轻量前端静态页（`/`、`/chat` -> `front/chat.html`，`/import` -> `front/import.html`）；
3. `lifespan` 启动时异步幂等检查 MongoDB 索引与 Milvus `fin_chunks_v1` 集合（中间件未就绪时仅告警不阻塞启动），
   关闭时优雅取消后台任务。

启动方式：
    uvicorn financial_rag.main:app --host 0.0.0.0 --port 8002 --reload
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Awaitable, Callable, Dict, Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pymongo import ASCENDING
from sqlalchemy import text

from financial_rag.api.document_router import router as document_router
from financial_rag.api.import_router import router as import_router
from financial_rag.api.query_router import router as query_router
from financial_rag.core.paths import FRONT_PAGE_DIR
from financial_rag.processor.base_node import setup_logging
from financial_rag.schema.document_schema import HealthResponse
from financial_rag.services.import_service import default_import_service
from financial_rag.services.query_service import default_query_service

logger = logging.getLogger(__name__)

HealthCheckFn = Callable[[], Awaitable[Dict[str, str]]]


def _check_milvus_sync() -> str:
    try:
        from financial_rag.storage.milvus_schema import get_fin_chunks_collection_name
        from financial_rag.utils.client.storage_clients import StorageClients

        client = StorageClients.get_milvus_client()
        col_name = get_fin_chunks_collection_name()
        client.has_collection(col_name)
        return "ok"
    except Exception as exc:
        return f"error: {exc}"


def _check_mongo_sync() -> str:
    try:
        from financial_rag.utils.client.storage_clients import StorageClients

        db = StorageClients.get_mongo_db()
        db.command("ping")
        return "ok"
    except Exception as exc:
        return f"error: {exc}"


def _check_postgres_sync() -> str:
    try:
        from financial_rag.utils.client.storage_clients import StorageClients

        engine = StorageClients.get_pg_readonly_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return "ok"
    except Exception as exc:
        return f"error: {exc}"


def _check_redis_sync() -> str:
    try:
        from financial_rag.utils.client.storage_clients import StorageClients

        client = StorageClients.get_redis_client()
        client.ping()
        return "ok"
    except Exception as exc:
        return f"error: {exc}"


def _check_minio_sync() -> str:
    try:
        from financial_rag.utils.client.storage_clients import StorageClients

        client = StorageClients.get_minio_client()
        bucket = os.getenv("MINIO_BUCKET_NAME", "finance-rag-files").strip() or "finance-rag-files"
        client.bucket_exists(bucket)
        return "ok"
    except Exception as exc:
        return f"error: {exc}"


async def default_check_dependencies() -> Dict[str, str]:
    """并发探针检查五存储引擎连通性（均在工作线程执行，不阻塞事件循环）。"""
    milvus, mongo, postgres, redis_st, minio = await asyncio.gather(
        asyncio.to_thread(_check_milvus_sync),
        asyncio.to_thread(_check_mongo_sync),
        asyncio.to_thread(_check_postgres_sync),
        asyncio.to_thread(_check_redis_sync),
        asyncio.to_thread(_check_minio_sync),
    )
    return {
        "milvus": milvus,
        "mongo": mongo,
        "postgres": postgres,
        "redis": redis_st,
        "minio": minio,
    }


def get_health_checker() -> HealthCheckFn:
    return default_check_dependencies


def _init_storage_resources_sync() -> None:
    """启动时幂等初始化 MongoDB 索引与 Milvus 集合（严禁 drop_collection）。"""
    # 1. MongoDB parent_docs & chat_message 索引
    try:
        from financial_rag.utils.client.storage_clients import StorageClients
        from financial_rag.utils.docstore_util import ensure_parent_docstore_indexes

        ensure_parent_docstore_indexes()
        StorageClients.get_mongo_db()["chat_message"].create_index(
            [("session_id", ASCENDING), ("ts", ASCENDING)]
        )
        logger.info("MongoDB parent_docs 与 chat_message 索引检查完成")
    except Exception as exc:
        logger.warning("启动检查 MongoDB 索引跳过/失败（服务将继续启动）: %s", exc)

    # 2. Milvus fin_chunks_v1 集合幂等检查
    try:
        from financial_rag.storage.milvus_schema import ensure_fin_chunks_collection

        ensure_fin_chunks_collection()
        logger.info("Milvus fin_chunks_v1 集合检查完成")
    except Exception as exc:
        logger.warning("启动检查 Milvus 集合跳过/失败（服务将继续启动）: %s", exc)


def _should_skip_startup_init() -> bool:
    raw = os.getenv("SKIP_STARTUP_STORAGE_INIT", "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def create_app(
    *,
    init_storage_on_startup: bool = True,
    front_dir: Optional[Path] = None,
) -> FastAPI:
    """构建统一的 Financial RAG FastAPI 应用。"""
    resolved_front_dir = Path(front_dir) if front_dir is not None else FRONT_PAGE_DIR

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        setup_logging()
        if init_storage_on_startup and not _should_skip_startup_init():
            await asyncio.to_thread(_init_storage_resources_sync)
        try:
            yield
        finally:
            await default_import_service.shutdown()
            await default_query_service.shutdown()

    application = FastAPI(
        title="Financial RAG 智能金融知识库服务",
        version="1.0.0",
        description="基于 RAG + Text-to-SQL + Decimal 金融计算的统一异步后端服务（端口 8002）",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册三组业务路由
    application.include_router(import_router)
    application.include_router(document_router)
    application.include_router(query_router)

    @application.get("/api/health", response_model=HealthResponse, tags=["health"], summary="五存储引擎健康检查")
    async def health_check(
        checker: HealthCheckFn = Depends(get_health_checker),
    ) -> HealthResponse:
        deps = await checker()
        all_ok = bool(deps) and all(v == "ok" for v in deps.values())
        return HealthResponse(
            status="ok" if all_ok else "degraded",
            dependencies=deps,
        )

    def _serve_front_page(filename: str) -> FileResponse:
        page_path = resolved_front_dir / filename
        if not page_path.exists():
            raise HTTPException(status_code=404, detail=f"前端页面不存在: {filename}")
        return FileResponse(path=str(page_path), media_type="text/html; charset=utf-8")

    @application.get("/", include_in_schema=False)
    async def index_page() -> FileResponse:
        return _serve_front_page("chat.html")

    @application.get("/chat", include_in_schema=False)
    async def chat_page() -> FileResponse:
        return _serve_front_page("chat.html")

    @application.get("/import", include_in_schema=False)
    async def import_page() -> FileResponse:
        return _serve_front_page("import.html")

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("financial_rag.main:app", host="0.0.0.0", port=8002, reload=True)
