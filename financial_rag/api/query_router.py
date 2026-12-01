"""智能问答与会话历史路由（T-15，对齐 docs/DESIGN.md §7.1）。

端点清单：
- POST   /api/query                  同步问答（is_stream=false）或提交流式任务（is_stream=true）
- GET    /api/query/stream/{task_id} SSE 实时事件流（progress / delta / final / error + 心跳保活）
- GET    /api/history/{session_id}   查询会话历史（正序）
- DELETE /api/history/{session_id}   清空指定会话历史
"""

from __future__ import annotations

from typing import Union

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from financial_rag.schema.query_schema import (
    ClearHistoryResponse,
    HistoryResponse,
    QueryRequest,
    QueryResponse,
    StreamSubmitResponse,
)
from financial_rag.services.query_service import QueryService, default_query_service
from financial_rag.utils.sse_util import sse_generator

router = APIRouter(prefix="/api", tags=["query"])


def get_query_service() -> QueryService:
    return default_query_service


@router.post(
    "/query",
    response_model=Union[QueryResponse, StreamSubmitResponse],
    summary="智能金融问答（支持同步与 SSE 流式）",
)
async def submit_query(
    body: QueryRequest,
    service: QueryService = Depends(get_query_service),
) -> Union[QueryResponse, StreamSubmitResponse]:
    try:
        if body.is_stream:
            return await service.submit_query_stream(
                query=body.query,
                session_id=body.session_id,
            )
        return await service.run_query_sync(
            query=body.query,
            session_id=body.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"问答执行失败: {exc}") from exc


@router.get("/query/stream/{task_id}", summary="订阅 SSE 流式问答推送")
async def stream_query_events(task_id: str, request: Request) -> StreamingResponse:
    return StreamingResponse(
        sse_generator(task_id, request),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/history/{session_id}", response_model=HistoryResponse, summary="获取指定会话历史消息")
async def get_session_history(
    session_id: str,
    limit: int = Query(20, ge=1, le=200),
    service: QueryService = Depends(get_query_service),
) -> HistoryResponse:
    try:
        return await service.get_history(session_id=session_id, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"获取会话历史失败: {exc}") from exc


@router.delete("/history/{session_id}", response_model=ClearHistoryResponse, summary="清空指定会话历史消息")
async def delete_session_history(
    session_id: str,
    service: QueryService = Depends(get_query_service),
) -> ClearHistoryResponse:
    try:
        return await service.clear_session_history(session_id=session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"清空会话历史失败: {exc}") from exc
