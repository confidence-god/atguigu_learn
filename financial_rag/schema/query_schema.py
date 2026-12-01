"""查询与会话历史响应模型（对齐 docs/DESIGN.md §7.1）。"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class QueryRequest(BaseModel):
    """智能问答请求体。"""

    query: str = Field(..., min_length=1, description="用户查询问题")
    session_id: Optional[str] = Field(None, description="会话ID，不传则自动生成")
    is_stream: bool = Field(False, description="是否开启 SSE 流式返回")


class QueryResponse(BaseModel):
    """同步问答响应体。"""

    message: str = Field(..., description="响应消息")
    session_id: str = Field(..., description="会话ID")
    answer: str = Field("", description="最终生成的答案")
    citations: List[Dict[str, Any]] = Field(default_factory=list, description="结构化引用溯源列表")
    route_type: str = Field("", description="5态意图路由结果")
    done_list: List[str] = Field(default_factory=list, description="已完成节点列表")


class StreamSubmitResponse(BaseModel):
    """流式问答任务提交响应体。"""

    message: str = Field(..., description="响应消息")
    session_id: str = Field(..., description="会话ID")
    task_id: str = Field(..., description="任务ID，前端使用该 ID 建立 SSE 连接")


class HistoryItem(BaseModel):
    """单条会话历史记录。"""

    model_config = ConfigDict(populate_by_name=True)

    id: str = Field("", alias="_id")
    session_id: str = ""
    role: str = ""
    text: str = ""
    rewritten_query: str = ""
    entity_codes: List[str] = Field(default_factory=list)
    entity_names: List[str] = Field(default_factory=list)
    company_codes: List[str] = Field(default_factory=list)
    company_names: List[str] = Field(default_factory=list)
    route_type: str = ""
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    ts: Optional[float] = None


class HistoryResponse(BaseModel):
    """会话历史列表响应。"""

    session_id: str
    items: List[HistoryItem] = Field(default_factory=list)


class ClearHistoryResponse(BaseModel):
    """清空会话历史响应。"""

    message: str = Field(..., description="操作结果提示")
    deleted_count: int = Field(0, description="删除的消息条数")
