"""查询与历史记录模型（迁移自 knowledge/schema/query_schema.py）。

修复：修正原文件错误从 openai 导入 BaseModel 的问题，改为标准 pydantic.BaseModel，
并适配金融实体与来源引用字段。
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., description="用户查询问题")
    session_id: Optional[str] = Field(None, description="会话ID，不传自动生成")
    is_stream: bool = Field(False, description="是否开启 SSE 流式返回")


class QueryResponse(BaseModel):
    message: str = Field(..., description="响应消息")
    session_id: str = Field(..., description="会话ID")
    answer: str = Field("", description="最终生成的答案")
    citations: List[Dict[str, Any]] = Field(default_factory=list, description="引用溯源列表")


class StreamSubmitResponse(BaseModel):
    message: str = Field(..., description="响应消息")
    session_id: str = Field(..., description="会话ID")
    task_id: str = Field(..., description="任务ID，前端用此 ID 建立 SSE 连接")


class HistoryItem(BaseModel):
    id: str = Field("", alias="_id")
    session_id: str = ""
    role: str = ""
    text: str = ""
    rewritten_query: str = ""
    company_codes: List[str] = Field(default_factory=list)
    company_names: List[str] = Field(default_factory=list)
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    ts: Optional[float] = None


class HistoryResponse(BaseModel):
    session_id: str
    items: List[HistoryItem]
