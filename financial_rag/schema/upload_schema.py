"""文件上传与导入任务状态模型（迁移自 knowledge/schema/upload_schema.py）。"""

from typing import Dict, List
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """文件上传响应。"""

    message: str = Field(..., description="响应消息")
    task_id: str = Field(..., description="任务ID")


class TaskStatusResponse(BaseModel):
    """任务状态轮询响应。"""

    status: str = Field(..., description="任务状态: processing / completed / failed")
    done_list: List[str] = Field(default_factory=list, description="已完成节点列表")
    running_list: List[str] = Field(default_factory=list, description="正在运行节点列表")
    durations: Dict[str, float] = Field(default_factory=dict, description="各节点耗时(秒)")
