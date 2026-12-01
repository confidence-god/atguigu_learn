"""文件上传与导入任务状态模型（对齐 docs/DESIGN.md §7.1）。"""

from typing import Dict, List

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """文件上传响应。"""

    message: str = Field(..., description="响应消息")
    task_id: str = Field(..., description="导入任务ID")


class TaskStatusResponse(BaseModel):
    """导入任务状态轮询响应。"""

    status: str = Field(..., description="任务状态: processing / completed / skipped / failed")
    done_list: List[str] = Field(default_factory=list, description="已完成节点中文名称列表")
    running_list: List[str] = Field(default_factory=list, description="正在运行节点中文名称列表")
    durations: Dict[str, float] = Field(default_factory=dict, description="各节点耗时(秒)")
    error_message: str = Field("", description="失败或跳过原因提示")
    doc_id: str = Field("", description="关联文档ID（若已生成）")
