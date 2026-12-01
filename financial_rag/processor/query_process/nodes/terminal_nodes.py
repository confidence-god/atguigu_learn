"""检索工作流三类合法终态节点（T-13）。

严格遵循 docs/DESIGN.md §2.2、§5.2 与 AGENTS.md 红线 #9：
1. `FinalOutputNode` (`final_output_node`): 提取 LLM 终态答复，携带结构化 `citations`，落盘 MongoDB 历史并置 `is_final=True`；
2. `RejectNode` (`reject_node`): 区分前置合规拦截与无有效证据降级，输出标准化拒答话术，落盘 MongoDB 历史并置 `is_final=True`；
3. `ClarifyNode` (`clarify_node`): 输出主动反问澄清话术，落盘 MongoDB 历史并置 `is_final=True`。

三类终态均统一产出 `{"answer": str, "citations": List[Dict], "is_final": True}`，供 M4 `query_service`
在 `astream_events` 捕获终态节点 `on_chain_end` 时推送 `SSEEvent.FINAL`，彻底杜绝前端 SSE 挂死。
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage

from financial_rag.processor.base_node import BaseNode
from financial_rag.processor.query_process.state import QueryGraphState
from financial_rag.prompt.query_prompt import (
    NO_EVIDENCE_REJECT_MESSAGE,
    build_compliance_reject_message,
)
from financial_rag.utils.task_util import set_task_result

DEFAULT_CLARIFY_MESSAGE = "请问您具体想查询哪家公司（或哪只基金/份额类别）以及哪个报告期的数据？"
DEFAULT_EMPTY_ANSWER_FALLBACK = "已完成检索与计算，但模型未返回有效文本内容，请稍后重试或补充更具体的问题。"


def _extract_message_text(msg: BaseMessage) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return str(content or "").strip()


def _extract_final_ai_answer(messages: List[BaseMessage]) -> str:
    """从对话轨迹末尾倒序提取最后一条有效 AIMessage 正文。"""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = _extract_message_text(msg)
            if text:
                return text
    return ""


class _TerminalBaseNode(BaseNode):
    """三类终态节点公共基类：统一完成 MongoDB 对话历史落盘与任务结果写入。"""

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        history_saver: Optional[Callable[..., Any]] = None,
    ) -> None:
        super().__init__(config=config)
        self._history_saver = history_saver

    def _get_history_saver(self) -> Callable[..., Any]:
        if self._history_saver is not None:
            return self._history_saver
        from financial_rag.utils.mongo_history_util import save_chat_message

        return save_chat_message

    async def _persist_turn(
        self,
        state: QueryGraphState,
        *,
        answer: str,
        citations: List[Dict[str, Any]],
    ) -> None:
        session_id = str(state.get("session_id") or "").strip()
        task_id = str(state.get("task_id") or "").strip()
        original_query = str(state.get("original_query") or "").strip()
        rewritten_query = str(state.get("rewritten_query") or original_query).strip()
        entity_codes = list(state.get("entity_codes") or [])
        entity_names = list(state.get("entity_names") or [])
        route_type = str(state.get("route_type") or "")

        if session_id:
            saver = self._get_history_saver()
            try:
                if original_query:
                    await asyncio.to_thread(
                        saver,
                        session_id=session_id,
                        role="user",
                        text=original_query,
                        rewritten_query=rewritten_query,
                        entity_codes=entity_codes,
                        entity_names=entity_names,
                        route_type=route_type,
                    )
                await asyncio.to_thread(
                    saver,
                    session_id=session_id,
                    role="assistant",
                    text=answer,
                    rewritten_query=rewritten_query,
                    entity_codes=entity_codes,
                    entity_names=entity_names,
                    route_type=route_type,
                    citations=citations,
                )
            except Exception as exc:
                self.logger.warning("写入 MongoDB 会话历史失败 (session_id=%s): %s", session_id, exc)

        if task_id:
            try:
                await asyncio.to_thread(set_task_result, task_id, "answer", answer)
                await asyncio.to_thread(set_task_result, task_id, "citations", citations)
                await asyncio.to_thread(set_task_result, task_id, "route_type", route_type)
            except Exception as exc:
                self.logger.warning("写入任务结果失败 (task_id=%s): %s", task_id, exc)


class FinalOutputNode(_TerminalBaseNode):
    """正常答复终态节点：提取最终答案、持久化历史并标记 `is_final=True`。"""

    name: str = "final_output_node"

    async def process(self, state: QueryGraphState) -> Dict[str, Any]:
        messages = list(state.get("messages") or [])
        answer = _extract_final_ai_answer(messages) or str(state.get("answer") or "").strip()
        if not answer:
            answer = DEFAULT_EMPTY_ANSWER_FALLBACK

        citations = list(state.get("citations") or [])
        await self._persist_turn(state, answer=answer, citations=citations)
        self.log_step("终态输出", f"answer_len={len(answer)}, citations={len(citations)}")
        return {
            "answer": answer,
            "citations": citations,
            "is_final": True,
        }


class RejectNode(_TerminalBaseNode):
    """合规前置拦截 / 无充分证据拒答终态节点。"""

    name: str = "reject_node"

    async def process(self, state: QueryGraphState) -> Dict[str, Any]:
        route_type = str(state.get("route_type") or "").strip()
        reject_reason = str(state.get("reject_reason") or "").strip()

        if route_type == "reject" or reject_reason:
            answer = build_compliance_reject_message(reject_reason)
            reason_tag = "compliance_reject"
        else:
            answer = NO_EVIDENCE_REJECT_MESSAGE
            reason_tag = "no_valid_evidence"

        await self._persist_turn(state, answer=answer, citations=[])
        self.log_step("拒答终态", f"type={reason_tag}, route={route_type}")
        return {
            "answer": answer,
            "citations": [],
            "is_final": True,
        }


class ClarifyNode(_TerminalBaseNode):
    """缺主体/缺年份模糊提问主动反问澄清终态节点。"""

    name: str = "clarify_node"

    async def process(self, state: QueryGraphState) -> Dict[str, Any]:
        question = str(state.get("clarify_question") or "").strip() or DEFAULT_CLARIFY_MESSAGE
        await self._persist_turn(state, answer=question, citations=[])
        self.log_step("反问澄清终态", f"question='{question[:120]}'")
        return {
            "answer": question,
            "citations": [],
            "is_final": True,
        }
