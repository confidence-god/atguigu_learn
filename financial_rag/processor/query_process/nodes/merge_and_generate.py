"""证据汇合、答案生成与高精度金融计算 ReAct 循环节点（T-13）。

严格遵循 docs/DESIGN.md §5.2、§5.3(4)、§6.1、§6.2 与 AGENTS.md 红线 #1 / #6 / #8：
1. `ContextMergeNode` (`context_merge_node`):
   - 调用 `tools/context_assembler.py` 不可分割原子块拼装算法（严禁截断单张财务表格或父块）；
   - 注入 6 条金融口径冲突裁决 + 合规溯源 System Prompt 与 `<evidence>` XML；
   - 若无任何有效证据，置 `has_valid_evidence=False` 路由至 `reject_node`。
2. `GenerateAnswerNode` (`generate_answer`):
   - 绑定 `tools/calc_tools.py` 的 5 个 Decimal 金融计算工具执行 ReAct 推理；
   - 节点名严格固定为 `generate_answer`，以便 M4 `astream_events` 仅向前端流式推送该节点的非 `tool_call_chunks` 增量文本；
   - 当 `tool_call_count >= 5` 时自动解除工具绑定并要求直接基于已有证据和计算结果收敛作答。
3. `CalcToolsNode` (`calc_tools_node`):
   - 安全执行 `AIMessage.tool_calls` 对应的确定性 `Decimal` 工具，异常转为错误 `ToolMessage` 不中断主图；
   - 每次调用严格递增 `tool_call_count += 1`，与主图条件边共同构成 `tool_call_count < 5` 硬熔断。
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from financial_rag.processor.base_node import BaseNode
from financial_rag.processor.query_process.state import QueryGraphState
from financial_rag.prompt.query_prompt import (
    ANSWER_GENERATION_SYSTEM_PROMPT,
    build_answer_user_prompt,
)
from financial_rag.tools.calc_tools import CALC_TOOLS
from financial_rag.tools.context_assembler import (
    DEFAULT_HARD_MAX_CHARS,
    DEFAULT_MAX_CONTEXT_CHARS,
    DEFAULT_METRICS_TABLE_NAME,
    assemble_evidence_context,
)

MAX_TOOL_CALL_ROUNDS = 5


class ContextMergeNode(BaseNode):
    """双路证据安全汇合、原子块预算拼装与口径冲突 Prompt 注入节点。"""

    name: str = "context_merge_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        hard_max_chars: int = DEFAULT_HARD_MAX_CHARS,
        sql_table_name: str = DEFAULT_METRICS_TABLE_NAME,
    ) -> None:
        super().__init__(config=config)
        self.max_context_chars = int(max_context_chars)
        self.hard_max_chars = int(hard_max_chars)
        self.sql_table_name = sql_table_name

    async def process(self, state: QueryGraphState) -> Dict[str, Any]:
        rag_blocks = list(state.get("rag_parent_blocks") or [])
        sql_rows = list(state.get("sql_result_rows") or [])
        sql_columns = list(state.get("sql_columns") or [])

        assembled = assemble_evidence_context(
            rag_parent_blocks=rag_blocks,
            sql_result_rows=sql_rows,
            sql_columns=sql_columns or None,
            sql_table_name=self.sql_table_name,
            max_context_chars=self.max_context_chars,
            hard_max_chars=self.hard_max_chars,
        )

        if not assembled.has_valid_evidence:
            self.log_step(
                "证据充分性校验",
                (
                    f"无有效证据 (rag_blocks={len(rag_blocks)}, sql_rows={len(sql_rows)}, "
                    f"sql_error={state.get('sql_error') or 'none'}) -> 路由至 reject_node"
                ),
            )
            return {
                "has_valid_evidence": False,
                "evidence_blocks": [],
                "citations": [],
                "system_prompt": "",
                "context_prompt": "",
            }

        original_query = str(state.get("original_query") or "").strip()
        rewritten_query = str(state.get("rewritten_query") or original_query).strip()
        context_prompt = build_answer_user_prompt(
            original_query=original_query,
            rewritten_query=rewritten_query,
            context_xml=assembled.context_xml,
        )

        self.log_step(
            "证据拼装完成",
            (
                f"selected={len(assembled.evidence_blocks)}, dropped={assembled.dropped_count}, "
                f"used_chars={assembled.used_chars}, citations={[c['citation_id'] for c in assembled.citations]}"
            ),
        )
        return {
            "has_valid_evidence": True,
            "evidence_blocks": [b.model_dump() for b in assembled.evidence_blocks],
            "citations": assembled.citations,
            "system_prompt": ANSWER_GENERATION_SYSTEM_PROMPT,
            "context_prompt": context_prompt,
        }


class GenerateAnswerNode(BaseNode):
    """金融推理与答案生成节点（绑定 `calc_tools`，支持流式输出与 5 轮熔断收敛）。"""

    name: str = "generate_answer"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        llm: Optional[Any] = None,
        tools: Optional[Sequence[Any]] = None,
        max_tool_calls: int = MAX_TOOL_CALL_ROUNDS,
    ) -> None:
        super().__init__(config=config)
        self._llm = llm
        self.tools: List[Any] = list(tools) if tools is not None else list(CALC_TOOLS)
        self.max_tool_calls = int(max_tool_calls)

    def _get_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        from financial_rag.utils.client.ai_clients import AIClients

        return AIClients.get_llm_openai(response_format=False)

    async def process(self, state: QueryGraphState) -> Dict[str, Any]:
        existing_messages: List[BaseMessage] = list(state.get("messages") or [])
        tool_call_count = int(state.get("tool_call_count") or 0)

        new_messages: List[BaseMessage] = []
        if not existing_messages:
            system_prompt = str(state.get("system_prompt") or ANSWER_GENERATION_SYSTEM_PROMPT)
            context_prompt = str(
                state.get("context_prompt")
                or state.get("rewritten_query")
                or state.get("original_query")
                or ""
            )
            seed_messages: List[BaseMessage] = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=context_prompt),
            ]
            invoke_messages = list(seed_messages)
            new_messages.extend(seed_messages)
        else:
            invoke_messages = list(existing_messages)

        llm = self._get_llm()
        allow_tools = bool(self.tools) and tool_call_count < self.max_tool_calls

        if allow_tools and callable(getattr(llm, "bind_tools", None)):
            runnable = llm.bind_tools(self.tools)
        else:
            runnable = llm
            if tool_call_count >= self.max_tool_calls:
                self.log_step("工具熔断收敛", f"tool_call_count={tool_call_count} >= {self.max_tool_calls}，强制输出终态答复")
                force_msg = HumanMessage(
                    content="计算工具调用轮次已达上限，请直接基于已有金融证据与已完成的计算结果给出完整、严谨的最终回答，不要再调用工具。"
                )
                invoke_messages.append(force_msg)
                new_messages.append(force_msg)

        response = await runnable.ainvoke(invoke_messages)
        if not isinstance(response, BaseMessage):
            response = AIMessage(content=str(response or ""))

        tool_calls = getattr(response, "tool_calls", None) or []
        if tool_calls:
            self.log_step(
                "发起工具调用",
                f"round={tool_call_count + 1}/{self.max_tool_calls}, tools={[tc.get('name') for tc in tool_calls]}",
            )
        else:
            content_preview = str(getattr(response, "content", "") or "").replace("\n", " ")[:120]
            self.log_step("生成终态答复", f"len={len(str(getattr(response, 'content', '') or ''))}, preview='{content_preview}'")

        new_messages.append(response)
        return {"messages": new_messages}


class CalcToolsNode(BaseNode):
    """高精度 Decimal 金融计算沙箱执行节点（同步递增 `tool_call_count`）。"""

    name: str = "calc_tools_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        tools: Optional[Sequence[Any]] = None,
    ) -> None:
        super().__init__(config=config)
        tool_list = list(tools) if tools is not None else list(CALC_TOOLS)
        self._tool_map: Dict[str, Any] = {t.name: t for t in tool_list}

    async def process(self, state: QueryGraphState) -> Dict[str, Any]:
        messages = list(state.get("messages") or [])
        last_msg = messages[-1] if messages else None
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        current_count = int(state.get("tool_call_count") or 0)

        if not tool_calls:
            return {"tool_call_count": current_count}

        tool_messages: List[ToolMessage] = []
        for idx, tc in enumerate(tool_calls):
            tool_name = str(tc.get("name") or "").strip()
            tool_call_id = str(tc.get("id") or f"call_{current_count}_{idx}")
            raw_args = tc.get("args", {})
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args)
                except Exception:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}

            tool_obj = self._tool_map.get(tool_name)
            if tool_obj is None:
                err_text = f"未找到已注册的计算工具: {tool_name}"
                self.logger.warning(err_text)
                tool_messages.append(
                    ToolMessage(
                        content=err_text,
                        tool_call_id=tool_call_id,
                        name=tool_name or "unknown_tool",
                        status="error",
                    )
                )
                continue

            try:
                output = await asyncio.to_thread(tool_obj.invoke, args)
                output_str = str(output)
                self.log_step("计算工具完成", f"tool={tool_name} | args={args} | result={output_str}")
                tool_messages.append(
                    ToolMessage(
                        content=output_str,
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )
            except Exception as exc:
                err_text = f"计算工具 {tool_name} 执行失败: {exc}"
                self.logger.warning("%s | args=%s", err_text, args)
                tool_messages.append(
                    ToolMessage(
                        content=err_text,
                        tool_call_id=tool_call_id,
                        name=tool_name,
                        status="error",
                    )
                )

        return {
            "messages": tool_messages,
            "tool_call_count": current_count + 1,
        }
