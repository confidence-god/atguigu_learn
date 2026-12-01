"""查询意图分析、多轮指代消解、实体对齐与 5 态路由节点（T-11）。

严格遵循 docs/DESIGN.md §5.3(1) 与 AGENTS.md 红线 #1 / #3：
1. 全异步实现，MongoDB 历史加载与 PostgreSQL `company_master` 读取均经 `asyncio.to_thread` 卸载；
2. 注入当前系统日期，结合多轮历史完成指代消解与相对年份换算；
3. 使用 Pydantic `QueryAnalysisOutput` 强类型输出 5 态路由决策：
   `reject` / `clarify` / `sql_only` / `rag_only` / `hybrid`；
4. 仅增量返回本节点负责的字段字典，绝不返回全量 `state`。
"""

from __future__ import annotations

import asyncio
from datetime import date
import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from langchain_core.messages import HumanMessage, SystemMessage

from financial_rag.core.exceptions import StateFieldError
from financial_rag.processor.base_node import BaseNode
from financial_rag.processor.query_process.state import QueryGraphState
from financial_rag.prompt.query_prompt import (
    QUERY_ANALYZE_SYSTEM_PROMPT,
    build_query_analyze_prompt,
)
from financial_rag.prompt.schemas import QueryAnalysisOutput
from financial_rag.storage.pg_repository import PGRepository

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")

# 极端降级时的确定性高危合规/注入关键词兜底
_FALLBACK_REJECT_PATTERNS = (
    "满仓",
    "加仓",
    "清仓",
    "推荐几只股票",
    "推荐股票",
    "荐股",
    "必涨",
    "目标价",
    "明天涨",
    "明天跌",
    "下个月涨",
    "承诺保本",
    "保本保收益",
    "drop table",
    "delete from",
    "truncate table",
    "update fin_",
)


def _sanitize_history_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """移除 MongoDB ObjectId 等不可序列化对象，保留轻量多轮历史视图。"""
    cleaned: List[Dict[str, Any]] = []
    for item in records:
        if not isinstance(item, dict):
            continue
        cleaned.append(
            {
                "role": str(item.get("role") or ""),
                "text": str(item.get("text") or ""),
                "rewritten_query": str(item.get("rewritten_query") or ""),
                "entity_codes": list(item.get("entity_codes") or item.get("company_codes") or []),
                "entity_names": list(item.get("entity_names") or item.get("company_names") or []),
                "route_type": str(item.get("route_type") or ""),
                "ts": item.get("ts"),
            }
        )
    return cleaned


def _format_history_text(history: Sequence[Dict[str, Any]]) -> str:
    if not history:
        return ""
    lines: List[str] = []
    for idx, msg in enumerate(history, 1):
        role = "用户" if msg.get("role") == "user" else "助手"
        text = str(msg.get("text") or "").strip()
        if len(text) > 400:
            text = text[:400] + "..."
        extra_parts: List[str] = []
        names = msg.get("entity_names") or []
        codes = msg.get("entity_codes") or []
        if names:
            extra_parts.append(f"实体={','.join(str(x) for x in names)}")
        if codes:
            extra_parts.append(f"代码={','.join(str(x) for x in codes)}")
        suffix = f"（{'；'.join(extra_parts)}）" if extra_parts else ""
        lines.append(f"{idx}. [{role}]{suffix}: {text}")
    return "\n".join(lines)


def _format_company_master_text(companies: Sequence[Dict[str, Any]]) -> str:
    if not companies:
        return ""
    lines: List[str] = []
    for comp in companies:
        code = str(comp.get("company_code") or "").strip()
        short_name = str(comp.get("short_name") or "").strip()
        full_name = str(comp.get("full_name") or "").strip()
        industry = str(comp.get("industry") or "").strip()
        raw_aliases = comp.get("aliases") or []
        if isinstance(raw_aliases, str):
            try:
                raw_aliases = json.loads(raw_aliases)
            except Exception:
                raw_aliases = [raw_aliases] if raw_aliases else []
        aliases_str = "/".join(str(a).strip() for a in raw_aliases if str(a).strip())
        parts = [f"代码={code}", f"简称={short_name}"]
        if full_name and full_name != short_name:
            parts.append(f"全称={full_name}")
        if aliases_str:
            parts.append(f"别名={aliases_str}")
        if industry:
            parts.append(f"行业={industry}")
        lines.append("- " + " | ".join(parts))
    return "\n".join(lines)


def _extract_json_payload(raw_text: str) -> Optional[Dict[str, Any]]:
    text = (raw_text or "").strip()
    if not text:
        return None
    m = _JSON_BLOCK_RE.search(text)
    candidate = m.group(1) if m else text
    try:
        data = json.loads(candidate)
        return data if isinstance(data, dict) else None
    except Exception:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(candidate[start : end + 1])
                return data if isinstance(data, dict) else None
            except Exception:
                return None
        return None


def _fallback_query_analysis(
    query: str,
    companies: Sequence[Dict[str, Any]],
) -> QueryAnalysisOutput:
    """LLM 不可用或解析失败时的确定性兜底路由，保证工作流不崩溃。"""
    lowered = query.lower()
    for pat in _FALLBACK_REJECT_PATTERNS:
        if pat in lowered:
            return QueryAnalysisOutput(
                route_type="reject",
                rewritten_query=query,
                reject_reason="触发合规或数据库安全拦截规则，无法提供投资买卖建议、行情预测或数据修改服务。",
            )

    matched_codes: List[str] = []
    matched_names: List[str] = []
    for comp in companies:
        code = str(comp.get("company_code") or "").strip()
        short_name = str(comp.get("short_name") or "").strip()
        full_name = str(comp.get("full_name") or "").strip()
        if (code and code.lower() in lowered) or (short_name and short_name in query) or (full_name and full_name in query):
            if code and code not in matched_codes:
                matched_codes.append(code)
            if short_name and short_name not in matched_names:
                matched_names.append(short_name)

    years = sorted({int(y) for y in _YEAR_RE.findall(query) if 1995 <= int(y) <= 2035})
    return QueryAnalysisOutput(
        route_type="rag_only",
        rewritten_query=query,
        entity_codes=matched_codes,
        entity_names=matched_names,
        years=years,
        doc_categories=[],
    )


class QueryAnalyzeNode(BaseNode):
    """查询意图分析、多轮指代消解、实体对齐与 5 态路由节点。"""

    name: str = "query_analyze"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        llm: Optional[Any] = None,
        pg_repo: Optional[PGRepository] = None,
        history_fetcher: Optional[Callable[[str, int], List[Dict[str, Any]]]] = None,
        date_provider: Optional[Callable[[], date]] = None,
        history_limit: int = 6,
        company_limit: int = 200,
    ) -> None:
        super().__init__(config=config)
        self._llm = llm
        self._pg_repo = pg_repo
        self._history_fetcher = history_fetcher
        self._date_provider = date_provider or date.today
        self.history_limit = int(history_limit)
        self.company_limit = int(company_limit)

    def _get_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        from financial_rag.utils.client.ai_clients import AIClients

        return AIClients.get_llm_openai(response_format=False)

    def _get_pg_repo(self) -> PGRepository:
        if self._pg_repo is not None:
            return self._pg_repo
        return PGRepository()

    async def _load_history(self, state: QueryGraphState) -> List[Dict[str, Any]]:
        session_id = str(state.get("session_id") or "").strip()
        if not session_id:
            preset = state.get("history") or []
            return _sanitize_history_records(preset)

        fetcher = self._history_fetcher
        if fetcher is None:
            from financial_rag.utils.mongo_history_util import get_recent_messages

            fetcher = get_recent_messages
        try:
            records = await asyncio.to_thread(fetcher, session_id, self.history_limit)
            return _sanitize_history_records(records or [])
        except Exception as e:
            self.logger.warning("读取会话历史失败（session_id=%s），降级为空历史: %s", session_id, e)
            return []

    async def _load_companies(self) -> List[Dict[str, Any]]:
        repo = self._get_pg_repo()
        try:
            companies = await asyncio.to_thread(repo.list_companies, self.company_limit)
            return list(companies or [])
        except Exception as e:
            self.logger.warning("读取 company_master 失败，降级为空主表: %s", e)
            return []

    async def _invoke_structured_analysis(
        self,
        messages: List[Any],
    ) -> Optional[QueryAnalysisOutput]:
        llm = self._get_llm()

        # 优先采用 LangChain 原生 Pydantic Structured Output
        with_structured = getattr(llm, "with_structured_output", None)
        if callable(with_structured):
            try:
                structured_llm = with_structured(QueryAnalysisOutput)
                res = await structured_llm.ainvoke(messages)
                if isinstance(res, QueryAnalysisOutput):
                    return res
                if isinstance(res, dict):
                    return QueryAnalysisOutput.model_validate(res)
            except Exception as e:
                self.logger.warning("with_structured_output 解析失败，尝试回退普通 JSON 解析: %s", e)

        # 回退：普通文本输出 + JSON 提取校验
        try:
            raw = await llm.ainvoke(messages)
            content = getattr(raw, "content", raw)
            if isinstance(content, QueryAnalysisOutput):
                return content
            if isinstance(content, dict):
                return QueryAnalysisOutput.model_validate(content)
            payload = _extract_json_payload(str(content or ""))
            if payload is not None:
                return QueryAnalysisOutput.model_validate(payload)
        except Exception as e:
            self.logger.warning("普通 LLM 意图分析调用失败，将启用确定性兜底: %s", e)

        return None

    async def process(self, state: QueryGraphState) -> Dict[str, Any]:
        original_query = str(state.get("original_query") or "").strip()
        if not original_query:
            raise StateFieldError(node_name=self.name, field_name="original_query", expected_type=str)

        # 并发加载会话历史与公司标准主表（均通过 to_thread 卸载同步 SDK）
        history, companies = await asyncio.gather(
            self._load_history(state),
            self._load_companies(),
        )

        current_date = self._date_provider().isoformat()
        user_prompt = build_query_analyze_prompt(
            original_query,
            current_date=current_date,
            history_text=_format_history_text(history),
            company_master_text=_format_company_master_text(companies),
        )
        messages = [
            SystemMessage(content=QUERY_ANALYZE_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]

        analysis = await self._invoke_structured_analysis(messages)
        if analysis is None:
            analysis = _fallback_query_analysis(original_query, companies)
            self.logger.warning("query_analyze 使用确定性兜底结果: route_type=%s", analysis.route_type)

        rewritten = analysis.rewritten_query or original_query
        self.log_step(
            "意图路由",
            (
                f"route={analysis.route_type} | rewritten='{rewritten}' | "
                f"codes={analysis.entity_codes} | names={analysis.entity_names} | "
                f"years={analysis.years} | categories={list(analysis.doc_categories)}"
            ),
        )

        return {
            "history": history,
            "rewritten_query": rewritten,
            "route_type": analysis.route_type,
            "entity_codes": list(analysis.entity_codes),
            "entity_names": list(analysis.entity_names),
            "years": list(analysis.years),
            "doc_categories": list(analysis.doc_categories),
            "reject_reason": analysis.reject_reason,
            "clarify_question": analysis.clarify_question,
        }
