"""LLM 结构化输出（Structured Output）Pydantic 模型定义（T-07）。

与 docs/DESIGN.md §3.1、§4.1、§5.3 严格对齐：
- `DocMetadataOutput`: 导入侧 `metadata_tag_node` 文档级泛化元数据输出；
- `QueryAnalysisOutput`: 查询侧 `query_analyze` 5 态路由与实体/年份提取输出；
- `SqlGenerationOutput`: 查询侧 `sql_subgraph` Text-to-SQL 结构化输出。
"""

from __future__ import annotations

from typing import Any, List, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

DocCategory = Literal["financial_report", "fund_doc", "policy", "faq", "risk_disclosure"]
EntityType = Literal["company", "fund", "policy", "general"]
RouteType = Literal["rag_only", "sql_only", "hybrid", "clarify", "reject"]

VALID_DOC_CATEGORIES = ("financial_report", "fund_doc", "policy", "faq", "risk_disclosure")


def _dedup_sorted_years(raw_years: Any) -> List[int]:
    if not raw_years:
        return []
    result: List[int] = []
    seen = set()
    for item in raw_years:
        try:
            y = int(item)
        except (TypeError, ValueError):
            continue
        if 1990 <= y <= 2100 and y not in seen:
            seen.add(y)
            result.append(y)
    return sorted(result)


def _dedup_clean_strings(raw_items: Any) -> List[str]:
    if not raw_items:
        return []
    result: List[str] = []
    seen = set()
    for item in raw_items:
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            result.append(s)
    return result


class DocMetadataOutput(BaseModel):
    """文档级泛化金融元数据抽取输出（供 `metadata_tag_node` 使用）。"""

    doc_category: DocCategory = Field(
        ...,
        description="文档五大分类：financial_report | fund_doc | policy | faq | risk_disclosure",
    )
    entity_type: EntityType = Field(
        "general",
        description="主体类型：company | fund | policy | general",
    )
    entity_code: str = Field(
        "",
        description="标准代码（如股票代码 600176.SH、基金代码 167501、政策文号），无则为空字符串",
    )
    entity_name: str = Field(
        "",
        description="标准主体名称（如 中国巨石、安信宝利债券LOF(D类)、证券期货投资者适当性管理办法）",
    )
    report_year: int = Field(
        0,
        ge=0,
        le=2100,
        description="文档归属年份（如 2025；无明确年份的法规/FAQ 为 0）",
    )
    covered_years: List[int] = Field(
        default_factory=list,
        description="文档内容覆盖的全部年份列表（如 [2023, 2024, 2025]），用于避免跨年对比漏召回",
    )

    @field_validator("entity_code", "entity_name", mode="before")
    @classmethod
    def _strip_str(cls, v: Any) -> str:
        return str(v or "").strip()

    @field_validator("covered_years", mode="before")
    @classmethod
    def _clean_years(cls, v: Any) -> List[int]:
        return _dedup_sorted_years(v)

    @model_validator(mode="after")
    def _ensure_report_year_in_covered(self) -> "DocMetadataOutput":
        if self.report_year >= 1990 and self.report_year not in self.covered_years:
            self.covered_years = sorted([*self.covered_years, self.report_year])
        return self


class QueryAnalysisOutput(BaseModel):
    """查询意图分析、指代消解、实体对齐与 5 态路由决策输出（供 `query_analyze` 使用）。"""

    route_type: RouteType = Field(
        ...,
        description="5 态意图路由：rag_only | sql_only | hybrid | clarify | reject",
    )
    rewritten_query: str = Field(
        ...,
        min_length=1,
        description="结合历史对话消解指代、补全绝对年份后的完整独立问题",
    )
    entity_codes: List[str] = Field(
        default_factory=list,
        description="对齐后的标准股票/基金代码列表（支持跨公司对比）",
    )
    entity_names: List[str] = Field(
        default_factory=list,
        description="涉及的标准公司/基金/法规名称列表",
    )
    years: List[int] = Field(
        default_factory=list,
        description="涉及年份列表，支持跨年如 [2024, 2025]",
    )
    doc_categories: List[DocCategory] = Field(
        default_factory=list,
        description="限定的文档分类，空列表表示不限定分类",
    )
    clarify_question: str = Field(
        "",
        description="仅 route_type=clarify 时必填，清晰礼貌反问缺失的主体/年份/基金份额类别",
    )
    reject_reason: str = Field(
        "",
        description="仅 route_type=reject 时必填，简要说明触发的合规或安全拦截原因",
    )

    @field_validator("rewritten_query", "clarify_question", "reject_reason", mode="before")
    @classmethod
    def _strip_text(cls, v: Any) -> str:
        return str(v or "").strip()

    @field_validator("entity_codes", "entity_names", mode="before")
    @classmethod
    def _clean_entities(cls, v: Any) -> List[str]:
        return _dedup_clean_strings(v)

    @field_validator("years", mode="before")
    @classmethod
    def _clean_years(cls, v: Any) -> List[int]:
        return _dedup_sorted_years(v)

    @field_validator("doc_categories", mode="before")
    @classmethod
    def _filter_doc_categories(cls, v: Any) -> List[str]:
        if not v:
            return []
        valid: List[str] = []
        seen = set()
        for item in v:
            val = str(item or "").strip().lower()
            if val in VALID_DOC_CATEGORIES and val not in seen:
                seen.add(val)
                valid.append(val)
        return valid

    @model_validator(mode="after")
    def _validate_terminal_fields(self) -> "QueryAnalysisOutput":
        if self.route_type == "clarify" and not self.clarify_question:
            self.clarify_question = "请问您具体想查询哪家公司（或哪只基金/份额类别）以及哪个报告期的数据？"
        if self.route_type == "reject" and not self.reject_reason:
            self.reject_reason = "该请求涉及投资买卖建议、未来行情预测或违规操作，系统无法提供相关答复。"
        return self


class SqlGenerationOutput(BaseModel):
    """Text-to-SQL 结构化生成输出（供 `sql_subgraph` 使用）。"""

    sql: str = Field(..., min_length=1, description="单条只读 PostgreSQL SELECT 查询语句")
    explanation: str = Field("", description="查询逻辑简述（含使用的筛选口径与排序方式）")
