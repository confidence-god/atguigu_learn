"""原子块上下文拼装器（T-07）。

严格遵循 docs/DESIGN.md §6.1 与 AGENTS.md 红线 #8：
1. 定义 `AtomicEvidenceBlock` 与优先级：`sql_table(100) > full_table(80) > chart_detail(70) > text_parent(60)`；
2. 采用贪心预算入选策略（默认预算 `MAX_CONTEXT_CHARS = 14000`，超大核心表保底硬上限 `HARD_MAX_CHARS = 18000`）；
3. 铁律：永远不对单张财务表格或父块 `block.content` 做 `content[:N]` 中途截断，超预算块整块跳过并继续考察后续较小块；
4. 输出标准化 `<evidence>` XML 与编号一一对应的结构化 `citations` 列表。
"""

from __future__ import annotations

from decimal import Decimal
import logging
from typing import Any, Dict, List, Literal, Optional, Sequence
from xml.sax.saxutils import escape as xml_escape

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

BlockType = Literal["sql_table", "full_table", "text_parent", "chart_detail"]

BLOCK_TYPE_PRIORITY: Dict[str, int] = {
    "sql_table": 100,
    "full_table": 80,
    "chart_detail": 70,
    "text_parent": 60,
}

BLOCK_TYPE_CN_LABEL: Dict[str, str] = {
    "sql_table": "结构化财务指标表",
    "full_table": "完整财务表格",
    "chart_detail": "金融图表摘要",
    "text_parent": "文档正文段落",
}

DEFAULT_MAX_CONTEXT_CHARS = 14000
DEFAULT_HARD_MAX_CHARS = 18000
DEFAULT_MAX_SQL_DISPLAY_ROWS = 50
DEFAULT_METRICS_TABLE_NAME = "fin_data.company_financial_metrics"


class AtomicEvidenceBlock(BaseModel):
    """不可分割的原子证据块（单张完整表格 / SQL 结果表 / 完整父段落 / 图表详情）。"""

    citation_id: str = Field("", description="分配后的引用编号，如 'SQL1' 或 '来源1'")
    block_type: BlockType = Field(..., description="原子块类型")
    priority: int = Field(..., description="入选优先级：sql_table(100) > full_table(80) > chart_detail(70) > text_parent(60)")
    score: float = Field(0.0, description="相关性得分（SQL 固定 1.0，RAG 为 Rerank 分）")
    source_file: str = Field("", description="原始文件名")
    entity_name: str = Field("", description="主体名称（公司/基金/法规名）")
    period_label: str = Field("", description="期间或年份标签，如 '2025年报' / '2025'")
    page_num: int = Field(0, description="页码（0 表示无页码）")
    section_title: str = Field("", description="所属章节标题")
    table_name: str = Field("", description="SQL 来源表名")
    parent_id: str = Field("", description="MongoDB parent_id（用于审计去重）")
    content: str = Field(..., description="完整原子内容，严禁中途截断")
    char_len: int = Field(0, description="原子内容字符长度")


class AssembledContext(BaseModel):
    """拼装完成后的上下文产物。"""

    has_valid_evidence: bool = Field(False, description="是否存在至少 1 条有效证据")
    evidence_blocks: List[AtomicEvidenceBlock] = Field(default_factory=list, description="最终入选的原子块列表")
    citations: List[Dict[str, Any]] = Field(default_factory=list, description="与 <evidence id> 严格一一对应的结构化引用列表")
    context_xml: str = Field("", description="供 generate_answer 使用的标准 <evidence> XML 文本")
    used_chars: int = Field(0, description="入选内容总字符数")
    dropped_count: int = Field(0, description="因超出预算被整块跳过的候选块数量")


def _xml_attr(value: Any) -> str:
    """安全转义 XML 属性值（避免双引号、尖括号破坏标签）。"""
    return xml_escape(str(value or ""), {'"': "&quot;", "'": "&apos;"})


def _format_cell_value(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, Decimal):
        text = format(val, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"
    text = str(val).replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").strip()
    return text if text else "-"


def format_sql_result_as_markdown(
    rows: Sequence[Dict[str, Any]],
    columns: Optional[Sequence[str]] = None,
    *,
    max_display_rows: int = DEFAULT_MAX_SQL_DISPLAY_ROWS,
) -> str:
    """将 PostgreSQL 查询结果格式化为完整 Markdown 表格（最多展示前 50 行并注明总行数）。"""
    if not rows:
        return ""

    col_list = list(columns) if columns else list(rows[0].keys())
    if not col_list:
        return ""

    total_rows = len(rows)
    display_rows = rows[:max_display_rows]

    header_line = "| " + " | ".join(_format_cell_value(c) for c in col_list) + " |"
    sep_line = "| " + " | ".join("---" for _ in col_list) + " |"
    body_lines = [
        "| " + " | ".join(_format_cell_value(r.get(c)) for c in col_list) + " |"
        for r in display_rows
    ]

    lines = [header_line, sep_line, *body_lines]
    if total_rows > max_display_rows:
        lines.append(f"\n> 注：SQL 共返回 {total_rows} 行记录，以上完整展示前 {max_display_rows} 行。")
    return "\n".join(lines)


def _normalize_block_type(raw_type: Optional[str]) -> BlockType:
    val = str(raw_type or "").strip().lower()
    if val in BLOCK_TYPE_PRIORITY:
        return val  # type: ignore[return-value]
    if "table" in val:
        return "full_table"
    if "chart" in val or "img" in val or "image" in val:
        return "chart_detail"
    return "text_parent"


def _build_period_label(raw_block: Dict[str, Any]) -> str:
    if raw_block.get("period_label"):
        return str(raw_block["period_label"]).strip()
    report_year = raw_block.get("report_year")
    if report_year and int(report_year) > 0:
        return str(int(report_year))
    covered = raw_block.get("covered_years")
    if isinstance(covered, list) and covered:
        years = sorted({int(y) for y in covered if y})
        if years:
            return f"{years[0]}-{years[-1]}" if len(years) > 1 else str(years[0])
    return ""


def _render_evidence_xml(blocks: Sequence[AtomicEvidenceBlock]) -> str:
    """按 DESIGN.md §6.1(3) 规范渲染标准化 `<evidence>` XML 文本。"""
    parts: List[str] = []
    for block in blocks:
        type_cn = BLOCK_TYPE_CN_LABEL.get(block.block_type, block.block_type)
        if block.block_type == "sql_table":
            attrs = [
                f'id="{_xml_attr(block.citation_id)}"',
                f'type="{_xml_attr(type_cn)}"',
                f'table="{_xml_attr(block.table_name or DEFAULT_METRICS_TABLE_NAME)}"',
                'note="金额统一为亿元，比率/增速为百分比数值"',
            ]
        else:
            attrs = [
                f'id="{_xml_attr(block.citation_id)}"',
                f'type="{_xml_attr(type_cn)}"',
                f'file="{_xml_attr(block.source_file)}"',
            ]
            if block.entity_name:
                attrs.append(f'entity="{_xml_attr(block.entity_name)}"')
            if block.period_label:
                attrs.append(f'period="{_xml_attr(block.period_label)}"')
            if block.page_num > 0:
                attrs.append(f'page="{block.page_num}"')
            if block.section_title:
                attrs.append(f'section="{_xml_attr(block.section_title)}"')

        tag_open = f"<evidence {' '.join(attrs)}>"
        parts.append(f"{tag_open}\n{block.content}\n</evidence>")
    return "\n\n".join(parts)


def _build_citation_dict(block: AtomicEvidenceBlock) -> Dict[str, Any]:
    if block.block_type == "sql_table":
        table = block.table_name or DEFAULT_METRICS_TABLE_NAME
        label = f"[{block.citation_id}: {table}]"
    else:
        page_suffix = f" P.{block.page_num}" if block.page_num > 0 else ""
        file_part = block.source_file or block.entity_name or "未知文档"
        label = f"[{block.citation_id}: {file_part}{page_suffix}]"

    return {
        "citation_id": block.citation_id,
        "label": label,
        "block_type": block.block_type,
        "source_file": block.source_file,
        "entity_name": block.entity_name,
        "period_label": block.period_label,
        "page_num": block.page_num,
        "section_title": block.section_title,
        "table_name": block.table_name,
        "parent_id": block.parent_id,
        "score": round(float(block.score), 4),
    }


def assemble_evidence_context(
    rag_parent_blocks: Optional[Sequence[Dict[str, Any]]] = None,
    sql_result_rows: Optional[Sequence[Dict[str, Any]]] = None,
    sql_columns: Optional[Sequence[str]] = None,
    *,
    sql_table_name: str = DEFAULT_METRICS_TABLE_NAME,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    hard_max_chars: int = DEFAULT_HARD_MAX_CHARS,
    max_sql_display_rows: int = DEFAULT_MAX_SQL_DISPLAY_ROWS,
) -> AssembledContext:
    """将 RAG 父块/完整表格与 SQL 结果按原子块预算拼装为标准证据上下文。

    拼装规则：
    1. 按 `(priority DESC, score DESC)` 排序；
    2. `used_chars + char_len <= max_context_chars` 则整块入选；
    3. 若超大核心表格（`sql_table` / `full_table`）超出剩余预算，但尚无同类核心表入选且
       `used_chars + char_len <= hard_max_chars`，允许整块保底入选；
    4. 否则整块跳过，继续考察后续较小块；**严禁对任何块的 `content` 做中途切片截断**。
    """
    candidates: List[AtomicEvidenceBlock] = []

    # 1. SQL 结果组装为单一最高优先级原子块
    if sql_result_rows:
        md_table = format_sql_result_as_markdown(
            sql_result_rows,
            columns=sql_columns,
            max_display_rows=max_sql_display_rows,
        )
        if md_table:
            candidates.append(
                AtomicEvidenceBlock(
                    block_type="sql_table",
                    priority=BLOCK_TYPE_PRIORITY["sql_table"],
                    score=1.0,
                    source_file=sql_table_name,
                    table_name=sql_table_name,
                    content=md_table,
                    char_len=len(md_table),
                )
            )

    # 2. RAG 回表父块组装为原子块
    if rag_parent_blocks:
        for raw in rag_parent_blocks:
            content = str(raw.get("content") or "").strip()
            if not content:
                continue
            btype = _normalize_block_type(raw.get("block_type") or raw.get("doc_type"))
            score = float(raw.get("score") if raw.get("score") is not None else raw.get("rerank_score") or 0.0)
            candidates.append(
                AtomicEvidenceBlock(
                    block_type=btype,
                    priority=BLOCK_TYPE_PRIORITY[btype],
                    score=score,
                    source_file=str(raw.get("source_file") or raw.get("file_name") or "").strip(),
                    entity_name=str(raw.get("entity_name") or raw.get("company_name") or "").strip(),
                    period_label=_build_period_label(raw),
                    page_num=int(raw.get("page_num") or 0),
                    section_title=str(raw.get("section_title") or raw.get("title") or "").strip(),
                    parent_id=str(raw.get("parent_id") or "").strip(),
                    content=content,
                    char_len=len(content),
                )
            )

    if not candidates:
        return AssembledContext(has_valid_evidence=False)

    # 3. 排序：(priority DESC, score DESC)（Python timsort 保持同分输入稳定性）
    candidates.sort(key=lambda b: (-b.priority, -b.score))

    # 4. 贪心不可分割预算入选
    selected: List[AtomicEvidenceBlock] = []
    selected_types: set[str] = set()
    used_chars = 0
    dropped_count = 0

    for block in candidates:
        fits_normal = (used_chars + block.char_len) <= max_context_chars
        fits_core_table_fallback = (
            block.block_type in {"sql_table", "full_table"}
            and block.block_type not in selected_types
            and (used_chars + block.char_len) <= hard_max_chars
        )

        if fits_normal or fits_core_table_fallback:
            selected.append(block)
            selected_types.add(block.block_type)
            used_chars += block.char_len
        else:
            dropped_count += 1

    # 5. 顺序编号（SQL1.. / 来源1..），保证 XML id 与 citations 严格一一对应
    sql_idx = 0
    rag_idx = 0
    numbered_blocks: List[AtomicEvidenceBlock] = []
    for block in selected:
        if block.block_type == "sql_table":
            sql_idx += 1
            cid = f"SQL{sql_idx}"
        else:
            rag_idx += 1
            cid = f"来源{rag_idx}"
        numbered_blocks.append(block.model_copy(update={"citation_id": cid}))

    context_xml = _render_evidence_xml(numbered_blocks)
    citations = [_build_citation_dict(b) for b in numbered_blocks]

    logger.debug(
        "原子块上下文拼装完成: 入选=%d, 跳过=%d, 总字符=%d (预算=%d, 硬上限=%d)",
        len(numbered_blocks),
        dropped_count,
        used_chars,
        max_context_chars,
        hard_max_chars,
    )
    return AssembledContext(
        has_valid_evidence=len(numbered_blocks) > 0,
        evidence_blocks=numbered_blocks,
        citations=citations,
        context_xml=context_xml,
        used_chars=used_chars,
        dropped_count=dropped_count,
    )
