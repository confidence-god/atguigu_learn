"""文档统一切分器（T-08：表格不切断 + 父子切分 + 页码/章节提取）。

严格遵循 docs/DESIGN.md §3.3、§4.3 与 AGENTS.md 红线 #8：
1. 识别 HTML `<table ...>...</table>`（支持属性/多行/大小写）与原生 Markdown 管道表格，
   跳过代码块围栏内内容，整张表格作为独立 `full_table` 父块完整保留、严禁切断；
2. 非表格正文按 Markdown 标题层级切分父块（目标 1200~2000 字，过短同级合并、过长按段落切分），
   父块内再按 450 字（overlap 80）切分为 `text` 子块并 100% 关联 `parent_id`；
3. 支持从文档分页标记或 MinerU `*_content_list.json` 提取 `page_num` 与 `section_title`，
   并硬控单条子块 ≤ 4000 字（防止 Milvus VARCHAR 超限）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

from financial_rag.core.exceptions import DocumentSplitError

logger = logging.getLogger(__name__)

DEFAULT_PARENT_MIN_CHARS = 1200
DEFAULT_PARENT_MAX_CHARS = 2000
DEFAULT_CHILD_CHUNK_SIZE = 450
DEFAULT_CHILD_CHUNK_OVERLAP = 80
MAX_CHILD_CONTENT_CHARS = 4000

_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_HTML_TABLE_OPEN_RE = re.compile(r"<table\b[^>]*>", re.IGNORECASE)
_HTML_TABLE_CLOSE_RE = re.compile(r"</table\s*>", re.IGNORECASE)

# 显式分页标记（兼容 MinerU / 手工标注常见格式）
_PAGE_MARKER_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*<!--\s*(?:page|page_num|page_idx)\s*[:=\s]\s*(\d+)\s*-->\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-=]{3,}\s*page\s*(\d+)\s*[-=]{3,}\s*$", re.IGNORECASE),
    re.compile(r"^\s*\[page\s*[:=]?\s*(\d+)\]\s*$", re.IGNORECASE),
)


@dataclass
class DocMetadataContext:
    """文档级泛化金融元数据（由 `metadata_tag_node` 注入，附加到每个父块与子块）。"""

    doc_id: str
    source_file: str = ""
    doc_category: str = "financial_report"
    entity_type: str = "general"
    entity_code: str = ""
    entity_name: str = ""
    report_year: int = 0
    covered_years: List[int] = field(default_factory=list)

    def to_common_fields(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_category": self.doc_category or "financial_report",
            "entity_type": self.entity_type or "general",
            "entity_code": self.entity_code or "",
            "entity_name": self.entity_name or "",
            "report_year": int(self.report_year or 0),
            "covered_years": [int(y) for y in (self.covered_years or [])],
            "source_file": self.source_file or "",
        }


@dataclass
class TableBlock:
    """提取出的完整原子表格块（与 MongoDB `parent_docs` 中对应 `full_table` 一一对应）。"""

    parent_id: str
    raw_content: str
    table_format: str  # "html" | "markdown"
    section_title: str = ""
    page_num: int = 0
    plain_preview: str = ""


@dataclass
class SplitResult:
    """统一切分产物：父块/原表列表 + 正文子块列表 + 待摘要表格列表。"""

    parent_docs: List[Dict[str, Any]] = field(default_factory=list)
    child_chunks: List[Dict[str, Any]] = field(default_factory=list)
    table_blocks: List[TableBlock] = field(default_factory=list)


@dataclass
class _RawSegment:
    kind: str  # "text" | "html_table" | "md_table"
    content: str
    section_title: str
    top_section: str
    page_num: int


def _match_page_marker(line: str) -> Optional[int]:
    for pat in _PAGE_MARKER_PATTERNS:
        m = pat.match(line)
        if m:
            try:
                val = int(m.group(1))
                return val if val >= 0 else 0
            except ValueError:
                return None
    return None


def _is_md_table_row(line: str) -> bool:
    stripped = line.strip()
    if not stripped or "|" not in stripped:
        return False
    # 排除纯 HTML 注释或标题行
    if stripped.startswith("#") or stripped.startswith("<!--"):
        return False
    return True


def _is_md_table_start(lines: Sequence[str], idx: int) -> bool:
    """判断第 idx 行是否为标准 Markdown 表格表头（需紧邻合法分隔行）。"""
    if idx + 1 >= len(lines):
        return False
    header_line = lines[idx]
    sep_line = lines[idx + 1]
    if not _is_md_table_row(header_line):
        return False
    if not _MD_TABLE_SEP_RE.match(sep_line):
        return False
    # 表头列数至少 2 列（至少包含 1 个有效分隔管道符）
    header_cells = [c.strip() for c in header_line.strip().strip("|").split("|")]
    return len(header_cells) >= 2


def _extract_html_table_block(lines: Sequence[str], start_idx: int) -> Tuple[str, str, str, int]:
    """从包含 `<table` 的行开始提取完整 HTML 表格（支持嵌套与同行前后残余文本）。

    Returns:
        (prefix_text, full_table_html, suffix_text, next_line_idx)
    """
    first_line = lines[start_idx]
    open_match = _HTML_TABLE_OPEN_RE.search(first_line)
    assert open_match is not None
    prefix_text = first_line[: open_match.start()]
    remainder = first_line[open_match.start() :]

    collected: List[str] = []
    depth = 0
    idx = start_idx

    while idx < len(lines):
        segment = remainder if idx == start_idx else lines[idx]
        pos = 0
        found_end_pos: Optional[int] = None

        # 逐个扫描当前行内的 <table> 与 </table> 标签，准确维护嵌套深度
        token_re = re.compile(r"<table\b[^>]*>|</table\s*>", re.IGNORECASE)
        for m in token_re.finditer(segment):
            tag = m.group(0).lower()
            if tag.startswith("<table"):
                depth += 1
            else:
                depth -= 1
                if depth <= 0:
                    found_end_pos = m.end()
                    break
            pos = m.end()

        if found_end_pos is not None:
            collected.append(segment[:found_end_pos])
            suffix_text = segment[found_end_pos:]
            return prefix_text, "\n".join(collected).strip(), suffix_text, idx + 1

        collected.append(segment)
        idx += 1

    # 未找到闭合标签时兜底保留剩余内容，不丢失数据
    return prefix_text, "\n".join(collected).strip(), "", len(lines)


def _format_section_path(hierarchy: Sequence[str]) -> Tuple[str, str]:
    """将标题层级栈拼装为 `H1 > H2 > H3` 路径，同时返回一级归属章节。"""
    parts = [h for h in hierarchy[1:] if h]
    if not parts:
        return "", ""
    return " > ".join(parts), parts[0]


def _parse_markdown_segments(md_content: str) -> List[_RawSegment]:
    """扫描 Markdown 原文，将正文与完整表格（HTML / MD）按原顺序拆分为原始分段。"""
    normalized = md_content.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    segments: List[_RawSegment] = []
    text_buf: List[str] = []
    hierarchy = [""] * 7
    current_page = 0
    in_fence = False
    fence_char = ""

    def _flush_text() -> None:
        nonlocal text_buf
        raw = "\n".join(text_buf).strip()
        text_buf = []
        if not raw:
            return
        sec_path, top_sec = _format_section_path(hierarchy)
        segments.append(
            _RawSegment(
                kind="text",
                content=raw,
                section_title=sec_path,
                top_section=top_sec,
                page_num=current_page,
            )
        )

    i = 0
    total = len(lines)
    while i < total:
        line = lines[i]

        # 1. 代码块围栏状态切换（围栏内禁止识别标题或表格）
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
            elif marker[0] == fence_char:
                in_fence = False
                fence_char = ""
            text_buf.append(line)
            i += 1
            continue

        if in_fence:
            text_buf.append(line)
            i += 1
            continue

        # 2. 显式分页标记
        page_num = _match_page_marker(line)
        if page_num is not None:
            _flush_text()
            current_page = page_num
            i += 1
            continue

        # 3. Markdown 标题行
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            _flush_text()
            level = len(heading_match.group(1))
            title_text = heading_match.group(2).strip()
            hierarchy[level] = title_text
            for deeper in range(level + 1, 7):
                hierarchy[deeper] = ""
            text_buf.append(line)
            i += 1
            continue

        # 4. HTML <table ...>...</table> 块
        if _HTML_TABLE_OPEN_RE.search(line):
            prefix, table_html, suffix, next_i = _extract_html_table_block(lines, i)
            if prefix.strip():
                text_buf.append(prefix.rstrip())
            _flush_text()
            sec_path, top_sec = _format_section_path(hierarchy)
            segments.append(
                _RawSegment(
                    kind="html_table",
                    content=table_html,
                    section_title=sec_path,
                    top_section=top_sec,
                    page_num=current_page,
                )
            )
            # 同一行尾部若紧跟另一张 <table> 或正文，继续原地处理
            if suffix.strip():
                lines[next_i - 1] = suffix
                i = next_i - 1
            else:
                i = next_i
            continue

        # 5. 原生 Markdown 管道表格
        if _is_md_table_start(lines, i):
            _flush_text()
            table_lines = [lines[i], lines[i + 1]]
            j = i + 2
            while j < total:
                cand = lines[j]
                if (
                    not cand.strip()
                    or _FENCE_RE.match(cand)
                    or _HEADING_RE.match(cand)
                    or _HTML_TABLE_OPEN_RE.search(cand)
                    or _match_page_marker(cand) is not None
                    or not _is_md_table_row(cand)
                ):
                    break
                table_lines.append(cand)
                j += 1
            sec_path, top_sec = _format_section_path(hierarchy)
            segments.append(
                _RawSegment(
                    kind="md_table",
                    content="\n".join(table_lines).strip(),
                    section_title=sec_path,
                    top_section=top_sec,
                    page_num=current_page,
                )
            )
            i = j
            continue

        text_buf.append(line)
        i += 1

    _flush_text()
    return segments


def load_mineru_page_index(md_path: Path) -> List[Tuple[str, int]]:
    """尝试读取 MinerU 同目录生成的 `*_content_list.json`，构建 `(归一化片段, 1-based页码)` 索引。"""
    if not md_path or not md_path.exists():
        return []
    candidates = sorted(md_path.parent.glob("*_content_list.json"))
    if not candidates:
        return []

    entries: List[Tuple[str, int]] = []
    try:
        raw_items = json.loads(candidates[0].read_text(encoding="utf-8"))
        if not isinstance(raw_items, list):
            return []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            page_idx = item.get("page_idx")
            if page_idx is None:
                continue
            text = str(item.get("text") or item.get("table_body") or "").strip()
            compact = re.sub(r"\s+", "", text)
            if len(compact) >= 8:
                entries.append((compact[:80], int(page_idx) + 1))
    except Exception as e:
        logger.debug("读取 MinerU content_list.json 失败，忽略页码补充: %s", e)
    return entries


def _resolve_page_from_mineru_index(content: str, mineru_index: Sequence[Tuple[str, int]]) -> int:
    if not mineru_index or not content:
        return 0
    compact = re.sub(r"\s+", "", content)
    if len(compact) < 8:
        return 0
    probe = compact[:40]
    for snippet, page_num in mineru_index:
        if probe in snippet or snippet[:30] in compact:
            return page_num
    return 0


def extract_table_plain_preview(table_content: str, table_format: str, max_rows: int = 8) -> str:
    """将 HTML 或 Markdown 表格提取为紧凑可读纯文本预览（供 LLM 摘要兜底或调试）。"""
    rows_text: List[str] = []
    if table_format == "html":
        soup = BeautifulSoup(table_content, "lxml")
        for tr in soup.find_all("tr")[:max_rows]:
            cells = [re.sub(r"\s+", " ", cell.get_text(" ", strip=True)) for cell in tr.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if cells:
                rows_text.append(" | ".join(cells))
    else:
        for line in table_content.splitlines():
            if _MD_TABLE_SEP_RE.match(line):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|") if c.strip()]
            if cells:
                rows_text.append(" | ".join(cells))
            if len(rows_text) >= max_rows:
                break
    return "；".join(rows_text)


def build_fallback_table_summary(
    table_block: TableBlock,
    metadata: DocMetadataContext,
    max_chars: int = MAX_CHILD_CONTENT_CHARS,
) -> str:
    """当 LLM 不可用或调用失败时，构造确定性的高信息密度表格检索摘要。"""
    header_parts = []
    if metadata.entity_name:
        header_parts.append(metadata.entity_name)
    if metadata.report_year and metadata.report_year > 0:
        header_parts.append(f"{metadata.report_year}年")
    if table_block.section_title:
        header_parts.append(f"【{table_block.section_title}】")
    prefix = " ".join(header_parts).strip()
    if prefix:
        prefix = f"{prefix} 财务/业务表格摘要："
    else:
        prefix = "文档表格摘要："

    preview = table_block.plain_preview or extract_table_plain_preview(
        table_block.raw_content,
        table_block.table_format,
    )
    summary = f"{prefix}{preview}".strip()
    return _enforce_child_max_length(summary, max_chars=min(max_chars, 1200))


def _enforce_child_max_length(text: str, max_chars: int = MAX_CHILD_CONTENT_CHARS) -> str:
    """严格保证单条子块字符数 <= max_chars（防止 Milvus VARCHAR 超限）。"""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip()


def build_table_summary_chunk(
    table_block: TableBlock,
    summary_text: str,
    metadata: DocMetadataContext,
    chunk_index: int,
    max_child_chars: int = MAX_CHILD_CONTENT_CHARS,
) -> Dict[str, Any]:
    """将表格检索摘要组装为符合 Milvus `fin_chunks_v1` 契约的子块字典。"""
    final_summary = _enforce_child_max_length(
        summary_text or build_fallback_table_summary(table_block, metadata, max_chars=max_child_chars),
        max_chars=max_child_chars,
    )
    common = metadata.to_common_fields()
    return {
        **common,
        "chunk_id": f"{metadata.doc_id}_ts_{chunk_index:05d}",
        "parent_id": table_block.parent_id,
        "chunk_type": "table_summary",
        "page_num": int(table_block.page_num or 0),
        "section_title": table_block.section_title,
        "content": final_summary,
    }


def _pack_text_parent_blocks(
    raw_segments: Sequence[_RawSegment],
    parent_min_chars: int,
    parent_max_chars: int,
) -> List[Tuple[str, _RawSegment]]:
    """将连续的正文分段按目标大小（1200~2000 字）进行短合并与长切分，绝不跨越表格。"""
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=parent_max_chars,
        chunk_overlap=0,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )

    packed: List[Tuple[str, _RawSegment]] = []
    buf_texts: List[str] = []
    buf_meta: Optional[_RawSegment] = None
    buf_len = 0

    def _flush_buf() -> None:
        nonlocal buf_texts, buf_meta, buf_len
        if not buf_texts or buf_meta is None:
            buf_texts = []
            buf_meta = None
            buf_len = 0
            return
        merged = "\n\n".join(buf_texts).strip()
        if merged:
            packed.append(
                (
                    "text_parent",
                    _RawSegment(
                        kind="text",
                        content=merged,
                        section_title=buf_meta.section_title,
                        top_section=buf_meta.top_section,
                        page_num=buf_meta.page_num,
                    ),
                )
            )
        buf_texts = []
        buf_meta = None
        buf_len = 0

    for seg in raw_segments:
        if seg.kind in ("html_table", "md_table"):
            _flush_buf()
            packed.append(("full_table", seg))
            continue

        # 超长正文先拆分成不超过 parent_max_chars 的父块
        pieces = (
            parent_splitter.split_text(seg.content)
            if len(seg.content) > parent_max_chars
            else [seg.content]
        )

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue

            # 若与当前缓存属于不同顶级章节，或拼接后超上限，则先落盘当前父块
            same_top = buf_meta is not None and (
                buf_meta.top_section == seg.top_section or not buf_meta.top_section or not seg.top_section
            )
            can_merge = (
                buf_meta is not None
                and same_top
                and buf_len < parent_min_chars
                and (buf_len + 2 + len(piece) <= parent_max_chars)
            )
            if can_merge:
                buf_texts.append(piece)
                buf_len += 2 + len(piece)
                # 若缓冲原先无章节名，补充最新章节名
                if not buf_meta.section_title and seg.section_title:
                    buf_meta = _RawSegment(
                        kind="text",
                        content="",
                        section_title=seg.section_title,
                        top_section=seg.top_section,
                        page_num=buf_meta.page_num or seg.page_num,
                    )
            else:
                _flush_buf()
                buf_texts = [piece]
                buf_meta = seg
                buf_len = len(piece)

    _flush_buf()
    return packed


def split_document(
    md_content: str,
    metadata: DocMetadataContext,
    *,
    parent_min_chars: int = DEFAULT_PARENT_MIN_CHARS,
    parent_max_chars: int = DEFAULT_PARENT_MAX_CHARS,
    child_chunk_size: int = DEFAULT_CHILD_CHUNK_SIZE,
    child_chunk_overlap: int = DEFAULT_CHILD_CHUNK_OVERLAP,
    max_child_chars: int = MAX_CHILD_CONTENT_CHARS,
    mineru_md_path: Optional[Path] = None,
    include_fallback_table_chunks: bool = False,
) -> SplitResult:
    """对非结构化 Markdown 文档执行统一切分（表格不切断 + 父子切分）。

    Args:
        md_content: 待切分 Markdown 全文。
        metadata: 文档级泛化金融元数据。
        parent_min_chars: 正文父块合并最小目标字数（默认 1200）。
        parent_max_chars: 正文父块最大字数（默认 2000）。
        child_chunk_size: 正文子块目标字数（默认 450）。
        child_chunk_overlap: 正文子块重叠字数（默认 80）。
        max_child_chars: 单条子块硬上限（默认 4000）。
        mineru_md_path: 可选，若同目录存在 MinerU `*_content_list.json` 则自动补充页码。
        include_fallback_table_chunks: 若为 True，直接为每张表格生成确定性兜底摘要子块加入 `child_chunks`；
            节点中需要用 LLM 摘要时应保持 False，由调用方遍历 `result.table_blocks` 生成后再追加。

    Returns:
        SplitResult(parent_docs, child_chunks, table_blocks)
    """
    if not md_content or not md_content.strip():
        raise DocumentSplitError("待切分 Markdown 内容为空", node_name="doc_splitter")
    if not metadata.doc_id or not metadata.doc_id.strip():
        raise DocumentSplitError("文档切分缺少必需的 doc_id", node_name="doc_splitter")
    if parent_max_chars < parent_min_chars or parent_min_chars <= 0:
        raise DocumentSplitError("父块长度参数不合法", node_name="doc_splitter")
    if child_chunk_size <= 0 or child_chunk_overlap < 0 or child_chunk_overlap >= child_chunk_size:
        raise DocumentSplitError("子块切分长度或重叠参数不合法", node_name="doc_splitter")

    raw_segments = _parse_markdown_segments(md_content)
    if not raw_segments:
        raise DocumentSplitError("文档解析后无有效内容段落", node_name="doc_splitter")

    mineru_index = load_mineru_page_index(mineru_md_path) if mineru_md_path else []
    packed_blocks = _pack_text_parent_blocks(
        raw_segments,
        parent_min_chars=parent_min_chars,
        parent_max_chars=parent_max_chars,
    )

    effective_child_size = min(child_chunk_size, max_child_chars)
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=effective_child_size,
        chunk_overlap=min(child_chunk_overlap, max(0, effective_child_size - 1)),
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )

    common = metadata.to_common_fields()
    parent_docs: List[Dict[str, Any]] = []
    child_chunks: List[Dict[str, Any]] = []
    table_blocks: List[TableBlock] = []

    text_parent_seq = 0
    table_parent_seq = 0
    child_seq = 0

    for block_type, seg in packed_blocks:
        page_num = seg.page_num or _resolve_page_from_mineru_index(seg.content, mineru_index)

        if block_type == "full_table":
            table_parent_seq += 1
            parent_id = f"{metadata.doc_id}_t_{table_parent_seq:05d}"
            table_fmt = "html" if seg.kind == "html_table" else "markdown"

            parent_docs.append(
                {
                    **common,
                    "parent_id": parent_id,
                    "block_type": "full_table",
                    "section_title": seg.section_title,
                    "page_num": int(page_num or 0),
                    # 铁律：表格原样完整存储，绝不切断或截断
                    "content": seg.content,
                }
            )
            tb = TableBlock(
                parent_id=parent_id,
                raw_content=seg.content,
                table_format=table_fmt,
                section_title=seg.section_title,
                page_num=int(page_num or 0),
                plain_preview=extract_table_plain_preview(seg.content, table_fmt),
            )
            table_blocks.append(tb)

            if include_fallback_table_chunks:
                child_chunks.append(
                    build_table_summary_chunk(
                        tb,
                        build_fallback_table_summary(tb, metadata, max_chars=max_child_chars),
                        metadata=metadata,
                        chunk_index=table_parent_seq,
                        max_child_chars=max_child_chars,
                    )
                )
            continue

        # 正文父块 -> 切分子块
        text_parent_seq += 1
        parent_id = f"{metadata.doc_id}_p_{text_parent_seq:05d}"
        parent_docs.append(
            {
                **common,
                "parent_id": parent_id,
                "block_type": "text_parent",
                "section_title": seg.section_title,
                "page_num": int(page_num or 0),
                "content": seg.content,
            }
        )

        sub_texts = child_splitter.split_text(seg.content)
        for sub in sub_texts:
            cleaned_sub = _enforce_child_max_length(sub, max_chars=max_child_chars)
            if not cleaned_sub:
                continue
            child_seq += 1
            child_chunks.append(
                {
                    **common,
                    "chunk_id": f"{metadata.doc_id}_c_{child_seq:05d}",
                    "parent_id": parent_id,
                    "chunk_type": "text",
                    "page_num": int(page_num or 0),
                    "section_title": seg.section_title,
                    "content": cleaned_sub,
                }
            )

    logger.info(
        "文档统一切分完成 (doc_id=%s): 父块=%d (正文=%d, 完整表格=%d), 子块=%d",
        metadata.doc_id,
        len(parent_docs),
        text_parent_seq,
        table_parent_seq,
        len(child_chunks),
    )
    return SplitResult(
        parent_docs=parent_docs,
        child_chunks=child_chunks,
        table_blocks=table_blocks,
    )
