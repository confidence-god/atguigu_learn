"""Excel / CSV 结构化财务指标入库节点与 FAQ 表格转 Markdown 节点（T-10）。

包含两个全异步节点（严格遵循 AGENTS.md 红线 #1、#2、#7）：
1. `ExcelSqlLoaderNode` (`excel_sql_loader`):
   - 调用 `tools/excel_cleaner.py` 自动识别编码、映射核心列、金额强制换算为亿元、报告期归一化为 `YYYY-MM-DD`；
   - 经 `asyncio.to_thread` 批量 UPSERT 入 `fin_data.company_financial_metrics`，
     同步反哺 `fin_meta.company_master`、`fin_meta.table_catalog`（含单位说明与最新样例行）与 `fin_meta.doc_registry`。
2. `ExcelToFaqMdNode` (`excel_to_faq_md`):
   - 将上传时指定为 `faq` 分类的 Excel/CSV 转换为标准 Q-A Markdown 落盘至 `work_dir`，
     产出 `md_file_path` / `enriched_md_path` 汇入 `metadata_tag_node`。
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from financial_rag.core.exceptions import ExcelParsingError, FileProcessingError, StateFieldError
from financial_rag.processor.base_node import BaseNode
from financial_rag.processor.import_process.state import ImportGraphState, cleanup_work_dir
from financial_rag.storage.pg_repository import DEFAULT_METRICS_TABLE, PGRepository
from financial_rag.tools.excel_cleaner import clean_financial_file, read_tabular_file

METRICS_TABLE_COLUMNS_SCHEMA: List[Dict[str, str]] = [
    {"name": "stock_code", "type": "VARCHAR(32)", "desc": "股票代码（主键之一，如 600176.SH）"},
    {"name": "company_name", "type": "VARCHAR(128)", "desc": "上市公司简称（如 中国巨石）"},
    {"name": "report_period", "type": "VARCHAR(16)", "desc": "报告期（主键之一，强制归一化 YYYY-MM-DD，如 2025-12-31）"},
    {"name": "report_year", "type": "SMALLINT", "desc": "报告年份（4位整数，如 2025）"},
    {"name": "revenue", "type": "NUMERIC(20,4)", "desc": "营业总收入（已强制统一换算为：亿元）"},
    {"name": "revenue_yoy", "type": "NUMERIC(10,4)", "desc": "营业收入同比增长率（百分比数值，不含%，如 15.23 表示 15.23%）"},
    {"name": "net_profit", "type": "NUMERIC(20,4)", "desc": "净利润/归母净利润（已强制统一换算为：亿元）"},
    {"name": "net_profit_yoy", "type": "NUMERIC(10,4)", "desc": "净利润同比增长率（百分比数值，不含%）"},
    {"name": "roe", "type": "NUMERIC(10,4)", "desc": "净资产收益率 ROE（百分比数值，不含%）"},
    {"name": "pe_ratio", "type": "NUMERIC(12,4)", "desc": "市盈率 PE（倍）"},
    {"name": "industry", "type": "VARCHAR(128)", "desc": "所属行业"},
    {"name": "source_unit", "type": "VARCHAR(32)", "desc": "原文件金额单位（仅审计留痕，库内 revenue/net_profit 已统一为亿元）"},
    {"name": "extra_metrics", "type": "JSONB", "desc": "未映射扩展指标 JSON 对象"},
]

METRICS_TABLE_SUMMARY = (
    "V1 上市公司核心财务指标固定表（多公司横向筛选、排名与聚合统计）。"
    "口径铁律：revenue（营业总收入）与 net_profit（净利润）已全部统一换算为【亿元】；"
    "revenue_yoy、net_profit_yoy、roe 为【百分比数值（不含%，例如 > 20 表示同比增长超过 20%）】；"
    "report_period 统一归一化为【YYYY-MM-DD】（年报为 YYYY-12-31、三季报为 YYYY-09-30、中报为 YYYY-06-30、一季报为 YYYY-03-31）。"
)

_FAQ_QUESTION_ALIASES = (
    "问题",
    "常见问题",
    "提问",
    "问",
    "客户问题",
    "用户问题",
    "标题",
    "question",
    "q",
    "title",
    "faq_question",
)
_FAQ_ANSWER_ALIASES = (
    "答案",
    "回答",
    "标准答案",
    "解答",
    "答",
    "回复",
    "答复",
    "内容",
    "answer",
    "a",
    "reply",
    "response",
    "content",
    "faq_answer",
)
_FAQ_CATEGORY_ALIASES = ("分类", "类别", "业务分类", "模块", "主题", "category", "topic", "type")
_FAQ_NOTE_ALIASES = ("备注", "说明", "来源", "适用范围", "note", "remark", "source")


def _match_faq_column(columns: List[str], aliases: Tuple[str, ...]) -> Optional[str]:
    norm_aliases = {a.lower() for a in aliases}
    for col in columns:
        cleaned = re.sub(r"[\s_\-]+", "", str(col).strip()).lower()
        if cleaned in norm_aliases:
            return col
    # 二次宽松包含匹配
    for col in columns:
        cleaned = str(col).strip().lower()
        if any(alias in cleaned for alias in norm_aliases if len(alias) >= 2):
            return col
    return None


class ExcelSqlLoaderNode(BaseNode):
    """结构化财务指标 Excel/CSV 清洗与 PostgreSQL 幂等入库节点。"""

    name: str = "excel_sql_loader"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        pg_repo: Optional[PGRepository] = None,
    ) -> None:
        super().__init__(config=config)
        self._pg_repo = pg_repo

    def _get_pg_repo(self) -> PGRepository:
        return self._pg_repo if self._pg_repo is not None else PGRepository()

    async def process(self, state: ImportGraphState) -> Dict[str, Any]:
        raw_file_path = str(state.get("raw_file_path") or "").strip()
        doc_id = str(state.get("doc_id") or "").strip()
        if not raw_file_path:
            raise StateFieldError(self.name, "raw_file_path", expected_type=str)
        if not doc_id:
            raise StateFieldError(self.name, "doc_id", expected_type=str)

        path = Path(raw_file_path)
        if not path.exists():
            raise FileProcessingError(f"表格文件不存在: {path}", node_name=self.name)

        file_name = str(state.get("file_name") or path.name)
        work_dir = str(state.get("work_dir") or "")
        pg_repo = self._get_pg_repo()
        succeeded = False

        try:
            # 1. 编码识别 + 字段映射 + 金额统一亿元 + 报告期 YYYY-MM-DD 归一化
            cleaned = await asyncio.to_thread(clean_financial_file, path, doc_id=doc_id)
            if not cleaned.rows:
                raise ExcelParsingError(
                    f"文件 {file_name} 清洗后未得到有效财务指标行（跳过 {cleaned.skipped_rows} 行）",
                    node_name=self.name,
                )

            # 2. 幂等 UPSERT 写入 fin_data.company_financial_metrics
            upserted_rows = await asyncio.to_thread(pg_repo.upsert_financial_metrics, cleaned.rows)

            # 3. 同步反哺 fin_meta.company_master
            if cleaned.companies:
                await asyncio.to_thread(pg_repo.upsert_companies, cleaned.companies)

            # 4. 刷新 fin_meta.table_catalog（总行数、覆盖年份、最新 3 行样例与口径说明）
            try:
                total_rows = await asyncio.to_thread(pg_repo.count_financial_metrics)
            except Exception:
                total_rows = upserted_rows

            try:
                sample_rows = await asyncio.to_thread(pg_repo.get_sample_financial_metrics, 3)
            except Exception:
                sample_rows = []
            if not sample_rows:
                sample_rows = cleaned.rows[:3]

            report_year = max(cleaned.covered_years) if cleaned.covered_years else 0
            entity_name = (
                cleaned.companies[0]["short_name"]
                if len(cleaned.companies) == 1
                else f"多公司核心财务指标表({len(cleaned.companies)}家)"
            )
            entity_code = cleaned.companies[0]["company_code"] if len(cleaned.companies) == 1 else ""

            await asyncio.to_thread(
                pg_repo.upsert_table_catalog,
                {
                    "table_name": DEFAULT_METRICS_TABLE,
                    "doc_id": doc_id,
                    "source_file": file_name,
                    "sheet_name": "Sheet1",
                    "company_code": entity_code,
                    "company_name": entity_name,
                    "covered_years": cleaned.covered_years,
                    "currency_unit": "亿元",
                    "table_summary": METRICS_TABLE_SUMMARY,
                    "columns_schema": METRICS_TABLE_COLUMNS_SCHEMA,
                    "sample_rows": sample_rows,
                    "row_count": total_rows or upserted_rows,
                },
            )

            # 5. 更新 fin_meta.doc_registry 为 completed
            await asyncio.to_thread(
                pg_repo.update_doc_status,
                doc_id,
                "completed",
                chunk_count=upserted_rows,
                parent_count=0,
                error_message="",
                doc_category="financial_report",
                entity_type="company",
                entity_code=entity_code,
                entity_name=entity_name,
                report_year=report_year,
                covered_years=cleaned.covered_years,
            )

            succeeded = True
            self.logger.info(
                "财务指标表入库完成: doc_id=%s, rows=%d, companies=%d, years=%s",
                doc_id,
                upserted_rows,
                len(cleaned.companies),
                cleaned.covered_years,
            )
            return {
                "doc_category": "financial_report",
                "entity_type": "company",
                "entity_code": entity_code,
                "entity_name": entity_name,
                "report_year": report_year,
                "covered_years": list(cleaned.covered_years),
                "sql_rows_upserted": upserted_rows,
                "status": "completed",
            }
        except Exception as e:
            try:
                await asyncio.to_thread(
                    pg_repo.update_doc_status,
                    doc_id,
                    "failed",
                    error_message=str(e),
                )
            except Exception:
                pass
            raise
        finally:
            if succeeded and work_dir:
                await asyncio.to_thread(cleanup_work_dir, work_dir)


class ExcelToFaqMdNode(BaseNode):
    """FAQ 类 Excel / CSV 转标准化 Q-A Markdown 节点（汇入非结构化元数据抽取与切分链路）。"""

    name: str = "excel_to_faq_md"

    async def process(self, state: ImportGraphState) -> Dict[str, Any]:
        raw_file_path = str(state.get("raw_file_path") or "").strip()
        if not raw_file_path:
            raise StateFieldError(self.name, "raw_file_path", expected_type=str)

        path = Path(raw_file_path)
        if not path.exists():
            raise FileProcessingError(f"FAQ 表格文件不存在: {path}", node_name=self.name)

        df, encoding = await asyncio.to_thread(read_tabular_file, path)
        if df is None or df.empty:
            raise ExcelParsingError(f"FAQ 表格为空: {path.name}", node_name=self.name)

        cols = [str(c) for c in df.columns]
        q_col = _match_faq_column(cols, _FAQ_QUESTION_ALIASES)
        a_col = _match_faq_column(cols, _FAQ_ANSWER_ALIASES)
        cat_col = _match_faq_column(cols, _FAQ_CATEGORY_ALIASES)
        note_col = _match_faq_column(cols, _FAQ_NOTE_ALIASES)

        if (q_col is None or a_col is None) and len(cols) >= 2:
            self.logger.warning(
                "未精确匹配 FAQ 问题/答案列名 (%s)，降级使用前两列 [%s, %s]",
                cols,
                cols[0],
                cols[1],
            )
            q_col = q_col or cols[0]
            a_col = a_col or (cols[1] if cols[1] != q_col else cols[0])

        if not q_col or not a_col or q_col == a_col:
            raise ExcelParsingError(
                f"无法识别 FAQ 表格的问题列与答案列，当前表头: {cols}",
                node_name=self.name,
            )

        file_name = str(state.get("file_name") or path.name)
        title = Path(file_name).stem
        md_lines: List[str] = [f"# {title}（常见问题汇总）", ""]

        qa_count = 0
        for _, row in df.iterrows():
            q_text = str(row[q_col] or "").strip()
            a_text = str(row[a_col] or "").strip()
            if not q_text or not a_text:
                continue
            qa_count += 1
            md_lines.append(f"## Q{qa_count}: {q_text}")
            if cat_col:
                cat_val = str(row[cat_col] or "").strip()
                if cat_val:
                    md_lines.append(f"**业务分类**：{cat_val}")
            md_lines.append(f"**标准解答**：{a_text}")
            if note_col:
                note_val = str(row[note_col] or "").strip()
                if note_val:
                    md_lines.append(f"**备注**：{note_val}")
            md_lines.append("")

        if qa_count == 0:
            raise ExcelParsingError(f"FAQ 表格中未提取到有效 Q-A 记录: {file_name}", node_name=self.name)

        work_dir = Path(str(state.get("work_dir") or path.parent))
        work_dir.mkdir(parents=True, exist_ok=True)
        faq_md_path = work_dir / f"{title}_faq.md"
        await asyncio.to_thread(faq_md_path.write_text, "\n".join(md_lines), encoding="utf-8")

        self.logger.info(
            "FAQ 表格转 Markdown 完成: file=%s, encoding=%s, qa_count=%d, out=%s",
            file_name,
            encoding,
            qa_count,
            faq_md_path,
        )
        return {
            "md_file_path": str(faq_md_path),
            "enriched_md_path": str(faq_md_path),
            "doc_category": "faq",
            "entity_type": "general",
        }
