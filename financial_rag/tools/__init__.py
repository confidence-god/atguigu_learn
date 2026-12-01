"""Financial RAG 纯逻辑与安全工具包（M1 统一导出）。"""

from financial_rag.tools.calc_tools import (
    CALC_TOOLS,
    calc_expression,
    calc_qoq_growth,
    calc_ratio,
    calc_yoy_growth,
    compute_growth_rate,
    compute_ratio,
    convert_currency_unit,
    evaluate_expression,
    unit_convert,
)
from financial_rag.tools.context_assembler import (
    AssembledContext,
    AtomicEvidenceBlock,
    assemble_evidence_context,
    format_sql_result_as_markdown,
)
from financial_rag.tools.doc_splitter import (
    DocMetadataContext,
    SplitResult,
    TableBlock,
    build_fallback_table_summary,
    build_table_summary_chunk,
    extract_table_plain_preview,
    load_mineru_page_index,
    split_document,
)
from financial_rag.tools.excel_cleaner import (
    CleanedMetricsResult,
    clean_financial_dataframe,
    clean_financial_file,
    normalize_amount_to_yi,
    normalize_report_period,
    parse_numeric_value,
)
from financial_rag.tools.sql_guard import (
    SqlAuditResult,
    audit_sql,
    validate_and_sanitize_sql,
)

__all__ = [
    # T-04 excel_cleaner
    "CleanedMetricsResult",
    "clean_financial_dataframe",
    "clean_financial_file",
    "normalize_amount_to_yi",
    "normalize_report_period",
    "parse_numeric_value",
    # T-05 sql_guard
    "SqlAuditResult",
    "audit_sql",
    "validate_and_sanitize_sql",
    # T-06 calc_tools
    "CALC_TOOLS",
    "calc_expression",
    "calc_yoy_growth",
    "calc_qoq_growth",
    "calc_ratio",
    "unit_convert",
    "evaluate_expression",
    "compute_growth_rate",
    "compute_ratio",
    "convert_currency_unit",
    # T-07 context_assembler
    "AtomicEvidenceBlock",
    "AssembledContext",
    "assemble_evidence_context",
    "format_sql_result_as_markdown",
    # T-08 doc_splitter
    "DocMetadataContext",
    "SplitResult",
    "TableBlock",
    "build_fallback_table_summary",
    "build_table_summary_chunk",
    "extract_table_plain_preview",
    "load_mineru_page_index",
    "split_document",
]
