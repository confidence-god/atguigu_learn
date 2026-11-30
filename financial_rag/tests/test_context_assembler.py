"""T-07 单元测试：原子块上下文拼装器 + 统一 Prompt 与 Pydantic 输出模型。"""

from decimal import Decimal
import re
import pytest
from pydantic import ValidationError

from financial_rag.prompt import (
    ANSWER_GENERATION_SYSTEM_PROMPT,
    COMPLIANCE_DISCLAIMER,
    QUERY_ANALYZE_SYSTEM_PROMPT,
    DocMetadataOutput,
    QueryAnalysisOutput,
    build_answer_user_prompt,
    build_compliance_reject_message,
)
from financial_rag.tools.context_assembler import (
    assemble_evidence_context,
    format_sql_result_as_markdown,
)


class TestAtomicContextAssembler:
    def test_empty_inputs_return_no_valid_evidence(self) -> None:
        assembled = assemble_evidence_context(rag_parent_blocks=[], sql_result_rows=[])
        assert assembled.has_valid_evidence is False
        assert assembled.evidence_blocks == []
        assert assembled.citations == []
        assert assembled.context_xml == ""

    def test_priority_order_and_citation_id_one_to_one_mapping(self) -> None:
        sql_rows = [
            {
                "stock_code": "600176.SH",
                "company_name": "中国巨石",
                "report_period": "2025-12-31",
                "revenue": Decimal("158.5600"),
                "roe": Decimal("11.5000"),
            }
        ]
        rag_blocks = [
            {
                "parent_id": "p_text_1",
                "block_type": "text_parent",
                "score": 0.95,
                "source_file": "中国巨石2025年年度报告.pdf",
                "entity_name": "中国巨石",
                "report_year": 2025,
                "page_num": 5,
                "section_title": "经营情况讨论与分析",
                "content": "报告期内公司玻纤产品销量稳步增长。",
            },
            {
                "parent_id": "p_chart_1",
                "block_type": "chart_detail",
                "score": 0.80,
                "source_file": "中国巨石2025年年度报告.pdf",
                "entity_name": "中国巨石",
                "report_year": 2025,
                "page_num": 8,
                "section_title": "营收趋势图",
                "content": "2023-2025 年营业收入分别为 148 亿元、152 亿元、158.56 亿元。",
            },
            {
                "parent_id": "p_table_1",
                "block_type": "full_table",
                "score": 0.72,
                "source_file": "中国巨石2025年年度报告.pdf",
                "entity_name": "中国巨石",
                "report_year": 2025,
                "page_num": 12,
                "section_title": "主要会计数据和财务指标",
                "content": "| 指标 | 2025年 | 2024年 |\n| --- | --- | --- |\n| 营业收入(元) | 15,856,000,000 | 15,200,000,000 |",
            },
        ]

        assembled = assemble_evidence_context(
            rag_parent_blocks=rag_blocks,
            sql_result_rows=sql_rows,
            sql_columns=["stock_code", "company_name", "report_period", "revenue", "roe"],
        )

        assert assembled.has_valid_evidence is True
        # 优先级严格按：sql_table(100) > full_table(80) > chart_detail(70) > text_parent(60)
        assert [b.block_type for b in assembled.evidence_blocks] == [
            "sql_table",
            "full_table",
            "chart_detail",
            "text_parent",
        ]
        assert [b.citation_id for b in assembled.evidence_blocks] == ["SQL1", "来源1", "来源2", "来源3"]
        assert [c["citation_id"] for c in assembled.citations] == ["SQL1", "来源1", "来源2", "来源3"]

        # 校验 XML 中的 <evidence id="..."> 与 citations 严格一一对应
        xml_ids = re.findall(r'<evidence id="([^"]+)"', assembled.context_xml)
        assert xml_ids == [c["citation_id"] for c in assembled.citations]
        assert "158.56" in assembled.context_xml
        assert "P.12" in assembled.citations[1]["label"]

    def test_oversized_financial_table_is_never_truncated_and_uses_hard_cap_fallback(self) -> None:
        # 构造一张 15500 字的完整财务大表（超过默认 14000 预算，但低于 18000 硬上限）
        table_header = "<table><tr><th>科目</th><th>2025年</th></tr>"
        table_footer = "</table><!--END_MARKER-->"
        row_chunk = "<tr><td>营业收入附注项目明细</td><td>15,856,000,000.00</td></tr>"
        repeat_count = 15500 // len(row_chunk)
        big_table = table_header + (row_chunk * repeat_count) + table_footer
        assert 14000 < len(big_table) < 18000

        small_text = {
            "parent_id": "p_small",
            "block_type": "text_parent",
            "score": 0.90,
            "source_file": "report.pdf",
            "content": "这是一段 500 字以内的简短经营分析补充说明。",
        }

        assembled = assemble_evidence_context(
            rag_parent_blocks=[
                {
                    "parent_id": "p_big_table",
                    "block_type": "full_table",
                    "score": 0.88,
                    "source_file": "中国巨石2025年年度报告.pdf",
                    "page_num": 45,
                    "content": big_table,
                },
                small_text,
            ],
            max_context_chars=14000,
            hard_max_chars=18000,
        )

        # 大表作为唯一核心表保底整块入选，且绝不被截断（尾部标记必须完好保留）
        assert len(assembled.evidence_blocks) == 1
        assert assembled.evidence_blocks[0].block_type == "full_table"
        assert assembled.evidence_blocks[0].content == big_table
        assert assembled.evidence_blocks[0].content.endswith("</table><!--END_MARKER-->")
        # 预算已被占满，后续小块被整块跳过
        assert assembled.dropped_count == 1

    def test_budget_eviction_skips_oversized_block_and_accepts_smaller_subsequent_blocks(self) -> None:
        # 第一张小表（200 字）已入选，第二张大表（5000 字）超预算且同类表已入选 -> 必须整块跳过；
        # 后续较小的正文块（300 字）应继续被纳入预算，且任何块都不被截断。
        t1 = "表1完整内容_" + ("A" * 200)
        t2_too_big = "表2超大内容_" + ("B" * 5000)
        p_small = "正文小块_" + ("C" * 300)

        assembled = assemble_evidence_context(
            rag_parent_blocks=[
                {"parent_id": "t1", "block_type": "full_table", "score": 0.95, "content": t1},
                {"parent_id": "t2", "block_type": "full_table", "score": 0.85, "content": t2_too_big},
                {"parent_id": "p1", "block_type": "text_parent", "score": 0.80, "content": p_small},
            ],
            max_context_chars=1000,
            hard_max_chars=1500,
        )

        assert [b.parent_id for b in assembled.evidence_blocks] == ["t1", "p1"]
        assert assembled.dropped_count == 1
        assert assembled.evidence_blocks[0].content == t1
        assert assembled.evidence_blocks[1].content == p_small

    def test_sql_markdown_display_cap_notes_total_rows(self) -> None:
        rows = [{"stock_code": f"600{i:03d}.SH", "roe": Decimal("10.5000")} for i in range(60)]
        md = format_sql_result_as_markdown(rows, max_display_rows=50)
        assert "共返回 60 行记录" in md
        assert "前 50 行" in md


class TestPromptsAndPydanticSchemas:
    def test_query_analysis_output_supports_all_five_routes(self) -> None:
        for route in ("rag_only", "sql_only", "hybrid", "clarify", "reject"):
            out = QueryAnalysisOutput(
                route_type=route,
                rewritten_query="中国巨石 2025 年营业收入是多少？",
                entity_codes=["600176.SH", "600176.SH"],
                years=[2025, 2024, 2025],
                doc_categories=["financial_report", "unknown_cat"],
            )
            assert out.route_type == route
            assert out.entity_codes == ["600176.SH"]
            assert out.years == [2024, 2025]
            assert out.doc_categories == ["financial_report"]
            if route == "clarify":
                assert out.clarify_question != ""
            if route == "reject":
                assert out.reject_reason != ""

        with pytest.raises(ValidationError):
            QueryAnalysisOutput(route_type="invalid_route", rewritten_query="test")

    def test_doc_metadata_output_ensures_report_year_in_covered_years(self) -> None:
        meta = DocMetadataOutput(
            doc_category="financial_report",
            entity_type="company",
            entity_code=" 600176.SH ",
            entity_name=" 中国巨石 ",
            report_year=2025,
            covered_years=[2024, 2023],
        )
        assert meta.entity_code == "600176.SH"
        assert meta.entity_name == "中国巨石"
        assert meta.covered_years == [2023, 2024, 2025]

    def test_answer_and_query_prompts_contain_mandatory_financial_rules(self) -> None:
        # 校验 DESIGN §6.2 全部口径冲突与合规底线规范已写入 System Prompt
        for keyword in [
            "合并报表",
            "归母净利润",
            "本报告期",
            "追溯调整",
            "以官方披露 PDF 公告原文为准",
            "unit_convert",
            COMPLIANCE_DISCLAIMER,
        ]:
            assert keyword in ANSWER_GENERATION_SYSTEM_PROMPT

        # 校验 5 态路由关键字均在 query_analyze 提示词中
        for route in ("reject", "clarify", "sql_only", "rag_only", "hybrid"):
            assert route in QUERY_ANALYZE_SYSTEM_PROMPT

        user_prompt = build_answer_user_prompt("它去年营收多少", "中国巨石2025年营收多少", "<evidence id=\"来源1\">...</evidence>")
        assert "中国巨石2025年营收多少" in user_prompt
        reject_msg = build_compliance_reject_message("涉及具体股票买卖点推荐")
        assert "涉及具体股票买卖点推荐" in reject_msg
        assert COMPLIANCE_DISCLAIMER in reject_msg
