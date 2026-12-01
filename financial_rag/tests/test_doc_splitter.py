"""T-08 单元测试：文档统一切分器（表格不切断 + 父子切分 + 页码/章节提取）。"""

import json
from pathlib import Path
import pytest

from financial_rag.core.exceptions import DocumentSplitError
from financial_rag.tools.doc_splitter import (
    DocMetadataContext,
    MAX_CHILD_CONTENT_CHARS,
    build_fallback_table_summary,
    build_table_summary_chunk,
    split_document,
)


def _sample_metadata() -> DocMetadataContext:
    return DocMetadataContext(
        doc_id="doc_test_001",
        source_file="中国巨石2025年年度报告.pdf",
        doc_category="financial_report",
        entity_type="company",
        entity_code="600176.SH",
        entity_name="中国巨石",
        report_year=2025,
        covered_years=[2023, 2024, 2025],
    )


class TestTablePreservation:
    def test_large_html_table_with_attributes_is_preserved_intact(self) -> None:
        # 构造超长 HTML 财务表（远超 2000 字父块阈值），校验绝不被切断
        rows_html = "\n".join(
            f"<tr><td>会计科目_{i:03d}（合并报表口径）</td><td>{1000000 + i * 1234:,}.00</td><td>{950000 + i * 1100:,}.00</td></tr>"
            for i in range(120)
        )
        big_html_table = (
            '<table class="fin-table" border="1">\n'
            "<thead><tr><th>项目</th><th>2025年(元)</th><th>2024年(元)</th></tr></thead>\n"
            f"<tbody>\n{rows_html}\n</tbody>\n"
            "</table>"
        )
        assert len(big_html_table) > 6000

        md = (
            "<!-- page: 12 -->\n"
            "# 第二节 主要会计数据和财务指标\n"
            "## 2.1 合并利润表核心科目\n"
            "公司 2025 年主营业务保持稳健增长，具体财务数据如下表所示：\n\n"
            f"{big_html_table}\n\n"
            "上述数据已经会计师事务所审计。\n"
        )

        result = split_document(md, _sample_metadata(), include_fallback_table_chunks=True)

        full_tables = [p for p in result.parent_docs if p["block_type"] == "full_table"]
        assert len(full_tables) == 1
        assert full_tables[0]["content"] == big_html_table
        assert full_tables[0]["page_num"] == 12
        assert full_tables[0]["section_title"] == "第二节 主要会计数据和财务指标 > 2.1 合并利润表核心科目"

        # 校验表格摘要子块长度受控且关联到完整原表 parent_id
        table_chunks = [c for c in result.child_chunks if c["chunk_type"] == "table_summary"]
        assert len(table_chunks) == 1
        assert table_chunks[0]["parent_id"] == full_tables[0]["parent_id"]
        assert len(table_chunks[0]["content"]) <= MAX_CHILD_CONTENT_CHARS
        assert "中国巨石" in table_chunks[0]["content"]

    def test_markdown_table_is_preserved_and_code_fence_pipes_not_misidentified(self) -> None:
        md_table = "\n".join(
            [
                "| 指标名称 | 2025年 | 2024年 | 同比变动 |",
                "| :--- | ---: | ---: | ---: |",
                "| 营业总收入(亿元) | 158.56 | 152.00 | +4.32% |",
                "| 归母净利润(亿元) | 24.45 | 21.10 | +15.88% |",
                "| 加权ROE(%) | 11.50 | 10.12 | +1.38pct |",
            ]
        )
        md = (
            "<!-- page: 5 -->\n"
            "# 财务摘要\n"
            "```text\n"
            "| 伪表头A | 伪表头B |\n"
            "| --- | --- |\n"
            "| 代码块内管道符 | 不应识别为表格 |\n"
            "```\n\n"
            f"{md_table}\n"
        )

        result = split_document(md, _sample_metadata())

        full_tables = [p for p in result.parent_docs if p["block_type"] == "full_table"]
        assert len(full_tables) == 1
        assert full_tables[0]["content"] == md_table
        assert len(result.table_blocks) == 1
        assert result.table_blocks[0].table_format == "markdown"
        # 代码块内伪表格仍保留在正文父块中
        text_parents = [p for p in result.parent_docs if p["block_type"] == "text_parent"]
        assert any("伪表头A" in p["content"] for p in text_parents)


class TestParentChildLinkageAndLimits:
    def test_parent_child_ids_match_100_percent_and_child_length_bounded(self) -> None:
        # 构造长正文（约 4800 字），验证父块切分、子块切分与 parent_id 100% 映射
        para = "中国巨石持续推进高端玻璃纤维产品结构升级，风电纱与电子布销量实现快速提升。" * 15
        md = (
            "<!-- page: 20 -->\n"
            "# 第三节 管理层讨论与分析\n"
            "## 3.1 行业格局与经营情况\n"
            + "\n\n".join(f"段落{i}：{para}" for i in range(1, 10))
            + "\n\n<!-- page: 25 -->\n"
            "# 第四节 风险提示\n"
            "原材料价格波动及汇率变动可能对盈利能力产生阶段性影响。\n"
        )

        result = split_document(md, _sample_metadata(), include_fallback_table_chunks=True)

        parent_map = {p["parent_id"]: p for p in result.parent_docs}
        assert len(parent_map) == len(result.parent_docs)
        assert len(result.child_chunks) >= 5

        for chunk in result.child_chunks:
            assert chunk["parent_id"] in parent_map
            assert 0 < len(chunk["content"]) <= MAX_CHILD_CONTENT_CHARS
            assert chunk["doc_id"] == "doc_test_001"
            assert chunk["entity_code"] == "600176.SH"
            assert chunk["covered_years"] == [2023, 2024, 2025]

        # 校验跨页页码分别保留
        pages = {p["page_num"] for p in result.parent_docs}
        assert 20 in pages
        assert 25 in pages

    def test_mineru_content_list_supplies_page_num_when_no_inline_marker(self, tmp_path: Path) -> None:
        md_file = tmp_path / "report.md"
        md_text = (
            "# 基金费率说明\n"
            "安信宝利债券型证券投资基金D类份额不收取认购费与申购费，销售服务费年费率为0.40%。\n"
        )
        md_file.write_text(md_text, encoding="utf-8")

        content_list = [
            {
                "type": "text",
                "text": "安信宝利债券型证券投资基金D类份额不收取认购费与申购费，销售服务费年费率为0.40%。",
                "page_idx": 2,  # 0-based -> 应映射为第 3 页
            }
        ]
        (tmp_path / "report_content_list.json").write_text(
            json.dumps(content_list, ensure_ascii=False),
            encoding="utf-8",
        )

        meta = DocMetadataContext(
            doc_id="doc_fund_001",
            source_file="安信宝利D类.pdf",
            doc_category="fund_doc",
            entity_type="fund",
            entity_name="安信宝利债券LOF(D类)",
        )
        result = split_document(md_text, meta, mineru_md_path=md_file)
        assert result.parent_docs[0]["page_num"] == 3
        assert result.child_chunks[0]["page_num"] == 3

    def test_table_summary_chunk_enforces_4000_char_limit(self) -> None:
        md = "| 科目 | 数值 |\n| --- | --- |\n| 营收 | 100亿 |\n"
        meta = _sample_metadata()
        result = split_document(md, meta)
        tb = result.table_blocks[0]

        oversized_summary = "超长摘要内容" * 1500
        chunk = build_table_summary_chunk(tb, oversized_summary, meta, chunk_index=1)
        assert len(chunk["content"]) <= MAX_CHILD_CONTENT_CHARS
        assert chunk["parent_id"] == tb.parent_id

        fallback = build_fallback_table_summary(tb, meta)
        assert "营收" in fallback

    def test_empty_content_raises_document_split_error(self) -> None:
        with pytest.raises(DocumentSplitError):
            split_document("   \n  ", _sample_metadata())
