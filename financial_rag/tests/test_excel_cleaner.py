"""T-04 单元测试：Excel / CSV 财务指标清洗与强制归一化工具。"""

from decimal import Decimal
from pathlib import Path
import pandas as pd
import pytest

from financial_rag.core.exceptions import ExcelParsingError
from financial_rag.tools.excel_cleaner import (
    clean_financial_dataframe,
    clean_financial_file,
    normalize_amount_to_yi,
    normalize_report_period,
    parse_numeric_value,
)


class TestReportPeriodNormalization:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("2025年报", "2025-12-31"),
            ("2025年年度报告", "2025-12-31"),
            ("2025FY", "2025-12-31"),
            ("2025", "2025-12-31"),
            ("2026三季报", "2026-09-30"),
            ("2026年第三季度报告", "2026-09-30"),
            ("2026Q3", "2026-09-30"),
            ("2025半年报", "2025-06-30"),
            ("2025中报", "2025-06-30"),
            ("2025H1", "2025-06-30"),
            ("2025一季报", "2025-03-31"),
            ("2025Q1", "2025-03-31"),
            ("20251231", "2025-12-31"),
            ("2025/09/30", "2025-09-30"),
            ("2025.06.30", "2025-06-30"),
            ("2025-12-31 00:00:00", "2025-12-31"),
            ("2025年12月31日", "2025-12-31"),
            ("2025.0", "2025-12-31"),
        ],
    )
    def test_valid_report_periods(self, raw: str, expected: str) -> None:
        assert normalize_report_period(raw) == expected

    @pytest.mark.parametrize("raw", ["", "-", "N/A", "2025-13-40", "未知期间"])
    def test_invalid_report_periods_raise(self, raw: str) -> None:
        with pytest.raises((ExcelParsingError, ValueError)):
            normalize_report_period(raw)


class TestNumericAndUnitConversion:
    def test_parse_commas_parentheses_percent_and_nulls(self) -> None:
        assert parse_numeric_value("1,234,567.89") == (Decimal("1234567.89"), None)
        assert parse_numeric_value("(1,234.56)") == (Decimal("-1234.56"), None)
        assert parse_numeric_value("（88.50万元）") == (Decimal("-88.50"), "万元")
        assert parse_numeric_value("15.23%") == (Decimal("15.23"), None)
        assert parse_numeric_value("￥9,876.54") == (Decimal("9876.54"), None)
        for null_str in ["", "-", "--", "—", "N/A", "亏损", None]:
            assert parse_numeric_value(null_str) == (None, None)

    def test_mixed_units_convert_to_yi_accurately(self) -> None:
        # 元 -> 亿元
        assert normalize_amount_to_yi("15,856,000,000", "元") == (Decimal("158.5600"), "元")
        # 万元 -> 亿元
        assert normalize_amount_to_yi("244,500", "万元") == (Decimal("24.4500"), "万元")
        # 亿元 -> 亿元
        assert normalize_amount_to_yi("158.56", "亿元") == (Decimal("158.5600"), "亿元")
        # 单元格内联单位覆盖列单位
        assert normalize_amount_to_yi("(5,000万元)", "亿元") == (Decimal("-0.5000"), "万元")
        assert normalize_amount_to_yi("12.34亿", "元") == (Decimal("12.3400"), "亿元")


class TestCleanFinancialDataFrameAndFiles:
    def test_mixed_header_units_extra_metrics_and_dedup(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "股票代码": "000001.sz",
                    "股票简称": "平安银行",
                    "报告期": "2025年报",
                    "营业总收入(元)": "146,695,000,000",
                    "营收同比(%)": "5.25%",
                    "归母净利润（万元）": "(445,080)",
                    "净利润同比增长率": "-2.10%",
                    "加权ROE(%)": "10.08%",
                    "市盈率(TTM)": "5.12",
                    "所属行业": "银行",
                    "市净率PB": "0.52",
                    "总市值(亿)": "2200.5",
                },
                # 同一主键重复行（验证去重以最后一行生效，防 PG UPSERT 冲突）
                {
                    "股票代码": "000001.SZ",
                    "股票简称": "平安银行",
                    "报告期": "20251231",
                    "营业总收入(元)": "150,000,000,000",
                    "营收同比(%)": "6.00%",
                    "归母净利润（万元）": "4,450,800",
                    "净利润同比增长率": "3.50%",
                    "加权ROE(%)": "10.50%",
                    "市盈率(TTM)": "-",
                    "所属行业": "银行",
                    "市净率PB": "0.55",
                    "总市值(亿)": "2300.0",
                },
                {
                    "股票代码": "600176.SH",
                    "股票简称": "中国巨石",
                    "报告期": "2026三季报",
                    "营业总收入(元)": "125.60亿元",  # 单元格内联单位优先
                    "营收同比(%)": "18.4%",
                    "归母净利润（万元）": "(12,340)",  # 括号负数
                    "净利润同比增长率": "--",
                    "加权ROE(%)": "8.90%",
                    "市盈率(TTM)": "16.8",
                    "所属行业": "建材",
                    "市净率PB": "1.92",
                    "总市值(亿)": "N/A",
                },
            ]
        )

        res = clean_financial_dataframe(df, doc_id="doc_fin_01")
        assert len(res.rows) == 2
        assert res.covered_years == [2025, 2026]
        assert len(res.companies) == 2

        row0 = res.rows[0]
        assert row0["stock_code"] == "000001.SZ"
        assert row0["report_period"] == "2025-12-31"
        assert row0["report_year"] == 2025
        assert row0["revenue"] == Decimal("1500.0000")
        assert row0["net_profit"] == Decimal("445.0800")
        assert row0["revenue_yoy"] == Decimal("6.0000")
        assert row0["pe_ratio"] is None
        assert row0["source_unit"] == "元/万元"
        assert row0["extra_metrics"] == {"市净率PB": 0.55, "总市值(亿)": 2300.0}
        assert row0["doc_id"] == "doc_fin_01"

        row1 = res.rows[1]
        assert row1["stock_code"] == "600176.SH"
        assert row1["report_period"] == "2026-09-30"
        assert row1["revenue"] == Decimal("125.6000")
        assert row1["net_profit"] == Decimal("-1.2340")
        assert row1["net_profit_yoy"] is None
        assert row1["extra_metrics"] == {"市净率PB": 1.92}

    def test_gbk_csv_encoding_and_leading_zero_preservation(self, tmp_path: Path) -> None:
        csv_content = (
            "股票代码,股票简称,报告期,营业总收入(万元),净利润(万元),ROE,行业\n"
            "000858,五粮液,2025年报,\"8,917,500\",\"3,185,300\",21.5%,食品饮料\n"
            "000001,平安银行,2025半年报,\"7,500,000\",\"(250,000)\",9.2%,银行\n"
        )
        csv_path = tmp_path / "metrics_gbk.csv"
        csv_path.write_bytes(csv_content.encode("gbk"))

        res = clean_financial_file(csv_path, doc_id="doc_csv_gbk")
        assert res.detected_encoding == "gb18030"
        assert len(res.rows) == 2
        # 前导零完整保留
        assert res.rows[0]["stock_code"] == "000858"
        assert res.rows[0]["revenue"] == Decimal("891.7500")
        assert res.rows[0]["net_profit"] == Decimal("318.5300")
        assert res.rows[0]["source_unit"] == "万元"

        assert res.rows[1]["stock_code"] == "000001"
        assert res.rows[1]["report_period"] == "2025-06-30"
        assert res.rows[1]["net_profit"] == Decimal("-25.0000")

    def test_magnitude_auto_inference_for_yuan_when_header_lacks_unit(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "股票代码": "600519.SH",
                    "股票简称": "贵州茅台",
                    "报告期": "2025-12-31",
                    "营业收入": "174144000000",
                    "净利润": "86228000000",
                }
            ]
        )
        res = clean_financial_dataframe(df)
        assert res.rows[0]["revenue"] == Decimal("1741.4400")
        assert res.rows[0]["net_profit"] == Decimal("862.2800")
        assert res.rows[0]["source_unit"] == "元"

    def test_missing_required_columns_raises_excel_parsing_error(self) -> None:
        df = pd.DataFrame([{"公司名称": "中国巨石", "营收": "158.56"}])
        with pytest.raises(ExcelParsingError, match="缺少必填核心列"):
            clean_financial_dataframe(df)

    def test_unsupported_extension_raises_excel_parsing_error(self, tmp_path: Path) -> None:
        bad_file = tmp_path / "data.txt"
        bad_file.write_text("hello", encoding="utf-8")
        with pytest.raises(ExcelParsingError, match="不支持的表格文件格式"):
            clean_financial_file(bad_file)
