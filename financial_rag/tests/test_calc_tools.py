"""T-06 单元测试：Decimal 高精度金融计算沙箱（calc_tools）。"""

from decimal import Decimal
import pytest

from financial_rag.core.exceptions import CalculationError
from financial_rag.tools.calc_tools import (
    CALC_TOOLS,
    calc_expression,
    calc_qoq_growth,
    calc_ratio,
    calc_yoy_growth,
    evaluate_expression,
    unit_convert,
)


class TestDecimalPrecisionAndOperations:
    def test_classic_float_precision_traps_are_exact(self) -> None:
        # IEEE-754 中 0.1 + 0.2 == 0.30000000000000004，Decimal 必须精确等于 0.3
        assert evaluate_expression("0.1 + 0.2") == Decimal("0.3")
        assert calc_expression.invoke({"expression": "0.1 + 0.2"}) == "0.3000"

        # 经典浮点减法陷阱：1.00 - 0.90 == 0.09999999999999998
        assert evaluate_expression("1.00 - 0.90") == Decimal("0.10")
        assert calc_expression.invoke({"expression": "(158.56 + 24.45) - 183.01"}) == "0.0000"

    def test_expression_with_allowed_functions_and_parentheses(self) -> None:
        assert calc_expression.invoke({"expression": "abs(-12.345) + min(3.5, 2.5) * max(2, 4)"}) == "22.3450"
        assert calc_expression.invoke({"expression": "round(158.56789, 2)"}) == "158.5700"
        assert calc_expression.invoke({"expression": "（100 + 50） / 4"}) == "37.5000"

    def test_yoy_and_qoq_growth_including_negative_base(self) -> None:
        # 正常同比增长：(158.56 - 140.00) / 140.00 * 100 = 13.2571%
        assert calc_yoy_growth.invoke({"current_value": "158.56", "previous_value": "140.00"}) == "13.2571%"
        # 负增长与千分位格式
        assert calc_yoy_growth.invoke({"current_value": "1,200", "previous_value": "1,500"}) == "-20.0000%"
        # 环比增长
        assert calc_qoq_growth.invoke({"current_value": "42.5", "previous_value": "40.0"}) == "6.2500%"
        # 基期亏损扭亏为盈：(-50 -> +50), (50 - (-50)) / abs(-50) * 100 = 200%
        turn_profit = calc_yoy_growth.invoke({"current_value": "50", "previous_value": "(50)"})
        assert turn_profit.startswith("200.0000%")
        assert "abs(基期)" in turn_profit

    def test_ratio_percent_and_decimal_modes(self) -> None:
        assert calc_ratio.invoke({"numerator": "24.45", "denominator": "158.56", "as_percent": True}) == "15.4200%"
        assert calc_ratio.invoke({"numerator": "24.45", "denominator": "158.56", "as_percent": False}) == "0.1542"

    def test_unit_convert_between_yuan_wan_yi(self) -> None:
        assert unit_convert.invoke({"value": "15,856,000,000", "from_unit": "元", "to_unit": "亿元"}) == "158.5600亿元"
        assert unit_convert.invoke({"value": "158.56", "from_unit": "亿元", "to_unit": "万元"}) == "1585600.0000万元"
        assert unit_convert.invoke({"value": "244,500", "from_unit": "万", "to_unit": "亿"}) == "24.4500亿元"
        assert unit_convert.invoke({"value": "1.25", "from_unit": "万元", "to_unit": "元"}) == "12500.0000元"

    def test_calc_tools_export_contains_all_five_tools(self) -> None:
        names = {t.name for t in CALC_TOOLS}
        assert names == {
            "calc_expression",
            "calc_yoy_growth",
            "calc_qoq_growth",
            "calc_ratio",
            "unit_convert",
        }


class TestCalcToolsSafetyAndErrorHandling:
    def test_division_by_zero_raises_calculation_error(self) -> None:
        with pytest.raises(CalculationError, match="除"):
            calc_expression.invoke({"expression": "100 / (5 - 5)"})
        with pytest.raises(CalculationError, match="基期"):
            calc_yoy_growth.invoke({"current_value": "100", "previous_value": "0"})
        with pytest.raises(CalculationError, match="基期"):
            calc_qoq_growth.invoke({"current_value": "100", "previous_value": "0.0"})
        with pytest.raises(CalculationError, match="分母"):
            calc_ratio.invoke({"numerator": "10", "denominator": "0"})

    def test_invalid_unit_raises_calculation_error(self) -> None:
        with pytest.raises(CalculationError, match="不支持的金额单位"):
            unit_convert.invoke({"value": "100", "from_unit": "美元", "to_unit": "亿元"})

    @pytest.mark.parametrize(
        "malicious_expr",
        [
            "__import__('os').system('whoami')",
            "().__class__.__base__.__subclasses__()",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "exec('import os')",
            "9 ** 9 ** 9",
            "2 ** 1000000",
            "lambda x: x + 1",
            "[x for x in range(1000)]",
            "1 + 2; 3 + 4",
            "abs(x)",
            "'hello' + 'world'",
            "round(1.23, ndigits=2)",
            "",
        ],
    )
    def test_injection_and_disallowed_expressions_are_blocked(self, malicious_expr: str) -> None:
        with pytest.raises(CalculationError):
            calc_expression.invoke({"expression": malicious_expr})
