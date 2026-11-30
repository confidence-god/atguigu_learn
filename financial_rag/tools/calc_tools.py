"""高精度金融计算沙箱工具集（T-06）。

严格遵循 docs/DESIGN.md §5.3(4) 与 AGENTS.md 红线 #6：
1. 严禁使用 Python `eval()` / `exec()`；
2. 全部基于 `decimal.Decimal` 与 `simpleeval` 受限白名单求值，杜绝 IEEE-754 浮点误差；
3. 封装 5 个确定性 LangChain `@tool`：
   - `calc_expression`: 安全四则算术表达式求值（仅开放 `+ - * / ()` 与 `abs/round/min/max`）
   - `calc_yoy_growth`: 同比增长率 `(curr - prev) / abs(prev) * 100%`
   - `calc_qoq_growth`: 环比增长率 `(curr - prev) / abs(prev) * 100%`
   - `calc_ratio`: 占比/利润率/比率计算（支持百分比或小数形式）
   - `unit_convert`: 金融金额单位精确互转（`元` / `万元` / `亿元`）
4. 所有非法表达式、注入尝试、除零及非法单位均显式抛出 `CalculationError`。
"""

from __future__ import annotations

import ast
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import operator
import re
from typing import Any, Callable, Dict, List, Set, Union

from langchain_core.tools import tool
from simpleeval import InvalidExpression, SimpleEval

from financial_rag.core.exceptions import CalculationError

QUANT_4 = Decimal("0.0001")
MAX_EXPRESSION_LENGTH = 500
MAX_AST_NODES = 120

UNIT_FACTORS_IN_YUAN: Dict[str, Decimal] = {
    "元": Decimal("1"),
    "万元": Decimal("10000"),
    "亿元": Decimal("100000000"),
}

UNIT_ALIASES: Dict[str, str] = {
    "元": "元",
    "人民币元": "元",
    "rmb": "元",
    "cny": "元",
    "万": "万元",
    "万元": "万元",
    "亿": "亿元",
    "亿元": "亿元",
}

ALLOWED_FUNCTIONS: Set[str] = {"abs", "round", "min", "max"}

ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.UAdd,
    ast.USub,
)

# 防御性黑名单关键字（即使 AST 白名单已拦，仍提前快速拒绝）
_FORBIDDEN_SUBSTRINGS = (
    "__",
    "import",
    "lambda",
    "eval",
    "exec",
    "open",
    "compile",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
)


def _format_decimal(value: Decimal, places: int = 4) -> str:
    """按四舍五入（ROUND_HALF_UP）格式化 Decimal，消除 `-0.0000`。"""
    quant = Decimal("1") if places <= 0 else Decimal(f"1e-{places}")
    rounded = value.quantize(quant, rounding=ROUND_HALF_UP)
    if rounded == 0:
        rounded = Decimal("0").quantize(quant)
    return format(rounded, "f")


def _parse_decimal_input(raw: Union[str, int, float, Decimal], field_name: str = "数值") -> Decimal:
    """将用户输入解析为精确 `Decimal`（兼容千分位逗号、空格、全角括号负数、百分号提示校验）。"""
    if isinstance(raw, Decimal):
        if raw.is_nan() or raw.is_infinite():
            raise CalculationError(f"{field_name}非法（NaN/Infinity）", node_name="calc_tools")
        return raw
    if isinstance(raw, bool):
        raise CalculationError(f"{field_name}不能为布尔值", node_name="calc_tools")
    if isinstance(raw, (int, float)):
        return _parse_decimal_input(str(raw), field_name=field_name)

    text = str(raw or "").strip().replace("\u3000", "").replace(" ", "")
    if not text:
        raise CalculationError(f"{field_name}不能为空", node_name="calc_tools")

    is_negative = False
    if (text.startswith("(") and text.endswith(")")) or (text.startswith("（") and text.endswith("）")):
        is_negative = True
        text = text[1:-1].strip()

    for sym in (",", "，", "￥", "¥"):
        text = text.replace(sym, "")

    if not text:
        raise CalculationError(f"{field_name}无效: {raw!r}", node_name="calc_tools")

    try:
        dec = Decimal(text)
    except InvalidOperation as e:
        raise CalculationError(f"无法将{field_name}解析为有效数字: {raw!r}", node_name="calc_tools", cause=e) from e

    if dec.is_nan() or dec.is_infinite():
        raise CalculationError(f"{field_name}非法（NaN/Infinity）", node_name="calc_tools")

    if is_negative and dec > 0:
        dec = -dec
    return dec


def _normalize_unit(unit: str) -> str:
    key = str(unit or "").strip().lower()
    if key in UNIT_ALIASES:
        return UNIT_ALIASES[key]
    raise CalculationError(
        f"不支持的金额单位 '{unit}'，仅支持: 元 / 万元 / 亿元",
        node_name="calc_tools",
    )


def _safe_div(a: Decimal, b: Decimal) -> Decimal:
    if b == 0:
        raise CalculationError("算术表达式发生除零错误（除数为 0）", node_name="calc_tools")
    return a / b


def _safe_round(val: Decimal, ndigits: Any = 0) -> Decimal:
    dec_val = _parse_decimal_input(val, "round 参数")
    if isinstance(ndigits, Decimal):
        if ndigits != int(ndigits):
            raise CalculationError("round 小数位数必须为整数", node_name="calc_tools")
        digits = int(ndigits)
    elif isinstance(ndigits, int) and not isinstance(ndigits, bool):
        digits = ndigits
    else:
        raise CalculationError("round 小数位数必须为整数", node_name="calc_tools")
    if digits < -10 or digits > 10:
        raise CalculationError("round 小数位数超出允许范围 [-10, 10]", node_name="calc_tools")
    quant = Decimal("1").scaleb(-digits)
    return dec_val.quantize(quant, rounding=ROUND_HALF_UP)


def _safe_abs(val: Decimal) -> Decimal:
    return abs(_parse_decimal_input(val, "abs 参数"))


def _safe_min(*args: Decimal) -> Decimal:
    if not args:
        raise CalculationError("min 至少需要 1 个参数", node_name="calc_tools")
    return min(_parse_decimal_input(x, "min 参数") for x in args)


def _safe_max(*args: Decimal) -> Decimal:
    if not args:
        raise CalculationError("max 至少需要 1 个参数", node_name="calc_tools")
    return max(_parse_decimal_input(x, "max 参数") for x in args)


class _DecimalSimpleEval(SimpleEval):
    """基于 `simpleeval` 的高精度 Decimal 沙箱求值器，直接从源码切片构造无损 Decimal 常量。"""

    def __init__(self, source_expr: str) -> None:
        operators: Dict[Any, Callable[..., Any]] = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: _safe_div,
            ast.UAdd: operator.pos,
            ast.USub: operator.neg,
        }
        functions: Dict[str, Callable[..., Any]] = {
            "abs": _safe_abs,
            "round": _safe_round,
            "min": _safe_min,
            "max": _safe_max,
        }
        super().__init__(operators=operators, functions=functions, names={})
        self._source_expr = source_expr
        self.nodes[ast.Constant] = self._eval_decimal_constant

    def _eval_decimal_constant(self, node: ast.Constant) -> Decimal:
        val = node.value
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise CalculationError(f"表达式仅允许数值常量，检测到非法常量: {val!r}", node_name="calc_tools")

        # 优先使用源码精确切片避免 float 中间精度损失
        if node.col_offset is not None and node.end_col_offset is not None:
            raw_slice = self._source_expr[node.col_offset : node.end_col_offset].strip()
            try:
                return Decimal(raw_slice)
            except InvalidOperation:
                pass
        return Decimal(str(val))


def _validate_expression_ast(expr: str) -> ast.Expression:
    """严格白名单校验表达式 AST（拦截幂次攻击、属性访问、未知标识符与注入）。"""
    if not expr or not expr.strip():
        raise CalculationError("计算表达式不能为空", node_name="calc_tools")

    cleaned = expr.strip()
    if len(cleaned) > MAX_EXPRESSION_LENGTH:
        raise CalculationError(
            f"表达式长度超出上限（最大 {MAX_EXPRESSION_LENGTH} 字符）",
            node_name="calc_tools",
        )

    lowered = cleaned.lower()
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in lowered:
            raise CalculationError(f"检测到禁止的表达式片段: {bad}", node_name="calc_tools")

    # 统一清洗中文括号与千分位逗号仅限显式合法场景？注意：函数参数逗号如 min(1, 2) 不能删！
    # 因此仅替换全角括号与全角空格，避免破坏函数参数分隔符
    normalized = cleaned.replace("（", "(").replace("）", ")").replace("\u3000", " ")
    if "\n" in normalized or "\r" in normalized or ";" in normalized:
        raise CalculationError("表达式仅允许单行算术式，禁止换行或分号", node_name="calc_tools")

    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as e:
        raise CalculationError(f"表达式语法错误: {e.msg}", node_name="calc_tools", cause=e) from e

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise CalculationError("表达式过于复杂，超出安全节点数上限", node_name="calc_tools")

    for node in nodes:
        if not isinstance(node, ALLOWED_AST_NODES):
            raise CalculationError(
                f"表达式包含不允许的语法或运算符: {type(node).__name__}",
                node_name="calc_tools",
            )
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
                func_name = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                raise CalculationError(
                    f"禁止调用未授权函数 '{func_name}'，仅允许: {sorted(ALLOWED_FUNCTIONS)}",
                    node_name="calc_tools",
                )
            if node.keywords:
                raise CalculationError("表达式函数调用不支持关键字参数", node_name="calc_tools")
        elif isinstance(node, ast.Name):
            # Name 仅允许作为已放行函数名出现（不能作为自由变量）
            if node.id not in ALLOWED_FUNCTIONS:
                raise CalculationError(f"表达式包含未定义标识符: {node.id}", node_name="calc_tools")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise CalculationError(
                    f"表达式仅允许数值常量，检测到: {type(node.value).__name__}",
                    node_name="calc_tools",
                )

    return tree


def evaluate_expression(expression: str) -> Decimal:
    """核心纯函数：安全计算四则算术表达式并返回精确 `Decimal`。"""
    normalized = (expression or "").strip().replace("（", "(").replace("）", ")").replace("\u3000", " ")
    tree = _validate_expression_ast(normalized)
    evaluator = _DecimalSimpleEval(source_expr=normalized)
    try:
        result = evaluator._eval(tree.body)
    except CalculationError:
        raise
    except ZeroDivisionError as e:
        raise CalculationError("算术表达式发生除零错误（除数为 0）", node_name="calc_tools", cause=e) from e
    except (InvalidExpression, ValueError, TypeError, ArithmeticError) as e:
        raise CalculationError(f"表达式求值失败: {e}", node_name="calc_tools", cause=e) from e

    if not isinstance(result, Decimal):
        result = _parse_decimal_input(result, "计算结果")
    return result


def compute_growth_rate(current_value: str, previous_value: str, *, label: str = "同比增长率") -> str:
    """核心纯函数：基于 Decimal 计算同比/环比增长率 `(curr - prev) / abs(prev) * 100`。"""
    curr = _parse_decimal_input(current_value, "本期数值")
    prev = _parse_decimal_input(previous_value, "基期数值")
    if prev == 0:
        raise CalculationError(f"基期数值为 0，无法计算{label}", node_name="calc_tools")

    rate = (curr - prev) / abs(prev) * Decimal("100")
    formatted = f"{_format_decimal(rate, 4)}%"
    if prev < 0:
        return f"{formatted}（注：基期为负值，分母取 abs(基期)）"
    return formatted


def compute_ratio(numerator: str, denominator: str, as_percent: bool = True) -> str:
    """核心纯函数：基于 Decimal 计算比率/毛利率/占比。"""
    num = _parse_decimal_input(numerator, "分子")
    den = _parse_decimal_input(denominator, "分母")
    if den == 0:
        raise CalculationError("分母为 0，无法计算比率", node_name="calc_tools")

    if as_percent:
        pct = (num / den) * Decimal("100")
        return f"{_format_decimal(pct, 4)}%"
    return _format_decimal(num / den, 4)


def convert_currency_unit(value: str, from_unit: str, to_unit: str) -> str:
    """核心纯函数：基于 Decimal 在 `元`、`万元`、`亿元` 之间精确换算。"""
    dec_val = _parse_decimal_input(value, "金额")
    src = _normalize_unit(from_unit)
    dst = _normalize_unit(to_unit)

    converted = dec_val * UNIT_FACTORS_IN_YUAN[src] / UNIT_FACTORS_IN_YUAN[dst]
    return f"{_format_decimal(converted, 4)}{dst}"


# =============================================================================
# LangChain @tool 封装（供 generate_answer 绑定调用）
# =============================================================================


@tool
def calc_expression(expression: str) -> str:
    """使用高精度 Decimal 沙箱安全计算金融四则算术表达式（仅支持 + - * / () 及 abs/round/min/max）。"""
    result = evaluate_expression(expression)
    return _format_decimal(result, 4)


@tool
def calc_yoy_growth(current_value: str, previous_value: str) -> str:
    """使用高精度 Decimal 计算同比增长率，公式为 (current_value - previous_value) / abs(previous_value) * 100%。"""
    return compute_growth_rate(current_value, previous_value, label="同比增长率")


@tool
def calc_qoq_growth(current_value: str, previous_value: str) -> str:
    """使用高精度 Decimal 计算环比增长率，公式为 (current_value - previous_value) / abs(previous_value) * 100%。"""
    return compute_growth_rate(current_value, previous_value, label="环比增长率")


@tool
def calc_ratio(numerator: str, denominator: str, as_percent: bool = True) -> str:
    """使用高精度 Decimal 计算金融比率（如毛利率、净利率、费用率、资产负债率、占比）。as_percent=True 返回百分比。"""
    return compute_ratio(numerator, denominator, as_percent=as_percent)


@tool
def unit_convert(value: str, from_unit: str, to_unit: str) -> str:
    """使用高精度 Decimal 在 '元'、'万元'、'亿元' 之间进行金额单位换算。"""
    return convert_currency_unit(value, from_unit, to_unit)


CALC_TOOLS: List[Any] = [
    calc_expression,
    calc_yoy_growth,
    calc_qoq_growth,
    calc_ratio,
    unit_convert,
]
