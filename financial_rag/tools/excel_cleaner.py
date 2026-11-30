"""Excel / CSV 财务指标清洗与强制归一化工具（T-04）。

严格遵循 docs/PRD.md §3.3、docs/DESIGN.md §4.3 与 AGENTS.md 红线 #7：
1. 支持 `.xlsx` / `.xls` / `.csv` 读取与 `charset-normalizer` 自动编码检测（UTF-8 / UTF-8-BOM / GBK / GB18030）；
2. 中文列名别名自动映射到固定表 `fin_data.company_financial_metrics` 核心列，未映射列统一保留至 `extra_metrics`；
3. 强制归一化：
   - 金额字段（`revenue`、`net_profit`）统一通过 `Decimal` 换算为**亿元**（`NUMERIC(20, 4)`），`source_unit` 仅做审计留痕；
   - 报告期 `report_period` 强制归一化为 `YYYY-MM-DD`，自动提取 `report_year`；
   - 清洗千分位逗号、括号负数 `(1,234.56)`、百分号 `%`、横杠/空值占位符；
   - 同文件内按 `(stock_code, report_period)` 去重，防止 PostgreSQL 批量 UPSERT 冲突。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import io
import logging
from pathlib import Path
import re
from statistics import median
from typing import Any, Dict, List, Optional, Tuple, Union

from charset_normalizer import from_bytes as detect_charset
import pandas as pd

from financial_rag.core.exceptions import ExcelParsingError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".xlsx", ".xls", ".csv"}

QUANT_4 = Decimal("0.0001")
UNIT_TO_YI_DIVISOR: Dict[str, Decimal] = {
    "亿元": Decimal("1"),
    "万元": Decimal("10000"),
    "元": Decimal("100000000"),
}

# 核心字段中文/英文别名映射（按优先级匹配）
COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "stock_code": (
        "股票代码",
        "证券代码",
        "代码",
        "股代码",
        "stock_code",
        "ts_code",
        "sec_code",
        "code",
        "ticker",
    ),
    "company_name": (
        "股票简称",
        "公司简称",
        "公司名称",
        "证券简称",
        "上市公司名称",
        "名称",
        "简称",
        "company_name",
        "short_name",
        "name",
    ),
    "report_period": (
        "报告期",
        "报告日期",
        "统计期",
        "截止日期",
        "会计期间",
        "财报期",
        "报告期末",
        "report_period",
        "report_date",
        "period",
    ),
    "report_year": (
        "年份",
        "报告年份",
        "年度",
        "会计年度",
        "report_year",
        "year",
    ),
    "revenue": (
        "营业总收入",
        "营业收入",
        "主营业务收入",
        "营收",
        "总营收",
        "revenue",
        "total_revenue",
        "operating_revenue",
    ),
    "revenue_yoy": (
        "营收同比",
        "营业收入同比增长率",
        "营业总收入同比增长率",
        "营业收入同比增长",
        "营业总收入同比增长",
        "营业收入同比",
        "营业总收入同比",
        "营收同比增长率",
        "营收同比增长",
        "营收增速",
        "revenue_yoy",
    ),
    "net_profit": (
        "归母净利润",
        "归属净利润",
        "归属于上市公司股东的净利润",
        "归属于母公司所有者的净利润",
        "净利润",
        "净利",
        "net_profit",
        "net_income",
    ),
    "net_profit_yoy": (
        "净利润同比",
        "归母净利润同比增长率",
        "归属净利润同比增长率",
        "净利润同比增长率",
        "净利润同比增长",
        "归母净利润同比增长",
        "归母净利润同比",
        "归属净利润同比",
        "净利增速",
        "净利润增速",
        "net_profit_yoy",
    ),
    "roe": (
        "净资产收益率",
        "净资产收益率加权",
        "净资产收益率-加权",
        "加权净资产收益率",
        "加权roe",
        "摊薄roe",
        "净资产收益率摊薄",
        "roe",
    ),
    "pe_ratio": (
        "市盈率",
        "市盈率-动态",
        "动态市盈率",
        "滚动市盈率",
        "市盈率ttm",
        "市盈率-ttm",
        "pe",
        "pe_ratio",
        "pe_ttm",
    ),
    "industry": (
        "所属行业",
        "申万行业",
        "所属申万行业",
        "一级行业",
        "行业分类",
        "行业",
        "industry",
    ),
    "source_unit": (
        "金额单位",
        "原始金额单位",
        "货币单位",
        "单位",
        "source_unit",
        "unit",
    ),
}

AMOUNT_FIELDS = ("revenue", "net_profit")
PERCENT_FIELDS = ("revenue_yoy", "net_profit_yoy", "roe")
NUMERIC_CORE_FIELDS = ("revenue", "revenue_yoy", "net_profit", "net_profit_yoy", "roe", "pe_ratio")

NULL_TOKENS = {
    "",
    "-",
    "--",
    "---",
    "—",
    "——",
    "n/a",
    "na",
    "nan",
    "null",
    "none",
    "nil",
    "无",
    "空",
    "不适用",
    "亏损",
    "/",
}

# 表头单位识别：优先识别括号内单位，再识别末尾单位
_HEADER_PAREN_UNIT_RE = re.compile(
    r"\(\s*(亿元|万元|元|亿|万|%|％|倍|动态|ttm|加权|摊薄|元/股)\s*\)\s*$",
    re.IGNORECASE,
)
_HEADER_SUFFIX_UNIT_RE = re.compile(r"[/\s_-]*(亿元|万元|元|%|％)\s*$")

# 单元格内联金额单位
_CELL_UNIT_RE = re.compile(r"(亿元|万元|元|亿|万)\s*$")

# 报告期匹配正则
_ISO_DATE_RE = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$")
_CN_DATE_RE = re.compile(r"^(\d{4})年(\d{1,2})月(\d{1,2})日?$")
_COMPACT_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
_QUARTER_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^(\d{4})\s*(?:年)?\s*(?:第一季度报告|第一季度|一季报|q1)$", re.IGNORECASE), "03-31"),
    (re.compile(r"^(\d{4})\s*(?:年)?\s*(?:半年度报告|半年报|中报|半年度|第二季度报告|二季报|q2|h1)$", re.IGNORECASE), "06-30"),
    (re.compile(r"^(\d{4})\s*(?:年)?\s*(?:第三季度报告|第三季度|三季报|前三季度|q3)$", re.IGNORECASE), "09-30"),
    (re.compile(r"^(\d{4})\s*(?:年)?\s*(?:年度报告|年报|年度|第四季度报告|四季报|q4|fy)?$", re.IGNORECASE), "12-31"),
)


@dataclass
class CleanedMetricsResult:
    """财务指标表清洗结果，直接对接 `PGRepository.upsert_financial_metrics`。"""

    rows: List[Dict[str, Any]] = field(default_factory=list)
    companies: List[Dict[str, Any]] = field(default_factory=list)
    covered_years: List[int] = field(default_factory=list)
    detected_encoding: str = ""
    source_unit: str = "亿元"
    column_mapping: Dict[str, str] = field(default_factory=dict)
    skipped_rows: int = 0
    warnings: List[str] = field(default_factory=list)


def _normalize_unit_label(raw_unit: Optional[str]) -> Optional[str]:
    """将各种单位写法标准化为 `元` / `万元` / `亿元`。"""
    if not raw_unit:
        return None
    u = str(raw_unit).strip().lower()
    if not u:
        return None
    if "亿" in u:
        return "亿元"
    if "万" in u:
        return "万元"
    if u in {"元", "rmb", "cny", "人民币元"} or u.endswith("元"):
        return "元"
    return None


def _normalize_header_and_unit(raw_header: Any) -> Tuple[str, Optional[str]]:
    """标准化列名并提取表头中附带的金额单位（如 `营业总收入(万元)` -> (`营业总收入`, `万元`)）。"""
    text = str(raw_header or "").strip()
    text = text.replace("\ufeff", "").replace("\u3000", " ")
    text = re.sub(r"\s+", "", text)
    text = text.replace("（", "(").replace("）", ")").replace("／", "/")

    unit: Optional[str] = None

    # 循环剥离末尾括号修饰（如 `市盈率(动态)`、`营业收入(万元)`、`净资产收益率(加权)(%)`）
    while True:
        m = _HEADER_PAREN_UNIT_RE.search(text)
        if not m:
            break
        token = m.group(1)
        parsed_u = _normalize_unit_label(token)
        if parsed_u and unit is None:
            unit = parsed_u
        text = text[: m.start()].strip()

    # 若括号未命中，再检查末尾 `/万元`、`亿元` 等显式单位后缀（避免误切短词）
    if unit is None:
        m2 = _HEADER_SUFFIX_UNIT_RE.search(text)
        if m2 and m2.start() >= 2:
            parsed_u = _normalize_unit_label(m2.group(1))
            if parsed_u:
                unit = parsed_u
                text = text[: m2.start()].strip()
            elif m2.group(1) in {"%", "％"}:
                text = text[: m2.start()].strip()

    return text, unit


def _build_alias_lookup() -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = re.sub(r"\s+", "", alias.replace("（", "(").replace("）", ")")).lower()
            lookup[key] = canonical
    return lookup


_ALIAS_LOOKUP: Dict[str, str] = _build_alias_lookup()


def _match_canonical_column(cleaned_header: str) -> Optional[str]:
    key = cleaned_header.lower()
    if key in _ALIAS_LOOKUP:
        return _ALIAS_LOOKUP[key]
    # 兼容去掉连字符/下划线后的匹配（如 `净资产收益率-加权`）
    compact = key.replace("-", "").replace("_", "")
    for alias_key, canonical in _ALIAS_LOOKUP.items():
        if alias_key.replace("-", "").replace("_", "") == compact:
            return canonical
    return None


def _clean_stock_code(raw: Any) -> str:
    """标准化股票代码，保留前导零并规范交易所后缀大写。"""
    if raw is None:
        return ""
    s = str(raw).strip().replace("\u3000", "").replace(" ", "")
    if not s or s.lower() in NULL_TOKENS:
        return ""
    # 处理部分 Excel 将纯数字代码存为浮点字符串 `600176.0`
    if re.fullmatch(r"\d+\.0+", s):
        s = s.split(".", 1)[0]
    if "." in s:
        code_part, suffix = s.split(".", 1)
        return f"{code_part}.{suffix.upper()}"
    return s.upper()


def _clean_text(raw: Any) -> str:
    if raw is None:
        return ""
    s = str(raw).strip().replace("\u3000", " ")
    if s.lower() in NULL_TOKENS:
        return ""
    return s


def parse_numeric_value(
    raw: Any,
    *,
    allow_percent: bool = True,
) -> Tuple[Optional[Decimal], Optional[str]]:
    """解析原始财务数值文本，返回 `(Decimal数值, 内联单位)`。

    自动清洗：千分位逗号、全角/半角括号负数 `(1,234.56)`、货币符号、百分号 `%`、空值占位符 `-`/`N/A`。
    """
    if raw is None:
        return None, None
    if isinstance(raw, Decimal):
        if raw.is_nan() or raw.is_infinite():
            return None, None
        return raw, None
    if isinstance(raw, bool):
        return None, None
    if isinstance(raw, (int, float)):
        if pd.isna(raw):
            return None, None
        return Decimal(str(raw)), None

    text = str(raw).strip().replace("\u3000", "").replace(" ", "")
    if not text or text.lower() in NULL_TOKENS:
        return None, None

    # 识别会计括号负数 `(1,234.56)` 或 `（1,234.56万元）`
    is_negative = False
    if (text.startswith("(") and text.endswith(")")) or (text.startswith("（") and text.endswith("）")):
        is_negative = True
        text = text[1:-1].strip()

    # 去除常见货币符号与千分位逗号
    for sym in ("¥", "￥", "$", "RMB", "CNY", "rmb", "cny", ",", "，"):
        text = text.replace(sym, "")

    if not text or text.lower() in NULL_TOKENS:
        return None, None

    # 提取内联金额单位（如 `158.56亿元` / `1234.5万`）
    inline_unit: Optional[str] = None
    unit_match = _CELL_UNIT_RE.search(text)
    if unit_match:
        inline_unit = _normalize_unit_label(unit_match.group(1))
        text = text[: unit_match.start()].strip()

    # 去除百分号（保持百分比数值语义，如 `15.23%` -> `15.23`）
    if allow_percent and (text.endswith("%") or text.endswith("％")):
        text = text[:-1].strip()

    if not text or text.lower() in NULL_TOKENS:
        return None, None

    try:
        value = Decimal(text)
    except InvalidOperation:
        return None, inline_unit

    if value.is_nan() or value.is_infinite():
        return None, inline_unit

    if is_negative and value > 0:
        value = -value

    return value, inline_unit


def normalize_amount_to_yi(
    value: Union[Decimal, int, float, str, None],
    unit: Optional[str] = "亿元",
) -> Tuple[Optional[Decimal], str]:
    """将金额数值按给定单位（元 / 万元 / 亿元）精确换算为亿元（保留 4 位小数）。

    若 `value` 本身携带内联单位（如 `"1585600万元"`），内联单位优先于参数 `unit`。
    返回 `(亿元Decimal值, 实际识别到的原始单位)`。
    """
    parsed, inline_unit = parse_numeric_value(value, allow_percent=False)
    effective_unit = inline_unit or _normalize_unit_label(unit) or "亿元"
    if parsed is None:
        return None, effective_unit

    divisor = UNIT_TO_YI_DIVISOR[effective_unit]
    yi_value = (parsed / divisor).quantize(QUANT_4, rounding=ROUND_HALF_UP)
    return yi_value, effective_unit


def normalize_report_period(raw: Any) -> str:
    """将常见财务报告期表达强制归一化为 `YYYY-MM-DD`。

    支持示例：
    - `2025年报` / `2025年年度报告` / `2025FY` / `2025` -> `2025-12-31`
    - `2026三季报` / `2026年第三季度报告` / `2026Q3` -> `2026-09-30`
    - `2025半年报` / `2025中报` / `2025Q2` / `2025H1` -> `2025-06-30`
    - `2025一季报` / `2025Q1` -> `2025-03-31`
    - `20251231` / `2025/12/31` / `2025.12.31` / `2025-12-31` / `2025年12月31日` -> `2025-12-31`
    """
    if raw is None:
        raise ExcelParsingError("报告期为空，无法归一化", node_name="excel_cleaner")

    raw_trimmed = str(raw).strip().replace("\u3000", " ")
    if not raw_trimmed or raw_trimmed.lower() in NULL_TOKENS:
        raise ExcelParsingError(f"报告期为空值占位符: {raw!r}", node_name="excel_cleaner")

    # 1. 标准分隔日期（先保留空格以识别 `YYYY-MM-DD HH:MM:SS` / `YYYY-MM-DDTHH:MM:SS`）
    m_iso = _ISO_DATE_RE.match(raw_trimmed.replace("T", " "))
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        return date(y, mo, d).isoformat()

    text = raw_trimmed.replace(" ", "")
    if not text or text.lower() in NULL_TOKENS:
        raise ExcelParsingError(f"报告期为空值占位符: {raw!r}", node_name="excel_cleaner")

    # 处理 Excel 读入数字型年份或日期（如 `2025.0` 或 `20251231.0`）
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]

    # 2. 中文日期：YYYY年MM月DD日
    m_cn = _CN_DATE_RE.match(text)
    if m_cn:
        y, mo, d = int(m_cn.group(1)), int(m_cn.group(2)), int(m_cn.group(3))
        return date(y, mo, d).isoformat()

    # 3. 紧凑 8 位日期：YYYYMMDD
    m_compact = _COMPACT_DATE_RE.match(text)
    if m_compact:
        y, mo, d = int(m_compact.group(1)), int(m_compact.group(2)), int(m_compact.group(3))
        return date(y, mo, d).isoformat()

    # 4. 年报 / 季报 / 半年报 / Q1~Q4 / 纯年份
    for pattern, suffix in _QUARTER_PATTERNS:
        m_q = pattern.match(text)
        if m_q:
            year = int(m_q.group(1))
            if 1990 <= year <= 2100:
                return f"{year:04d}-{suffix}"

    raise ExcelParsingError(f"无法识别的报告期格式: {raw!r}", node_name="excel_cleaner")


def detect_csv_encoding(raw_bytes: bytes) -> str:
    """使用严格 UTF-8 预检 + `charset-normalizer` 自动检测 CSV 编码（优先 UTF-8 / GB18030）。"""
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"

    try:
        raw_bytes.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        pass

    best = detect_charset(raw_bytes).best()
    if best is not None and best.encoding:
        enc = best.encoding.lower()
        # GB18030 为 GBK / GB2312 严格超集，能避免生僻中文字符解码报错
        if enc in {"gb2312", "gbk", "cp936", "gb18030"}:
            return "gb18030"
        return enc

    return "gb18030"


def read_tabular_file(
    file_path: Union[str, Path],
    *,
    sheet_name: Union[int, str] = 0,
) -> Tuple[pd.DataFrame, str]:
    """读取 `.xlsx` / `.xls` / `.csv` 文件，全部按字符串读取以保留股票代码前导零。"""
    path = Path(file_path)
    if not path.exists():
        raise ExcelParsingError(f"文件不存在: {path}", node_name="excel_cleaner")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ExcelParsingError(
            f"不支持的表格文件格式 '{ext}'，仅支持: {sorted(SUPPORTED_EXTENSIONS)}",
            node_name="excel_cleaner",
        )

    try:
        if ext == ".csv":
            raw_bytes = path.read_bytes()
            encoding = detect_csv_encoding(raw_bytes)
            text = raw_bytes.decode(encoding, errors="strict")
            df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
            return df, encoding

        engine = "openpyxl" if ext == ".xlsx" else "xlrd"
        df = pd.read_excel(
            path,
            sheet_name=sheet_name,
            dtype=str,
            keep_default_na=False,
            engine=engine,
        )
        return df, "excel"
    except ExcelParsingError:
        raise
    except Exception as e:
        raise ExcelParsingError(f"读取表格文件失败 ({path.name}): {e}", node_name="excel_cleaner", cause=e) from e


def _infer_column_unit_from_values(
    df: pd.DataFrame,
    raw_col: str,
) -> Optional[str]:
    """当表头与元数据均未声明单位时，基于数值量级做保守推断（仅对显然为 `元` 的量级触发）。"""
    abs_vals: List[float] = []
    for raw_val in df[raw_col].tolist():
        parsed, inline_unit = parse_numeric_value(raw_val, allow_percent=False)
        if inline_unit is not None:
            # 行内自带单位时不需要整列猜测
            return None
        if parsed is not None and parsed != 0:
            abs_vals.append(float(abs(parsed)))
    if not abs_vals:
        return None
    # 上市公司营收/净利中位数 >= 10^7（一千万）时必然以“元”为单位（全球无公司营收达 1000 万亿元）
    if median(abs_vals) >= 1e7:
        return "元"
    return None


def _clean_extra_value(raw: Any) -> Any:
    """清洗未映射扩展列的值：空值返回 None，可转数值的保留 float/str，否则保留原文本。"""
    text = _clean_text(raw)
    if not text:
        return None
    parsed, inline_unit = parse_numeric_value(text, allow_percent=True)
    if parsed is not None and inline_unit is None and not text.endswith(("%", "％")):
        # 避免把股票代码类带前导零字符串误转数字
        if not (len(text) > 1 and text.startswith("0") and text.isdigit()):
            return float(parsed)
    return text


def clean_financial_dataframe(
    df: pd.DataFrame,
    *,
    doc_id: Optional[str] = None,
    default_unit: Optional[str] = None,
    default_report_period: Optional[str] = None,
    auto_infer_unit: bool = True,
) -> CleanedMetricsResult:
    """将原始 DataFrame 清洗并强制归一化为 `fin_data.company_financial_metrics` 标准记录列表。"""
    if df is None or df.empty:
        raise ExcelParsingError("表格数据为空，无法清洗", node_name="excel_cleaner")

    # 1. 映射列名与提取表头单位
    canonical_to_raw: Dict[str, str] = {}
    header_units: Dict[str, Optional[str]] = {}
    extra_cols: List[str] = []

    for raw_col in df.columns:
        raw_col_str = str(raw_col)
        cleaned_header, header_unit = _normalize_header_and_unit(raw_col_str)
        canonical = _match_canonical_column(cleaned_header)
        if canonical and canonical not in canonical_to_raw:
            canonical_to_raw[canonical] = raw_col_str
            header_units[canonical] = header_unit
        else:
            extra_cols.append(raw_col_str)

    # 校验必填列
    missing_required: List[str] = []
    if "stock_code" not in canonical_to_raw:
        missing_required.append("stock_code(股票代码)")
    if "company_name" not in canonical_to_raw:
        missing_required.append("company_name(公司简称)")
    if (
        "report_period" not in canonical_to_raw
        and "report_year" not in canonical_to_raw
        and not default_report_period
    ):
        missing_required.append("report_period(报告期)")
    if missing_required:
        raise ExcelParsingError(
            f"缺少必填核心列: {', '.join(missing_required)}；当前表头: {list(df.columns)}",
            node_name="excel_cleaner",
        )

    normalized_default_unit = _normalize_unit_label(default_unit)
    normalized_default_period = (
        normalize_report_period(default_report_period) if default_report_period else None
    )

    # 为金额列准备列级默认单位（表头单位 > 显式 default_unit > 保守量级推断 > 默认亿元）
    col_fallback_units: Dict[str, Optional[str]] = {}
    warnings: List[str] = []
    for amt_col in AMOUNT_FIELDS:
        if amt_col not in canonical_to_raw:
            continue
        raw_col_name = canonical_to_raw[amt_col]
        col_unit = header_units.get(amt_col) or normalized_default_unit
        if col_unit is None and "source_unit" not in canonical_to_raw and auto_infer_unit:
            inferred = _infer_column_unit_from_values(df, raw_col_name)
            if inferred:
                col_unit = inferred
                warnings.append(f"列 '{raw_col_name}' 未声明单位，按量级自动推断为 '{inferred}' 并换算为亿元")
        col_fallback_units[amt_col] = col_unit

    # 2. 逐行清洗，并按 (stock_code, report_period) 去重保序（后行覆盖前行）
    dedup_rows: Dict[Tuple[str, str], Dict[str, Any]] = {}
    companies_map: Dict[str, Dict[str, Any]] = {}
    observed_units: List[str] = []
    skipped_rows = 0

    for idx, row in df.iterrows():
        stock_code = _clean_stock_code(row[canonical_to_raw["stock_code"]])
        company_name = _clean_text(row[canonical_to_raw["company_name"]])

        if not stock_code or not company_name:
            skipped_rows += 1
            warnings.append(f"第 {int(idx) + 2} 行缺少股票代码或公司简称，已跳过")
            continue

        # 归一化报告期
        raw_period = (
            row[canonical_to_raw["report_period"]]
            if "report_period" in canonical_to_raw
            else (row[canonical_to_raw["report_year"]] if "report_year" in canonical_to_raw else None)
        )
        try:
            if _clean_text(raw_period):
                report_period = normalize_report_period(raw_period)
            elif normalized_default_period:
                report_period = normalized_default_period
            else:
                raise ExcelParsingError("报告期为空")
        except ExcelParsingError as e:
            skipped_rows += 1
            warnings.append(f"第 {int(idx) + 2} 行报告期无效 ({raw_period!r}): {e}")
            continue

        report_year = int(report_period[:4])

        # 行级单位列（若存在）
        row_declared_unit = (
            _normalize_unit_label(row[canonical_to_raw["source_unit"]])
            if "source_unit" in canonical_to_raw
            else None
        )

        # 清洗金额列并强制换算为亿元
        row_amt_units: Dict[str, str] = {}
        cleaned_amounts: Dict[str, Optional[Decimal]] = {}
        for amt_col in AMOUNT_FIELDS:
            if amt_col not in canonical_to_raw:
                cleaned_amounts[amt_col] = None
                continue
            raw_val = row[canonical_to_raw[amt_col]]
            fallback_u = col_fallback_units.get(amt_col) or row_declared_unit or "亿元"
            yi_val, used_unit = normalize_amount_to_yi(raw_val, unit=fallback_u)
            cleaned_amounts[amt_col] = yi_val
            if yi_val is not None:
                row_amt_units[amt_col] = used_unit
                observed_units.append(used_unit)

        # 记录本行审计用 source_unit
        unique_row_units = list(dict.fromkeys(row_amt_units.values()))
        if len(unique_row_units) == 1:
            row_source_unit = unique_row_units[0]
        elif len(unique_row_units) > 1:
            row_source_unit = "/".join(unique_row_units)
        else:
            row_source_unit = (
                row_declared_unit
                or col_fallback_units.get("revenue")
                or col_fallback_units.get("net_profit")
                or normalized_default_unit
                or "亿元"
            )

        # 清洗百分比/比率指标列
        cleaned_ratios: Dict[str, Optional[Decimal]] = {}
        for ratio_col in ("revenue_yoy", "net_profit_yoy", "roe", "pe_ratio"):
            if ratio_col not in canonical_to_raw:
                cleaned_ratios[ratio_col] = None
                continue
            val, _ = parse_numeric_value(row[canonical_to_raw[ratio_col]], allow_percent=True)
            cleaned_ratios[ratio_col] = val.quantize(QUANT_4, rounding=ROUND_HALF_UP) if val is not None else None

        industry = _clean_text(row[canonical_to_raw["industry"]]) if "industry" in canonical_to_raw else ""

        # 未映射扩展列装入 extra_metrics
        extra_metrics: Dict[str, Any] = {}
        for extra_col in extra_cols:
            cleaned_extra = _clean_extra_value(row[extra_col])
            if cleaned_extra is not None:
                extra_metrics[extra_col.strip()] = cleaned_extra

        record: Dict[str, Any] = {
            "stock_code": stock_code,
            "company_name": company_name,
            "report_period": report_period,
            "report_year": report_year,
            "revenue": cleaned_amounts["revenue"],
            "revenue_yoy": cleaned_ratios["revenue_yoy"],
            "net_profit": cleaned_amounts["net_profit"],
            "net_profit_yoy": cleaned_ratios["net_profit_yoy"],
            "roe": cleaned_ratios["roe"],
            "pe_ratio": cleaned_ratios["pe_ratio"],
            "industry": industry,
            "source_unit": row_source_unit,
            "extra_metrics": extra_metrics,
            "doc_id": doc_id,
        }

        pk = (stock_code, report_period)
        if pk in dedup_rows:
            warnings.append(f"检测到重复主键 {pk}，已按后行覆盖去重")
        dedup_rows[pk] = record

        companies_map[stock_code] = {
            "company_code": stock_code,
            "short_name": company_name,
            "full_name": company_name,
            "industry": industry,
        }

    rows = list(dedup_rows.values())
    covered_years = sorted({int(r["report_year"]) for r in rows})
    unique_observed_units = list(dict.fromkeys(observed_units))
    summary_unit = (
        unique_observed_units[0]
        if len(unique_observed_units) == 1
        else ("/".join(unique_observed_units) if unique_observed_units else (normalized_default_unit or "亿元"))
    )

    logger.info(
        "财务表格清洗完成: 有效行=%d, 跳过=%d, 覆盖年份=%s, 原单位=%s",
        len(rows),
        skipped_rows,
        covered_years,
        summary_unit,
    )

    return CleanedMetricsResult(
        rows=rows,
        companies=list(companies_map.values()),
        covered_years=covered_years,
        source_unit=summary_unit,
        column_mapping=canonical_to_raw,
        skipped_rows=skipped_rows,
        warnings=warnings,
    )


def clean_financial_file(
    file_path: Union[str, Path],
    *,
    doc_id: Optional[str] = None,
    sheet_name: Union[int, str] = 0,
    default_unit: Optional[str] = None,
    default_report_period: Optional[str] = None,
    auto_infer_unit: bool = True,
) -> CleanedMetricsResult:
    """端到端读取并清洗 `.xlsx` / `.xls` / `.csv` 财务指标文件。"""
    df, detected_encoding = read_tabular_file(file_path, sheet_name=sheet_name)
    result = clean_financial_dataframe(
        df,
        doc_id=doc_id,
        default_unit=default_unit,
        default_report_period=default_report_period,
        auto_infer_unit=auto_infer_unit,
    )
    result.detected_encoding = detected_encoding
    return result
