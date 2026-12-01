"""导入工作流（Import Graph）统一提示词模板（T-07）。

涵盖三个核心 LLM/VLM 导入节点：
1. `metadata_tag_node`: 文档级泛化金融元数据抽取（分类 / 主体 / 年份 / 覆盖年份）；
2. `table_summary_and_split_node`: 完整财务表格的结构化检索摘要（150~300 字）；
3. `md_img_node`: 金融图表（折线图/柱状图/饼图/业绩走势图）的 VLM 高信息密度中文摘要。
"""

from __future__ import annotations

METADATA_TAG_SYSTEM_PROMPT = """你是一名资深金融文档元数据归档专家。请根据文件名、用户指定分类（若有）和文档前文样本，准确抽取以下结构化元数据：

1. `doc_category`（五选一）：
   - `financial_report`: 上市公司年度报告、半年度报告、季度报告、业绩快报、财务报表
   - `fund_doc`: 基金产品资料概要、基金招募说明书、基金定期报告、资管产品说明书
   - `policy`: 监管法规、管理办法、交易所规则、会计准则、政策公告
   - `faq`: 金融业务常见问题汇总、客服问答手册
   - `risk_disclosure`: 投资者风险揭示书、适当性风险提示、免责声明书
   * 注意：若用户上传时已显式指定了非 `auto` 的有效分类，优先尊重用户指定的分类。

2. `entity_type`（四选一）：
   - `company`: 上市公司或发债企业
   - `fund`: 证券投资基金或资管产品
   - `policy`: 法律法规或监管制度
   - `general`: 通用 FAQ、多主体汇总或无特定单一主体

3. `entity_code`：
   - 尽量提取标准股票代码（如 `600176.SH`、`000001.SZ`）或基金代码（如 `167501`）；若文档中未出现明确代码或属于法规/FAQ，返回空字符串 `""`，严禁凭空编造代码。

4. `entity_name`：
   - 提取最标准的简称或全称（基金须保留份额类别，如 `安信宝利债券LOF(D类)`；法规保留法规名称，如 `证券期货投资者适当性管理办法`）。

5. `report_year` 与 `covered_years`：
   - `report_year` 为文档归属年份（如 `2025年年度报告` 为 `2025`；无明确年份的法规/FAQ 填 `0`）；
   - `covered_years` 须收集文档前文及对比期中涉及的所有年份整数列表（例如 2025 年报常见近三年对比数据 `[2023, 2024, 2025]`），避免跨年检索时漏召回。
"""


def build_metadata_tag_prompt(
    file_name: str,
    text_sample: str,
    requested_category: str = "auto",
) -> str:
    """构造 `metadata_tag_node` 的用户输入提示词。"""
    sample = (text_sample or "").strip()[:6000]
    return (
        f"【原始文件名】：{file_name}\n"
        f"【用户预设分类】：{requested_category}\n"
        f"【文档前文样本】：\n{sample}\n\n"
        "请严格按照 Schema 输出 JSON 元数据。"
    )


TABLE_SUMMARY_SYSTEM_PROMPT = """你是金融文档检索索引专家。你的任务是将一张完整的金融/财务表格浓缩为 150~300 字的高信息密度中文检索摘要，用于向量检索与 BM25 关键词召回。

写作要求：
1. 必须在首句明确点出：主体名称（公司/基金/法规）、报告期/覆盖年份、表格主题名称（如“主要会计数据和财务指标”“合并利润表”“基金费率表”）；
2. 必须保留表格中的核心会计科目、关键指标名称、份额类别、货币单位（元/万元/亿元）或百分比口径；
3. 提炼最关键的 3~6 个核心数值或对比区间（严禁篡改或编造数字）；
4. 严禁自行心算原表未直接给出的同比增速、差额、合并求和或跨单位换算，仅忠实摘录原表中已明确出现的科目名、原始数值与原货币单位（如原表单位为“元”就直接按原值摘录）；
5. 使用客观平实的中文陈述，不要输出 Markdown 表格源码，不要使用“该表格展示了”之类的空洞废话，控制在 150~300 字以内。
"""


def build_table_summary_prompt(
    table_content: str,
    *,
    entity_name: str = "",
    report_year: int = 0,
    section_title: str = "",
    doc_category: str = "financial_report",
) -> str:
    """构造 `table_summary_and_split_node` 的表格摘要用户输入。"""
    year_str = str(report_year) if report_year and report_year > 0 else "未注明"
    return (
        f"【文档分类】：{doc_category}\n"
        f"【主体名称】：{entity_name or '未注明'}\n"
        f"【报告年份】：{year_str}\n"
        f"【所属章节】：{section_title or '未注明'}\n"
        f"【完整表格原文】：\n{table_content}\n\n"
        "请生成 150~300 字的高信息密度检索摘要："
    )


CHART_VLM_SYSTEM_PROMPT = """你是一名专业金融图表解析助手。请准确提取图片中的全部金融信息，生成清晰、结构化的中文描述，以便写入知识库用于精准检索与问答。

提取要求：
1. 明确图表类型（柱状图、折线图、饼图、走势对比图、股权结构图、流程图等）与图表标题；
2. 准确读取横纵坐标轴含义、时间区间、单位（元/万元/亿元/%）以及图例名称；
3. 尽可能完整地提取图上标注的关键数据点、极值、占比及核心变化趋势；
4. 若图片仅为公司 Logo、页眉页脚装饰、纯水印或无实质业务信息，请直接回复“无实质金融数据的装饰性图片”；
5. 严禁臆造图上未显示的数据，信息充分时可输出 150~400 字中文摘要。
"""

CHART_VLM_USER_PROMPT = "请解析这张金融文档插图，提取标题、坐标/单位、关键数值与变化趋势。"
