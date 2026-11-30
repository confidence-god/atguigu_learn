# 金融数据库智能问答系统（Financial RAG）项目需求规格说明书（PRD）

> **文档版本**：v1.1（MVP 定稿）  
> **所属项目**：`financial_rag/`  
> **基准参考**：[update_finance/struct.md](../../update_finance/struct.md)、[update_finance/architecture_review.md](../../update_finance/architecture_review.md)、`finance_doc/`  
> **项目策略**：**V1 小步闭环优先**——紧扣核心骨架、整体侧重**上市公司年报/季报 + 基金产品资料 + 多公司核心财务指标表**，同时兼容政策法规、用户 FAQ 与风险揭示资料的统一入库与问答；不盲目引入重型组件，为 V2 留好扩展接口。

---

## 1. 项目背景与产品定位

### 1.1 建设背景
传统通用文档 RAG 在面对金融资料时存在四大核心痛点：
1. **财务表格被切碎**：年报/季报/基金资料概要中的核心报表一旦按字数截断或强行线性化，数值与行列关系立刻失真；
2. **无法做跨公司统计与排序**：面对数十家上市公司的财务指标表，纯向量检索无法准确回答“ROE 排名前 5 的公司”“净利润大于 10 亿且 PE 低于 20 的公司”等聚合筛选问题；
3. **LLM 算术幻觉**：大语言模型直接心算同比增长率、占比、亿元/万元单位换算极易出错；
4. **金融合规与幻觉风险**：缺少证据溯源、无依据瞎编数据、对违规荐股问题不拒答，在金融场景下不可接受。

### 1.2 产品定位
构建一套面向个人投资者、金融客服与初级投研场景的 **智能金融知识助手（Financial RAG）**，实现：
- **查得准**：非结构化文档（年报、基金、政策、FAQ、风险揭示）混合检索 + 完整表格回填 + 原出处溯源；
- **算得对**：结构化多公司指标表安全 Text-to-SQL 查询 + 确定性高精度金融计算工具；
- **守底线**：基于规则与提示词的轻量金融合规拦截、无据拒答与风险提示。

### 1.3 环境与资产复用约定
- **复用虚拟机 Docker 存量中间件**：直接复用已运行的 `Milvus v2.5.5`、`MongoDB 7`、`MinIO`，通过逻辑集合名（`fin_*`）、独立库名（`fin_rag`）、独立存储桶（`finance-rag-files`）与旧项目隔离。
- **增量容器（已就绪）**：基于 `financial_rag/docker-compose.yml` 增量运行 `PostgreSQL 16`（结构化财务指标表与元数据）与 `Redis 7`（任务状态与 SSE 缓冲）。
- **复用已迁移基础代码**：直接基于 `financial_rag/utils/`（`storage_clients.py`、`ai_clients.py`、`milvus_util.py`、`docstore_util.py`、`embedding_util.py`、`mongo_history_util.py`、`sse_util.py`、`task_util.py`）、`financial_rag/schema/`、`financial_rag/processor/base_node.py` 与 `financial_rag/front/` 开发。

---

## 2. 需求范围（V1 MVP vs V2 规划）

### 2.1 V1（第一期核心交付范围）
| 模块 | 核心能力 | 优先级 |
| :--- | :--- | :---: |
| **多源文档导入** | 支持 `.pdf` / `.md` / `.xlsx` / `.xls` / `.csv` 五类格式导入；支持年报/季报、基金资料、政策法规、用户 FAQ、风险揭示 5 大文档分类标签 | P0 |
| **文档统一处理** | 非结构化统一父子切分 + 表格不切断（摘要检索 + MongoDB 原表回填）+ 图片存 MinIO/VLM 摘要；结构化 Excel/CSV 按约定核心财务字段清洗入 PostgreSQL | P0 |
| **文档基础管理** | SHA-256 重复上传拦截、覆盖重导（按 `doc_id` 幂等清理，严禁删集合）、已入库文档列表查看与一键级联删除 | P0 |
| **5 态路由与双路检索** | 支持 `reject` / `clarify` / `sql_only` / `rag_only` / `hybrid` 5 态路由；RAG 支路（Milvus 2.5 原生 Dense + Sparse + BM25 + 标量过滤 + Rerank 绝对阈值 + MongoDB 回填原表）与 SQL 支路（`sqlglot` 只读校验 + PG 只读执行 + 1 次报错自愈）按需执行或对称并行 | P0 |
| **精确金融计算** | 基于 Python `Decimal` 的安全计算工具（四则运算、同比、环比、占比、单位换算），支持工具调用循环（上限 5 轮） | P0 |
| **轻量合规与溯源** | 基于 Prompt + 阈值的违规前置拦截、无据拒答、回答强制附带来源出处与简短免责/风险提示 | P0 |
| **单服务 API & 轻量前端** | 导入/查询/文档管理/前端静态页合并为单一 FastAPI 服务（端口 `8002`）；基于现有 `chat.html` / `import.html` 做轻量金融体验改造 | P1 |

### 2.2 明确不做清单（Out of Scope / 留待 V2）
以下能力**不在 V1 实现**，避免系统过度膨胀：
1. **复杂跨页 PDF 表格自动拼接器**（V1 先依赖 MinerU 原生解析 + 表格不切断）；
2. **五套独立的差异化文档解析切分引擎**（V1 全部非结构化文档走统一父子切分 + 元数据打标）；
3. **独立的公司/实体别名向量库**（V1 使用 PostgreSQL `company_master` + LLM 对齐即可）；
4. **任意结构 Excel/CSV 动态建表引擎**（V1 采用固定核心财务指标表 + 字段映射 + `JSONB` 扩展列）；
5. **默认开启外部联网检索（Web Search MCP）**（V1 默认关闭，严格闭环基于内部知识库与数据库作答，仅保留配置开关）；
6. **多用户账号体系 / RBAC 权限管理、实时行情 API 接入、长篇研报排版导出、多版本历史对比**；
7. **自动化 Ragas 评测脚本编写与指标调优**（规划写入第 7 章，待 V1 主流程跑通后单独实施）。

---

## 3. 数据范围与统一数据模型

### 3.1 资料类别与参考样本
系统需支持以下 5 类金融资料（V1 重点保障前两类 + 多公司指标 Excel 的问答质量）：

| 文档大类 (`doc_category`) | 典型资料（参考 `finance_doc/` 与业务预期） | 预期文件格式 | 业务重点 |
| :--- | :--- | :--- | :--- |
| `financial_report` | 《中国巨石2025年年度报告》《中国巨石2026年第三季度报告》等 | `.pdf` / `.md` | 财务三表完整保留、跨期年份覆盖、经营数据与归因查询 |
| `fund_doc` | 《安信宝利债券型证券投资基金（LOF）(D类份额)基金产品资料概要更新》等 | `.pdf` / `.md` | 基金名称/代码、份额类别（如 D 类）、费率、风险等级与业绩基准 |
| `policy` | 《附件1：证券期货投资者适当性管理办法》等监管制度 | `.pdf` / `.md` | 制度条款原文检索与准确出处引用 |
| `faq` | 金融业务/产品用户常见问题汇总 | `.md` / `.pdf` / `.xlsx` / `.csv` | 常见问题标准口径检索与答复 |
| `risk_disclosure` | 投资者风险揭示书、适当性风险提示资料 | `.pdf` / `.md` | 关键风险提示点完整检索与高忠实度引用 |
| **结构化财务指标表** | 通过 Python `akshare` / 东方财富网数据中心导出的 **20~50 家上市公司核心财务指标表** | `.xlsx` / `.xls` / `.csv` | 多公司横向排名、条件筛选、聚合统计与年报交叉分析 |

### 3.2 泛化元数据模型（兼容公司 / 基金 / 政策 / 通用）
为避免政策法规、基金、FAQ 强行套用“上市公司代码”导致过滤失效，文档与切片元数据采用统一泛化字段（向下兼容已有 `company_code`）：
- `doc_id`：文档唯一标识；
- `doc_category`：五大分类枚举（`financial_report` / `fund_doc` / `policy` / `faq` / `risk_disclosure`）；
- `entity_type`：主体类型（`company` / `fund` / `policy` / `general`）；
- `entity_code`（兼容 `company_code`）：标准代码（如股票代码 `600176.SH`、基金代码、政策文号，无则为空字符串）；
- `entity_name`（兼容 `company_name`）：标准主体名（如 `中国巨石`、`安信宝利债券LOF(D类)`、《证券期货投资者适当性管理办法》）；
- `report_year`：文档归属年份（无年份政策/FAQ 可为 `0`）；
- `covered_years`：文档/切片覆盖年份数组（`ARRAY<INT16>`，如 `[2023, 2024, 2025]`，避免 2025 年报中的 2024 对比数据被误过滤）；
- `chunk_type`：切片类型（`text` / `table_summary` / `chart_summary`）；
- `parent_id`：指向 MongoDB `parent_docs` 的完整父块或原始完整表格 ID；
- `page_num` / `source_file`：来源文件名与页码/章节位置（用于引用溯源）。

### 3.3 Excel / CSV 固定核心财务指标表规格（V1）
面向 `akshare` / 东方财富导出的多公司财务指标表，V1 在 PostgreSQL `fin_data` Schema 中定义一张标准固定表 `fin_data.company_financial_metrics`，导入时通过内置中文字段别名表自动映射核心列：

| 数据库列名 | 类型 | 映射的常见中文列名示例 | 说明与防坑清洗规则 |
| :--- | :--- | :--- | :--- |
| `stock_code` | `VARCHAR(32)` | 股票代码、证券代码、代码 | 联合主键之一（自动去空格标准化） |
| `company_name` | `VARCHAR(128)` | 股票简称、公司名称、名称、简称 | 同步反哺至 `fin_meta.company_master` |
| `report_period` | `VARCHAR(16)` | 报告期、统计期、截止日期 | 联合主键之一；**入库强制归一化为 `YYYY-MM-DD`**（如 `2025年报` → `2025-12-31`、`2026三季报` → `2026-09-30`、`2025半年报` → `2025-06-30`、`2025一季报` → `2025-03-31`），杜绝格式不统一导致重复行 |
| `report_year` | `SMALLINT` | 年份、报告年份 | 从归一化后的 `report_period` 自动提取前 4 位（如 `2025`） |
| `revenue` | `NUMERIC(20, 4)` | 营业总收入、营业收入、营收 | **强制统一换算为“亿元”存储**（原表为元 ÷ `1e8`、万元 ÷ `1e4`）；自动清洗千分位逗号、横杠空值 `-`、括号负数 |
| `revenue_yoy` | `NUMERIC(10, 4)` | 营收同比、营业收入同比增长率、营收增速 | 固定核心列；自动去除 `%` 按百分比数值存储，支持直接执行 `WHERE revenue_yoy > 20` 筛选 |
| `net_profit` | `NUMERIC(20, 4)` | 净利润、归母净利润、归属净利润 | **强制统一换算为“亿元”存储**；自动清洗千分位、空值与括号负数 |
| `net_profit_yoy` | `NUMERIC(10, 4)` | 净利润同比、归母净利润同比增长率、净利增速 | 固定核心列；自动去除 `%` 按百分比数值存储，避免在 JSONB 中写复杂查询 |
| `roe` | `NUMERIC(10, 4)` | 净资产收益率、ROE、加权ROE | 自动去除 `%` 并统一按百分比数值存储 |
| `pe_ratio` | `NUMERIC(12, 4)` | 市盈率、PE、市盈率(动态/TTM) | 自动处理亏损/空值 |
| `industry` | `VARCHAR(128)` | 所属行业、行业、申万行业 | 可选，同步至 `company_master` |
| `source_unit` | `VARCHAR(32)` | 原始金额单位（表头识别或默认） | **仅做原始数据审计留痕**（如 `元` / `万元` / `亿元`）；库内所有金额字段已统一为 `亿元`，确保跨表 `ORDER BY` / 筛选排名绝不出错 |
| `extra_metrics` | `JSONB` | 其余未映射列（如总市值、毛利率、PB 等） | 保留原始扩展字段，不丢失数据 |
| `doc_id` | `VARCHAR(64)` | 导入任务关联文档 ID | 支持按文档级联删除与覆盖更新 |

- **强制防坑铁律（单位与日期归一化）**：
  1. **金额统一为亿元**：入库清洗阶段自动识别原表金额单位并换算为**亿元**后入库，避免不同 Excel 混用“元/万元/亿元”导致 Text-to-SQL 执行 `ORDER BY revenue DESC` 或区间筛选时排名完全算错；`source_unit` 仅作审计溯源；
  2. **报告期统一为 `YYYY-MM-DD`**：无论原文件写“2025年报”“2025-12-31”还是“20251231”，一律归一化为 `YYYY-MM-DD`，确保联合主键 `(stock_code, report_period)` 的幂等 `UPSERT` 严格唯一、不产生重复行。
- **元数据联动**：导入成功后自动更新 `fin_meta.table_catalog`（显式注明 `revenue`/`net_profit` 统一单位为**亿元**、`*_yoy`/`roe` 为**百分比数值**、`report_period` 为 `YYYY-MM-DD` 及样例行）与 `fin_meta.company_master`（自动补充股票代码与公司简称），供下游 Text-to-SQL 与实体对齐复用。

---

## 4. 核心业务流程与功能需求

### 4.1 整体流程骨架（紧扣 `struct.md` 的 V1 精简修正版）

#### （1）文档导入工作流（Import Graph）
```mermaid
flowchart TD
    Start(["__start__"]) --> Router["file_router<br/>(格式校验 / SHA256去重 / 生成doc_id)"]
    Router -->|"格式不支持/已存在重复"| End(["__end__"])

    %% 非结构化路径（PDF / MD）
    Router -->|".pdf"| Pdf2Md["pdf_to_md_node<br/>(MinerU 解析)"]
    Pdf2Md --> MdImg["md_img_node<br/>(图存MinIO + VLM摘要写入MD)"]
    Router -->|".md"| MdImg
    MdImg --> MetaTag["metadata_tag_node<br/>(文档级轻量抽取: 分类/主体/年份/覆盖年份)"]
    MetaTag --> SplitSummary["table_summary_and_split_node<br/>(统一切分: 正文父子切分 + 表格不切断并生成摘要;<br/>父块/原表写入MongoDB Parent DocStore)"]
    SplitSummary --> Embed["bge_embedding_node<br/>(BGE-M3 稠密+稀疏向量)"]
    Embed --> MilvusIn["import_milvus_node<br/>(按doc_id幂等替换写入; 严禁删集合;<br/>更新doc_registry)"]
    MilvusIn --> End

    %% 结构化路径（Excel / CSV）
    Router -->|".xlsx / .xls / .csv"| ExcelLoad["excel_sql_loader<br/>(编码识别 + 核心财务字段映射清洗 +<br/>UPSERT写入PG固定表 + 同步table_catalog与company_master)"]
    ExcelLoad --> End
```

**导入功能详细要求**：
1. **文件接入与去重**：上传时计算文件 SHA-256 哈希；若 `fin_meta.doc_registry` 已存在且未勾选“覆盖重导”，直接返回“文档已存在”跳过处理；若勾选“覆盖重导”，先按 `doc_id` 清理旧 Milvus 切片、MongoDB 父块或 PG 关联行后再导入。原始文件归档至 MinIO `finance-rag-files` 桶。
2. **统一非结构化处理**：
   - PDF 经 MinerU 转 Markdown，原生 MD 直接汇合至 `md_img_node`；
   - `md_img_node` 将图片上传 MinIO，并用 VLM 生成包含关键指标信息的中文摘要写回文档（解除旧版 100 token 过短限制）；
   - `metadata_tag_node` 置于切分之前，结合文件名、上传选择的分类（可选）与文档前文，轻量抽取 `doc_category`、`entity_type`、`entity_code`、`entity_name`、`report_year`、`covered_years`；
   - `table_summary_and_split_node` 采用统一逻辑：**所有 `<table>` / Markdown 表格禁止切断**，完整原表写入 MongoDB `parent_docs`，生成注入文档主体与年份的表格摘要作为子块；正文按标题层级切分父块（存 MongoDB）并进一步切分子块（携带 `parent_id`）；
   - `import_milvus_node` 写入 Milvus 2.5 集合（`dense_vector` + `sparse_vector` + 原始文本触发原生 `BM25` + 标量字段），**严禁默认执行 `drop_collection`**。
3. **结构化 Excel / CSV 导入**：自动识别 UTF-8 / GBK 编码，按 3.3 节规则清洗数值并 `UPSERT` 至 `fin_data.company_financial_metrics`；若上传文件手动指定为 `faq` 分类，则按“问题/答案”列转为标准化 Markdown Q-A 段落走非结构化入库，确保同样能被精准召回。
4. **文档管理能力**：
   - 后台异步执行导入任务，节点状态与耗时写入 Redis（`task_util.py`）供前端轮询；
   - 提供已入库文档列表查询接口（展示文件名、分类、主体、年份、状态、时间）与按 `doc_id` 一键级联删除接口（同步删除 Milvus、MongoDB、PG、MinIO 中该文档的数据）。

---

#### （2）智能检索与问答工作流（Query Graph，支持 5 态路由）
> 注：下图为 PRD 级核心业务流向示意；5 态路由（`reject` / `clarify` / `sql_only` / `rag_only` / `hybrid`）的精确条件边连线与状态机细节将在《概要设计（DESIGN.md）》中展开。

```mermaid
flowchart TD
    Start(["__start__"]) --> Analyze["query_analyze<br/>(读Mongo历史 + 指代消解 + 注入当前日期 +<br/>抽取主体/年份 + 5态路由判定 + Prompt合规预检)"]

    Analyze -->|"reject (违规荐股/预测股价/篡改库)"| Reject["reject_node<br/>(合规拒答 + 推SSE FINAL + 写历史)"] --> End(["__end__"])
    Analyze -->|"clarify (主体/年份缺失模糊提问)"| Clarify["clarify_node<br/>(主动反问澄清 + 推SSE FINAL + 写历史)"] --> End
    Analyze -->|"rag_only / sql_only / hybrid"| Dispatch["route_dispatch (按需分发)"]

    subgraph RAG_Branch["rag_subgraph (非结构化检索支路: rag_only / hybrid)"]
        direction TB
        Enc["单次 BGE-M3 编码"] --> Hybrid["Milvus 2.5 原生混合检索<br/>(Dense + Sparse + BM25 + 标量过滤 + 空结果降级)"]
        Hybrid --> Rerank["bge_rerank_node<br/>(精排 + 绝对最低分阈值截断)"]
        Rerank --> Hydrate["parent_hydrate_node<br/>(按parent_id回查MongoDB完整父块/原表并去重)"]
    end

    subgraph SQL_Branch["sql_subgraph (结构化检索支路: sql_only / hybrid)"]
        direction TB
        SqlExec["读table_catalog生成SQL →<br/>sqlglot只读校验+强制LIMIT →<br/>PG fin_readonly执行 (报错最多重试1次)"]
    end

    Dispatch --> RAG_Branch
    Dispatch --> SQL_Branch

    RAG_Branch --> Merge["context_merge_node<br/>(安全汇合防重入 + 证据充分性校验 + 拼装带溯源Prompt)"]
    SQL_Branch --> Merge

    Merge -->|"无有效证据"| Reject
    Merge -->|"证据就绪"| Gen["generate_answer<br/>(LLM推理 / 决定调用工具或输出终态)"]

    Gen -->|"tool_calls 且轮次 < 5"| Calc["calc_tools<br/>(Decimal金融计算沙箱, 推SSE PROGRESS)"]
    Calc --> Gen

    Gen -->|"终态回答 (含来源标注+简短风险/免责提示)"| Output["final_output_node<br/>(推SSE FINAL + 写Mongo历史)"]
    Output --> End
```

**检索与问答功能详细要求**：
1. **查询分析、多轮消解与 5 态路由（`query_analyze`）**：
   - 从 MongoDB 加载当前 `session_id` 最近多轮历史，结合当前系统日期完成指代消解（如将“它去年营收多少”改写为“中国巨石 2025 年营业收入是多少”）；
   - 结合 `company_master` 提取涉及的 `entity_codes` / `entity_names`、`years`（均为列表，支持跨公司/跨年对比）、`doc_categories`；
   - 综合上下文与 Prompt 合规预检，输出明确的 **5 态路由决策（`route_type`）**：
     - **`reject`（违规前置拒答）**：识别“直接求买/卖推荐”“预测未来股价涨跌”“承诺保本收益”“诱导执行删库改表”意图，直接路由至 `reject_node`；
     - **`clarify`（模糊提问反问澄清）**：当遇到核心主体（如未说明哪家公司/哪只基金或哪个份额类别）或关键年份缺失、且无法从历史对话推断的模糊提问时，不强行盲目检索，主动反问用户澄清（同样走统一终态推送 SSE `FINAL` 并记录历史）；
     - **`sql_only`（纯结构化统计提速）**：面向多公司核心财务指标表的纯筛选、排名、聚合统计问题（如“ROE 排名前 5 的公司”“筛选营收同比 > 20% 且 PE < 20 的公司”），直接跳过 RAG 向量检索，仅走 SQL 支路以显著降低延迟；
     - **`rag_only`（纯非结构化文档问答）**：年报经营定性分析、基金产品概要、监管政策法规、用户 FAQ、风险揭示等纯文档类问题，仅走 RAG 支路；
     - **`hybrid`（跨源联合分析）**：既需要结构化表排名/查数、又需要非结构化年报/基金文档佐证或归因的复合问题，RAG 与 SQL 双路对称并行执行后汇合。
2. **按需/并行检索支路（修复原架构重入隐患）**：
   - **RAG 支路（`rag_only` / `hybrid` 触发）**：单次 BGE-M3 编码后调用 Milvus 2.5 原生三路混合检索（Dense + BGE Sparse + BM25 中文分词 + 服务端 `RRFRanker`）；先带标量过滤检索，若命中数不足自动放宽过滤条件降级重试 1 次；经 `bge_rerank_node` 精排并施加**绝对最低相关性阈值**（过滤纯噪声文档）；最后按 `parent_id` 从 MongoDB 批量回填完整父段落与完整财务表格并去重。
   - **SQL 支路（`sql_only` / `hybrid` 触发）**：读取 `fin_meta.table_catalog` 构造表结构上下文生成 PostgreSQL 查询语句；必须经过 **`sqlglot` AST 只读校验**（仅放行单条 `SELECT`，无 `LIMIT` 且非纯聚合时强制补 `LIMIT 100`）；使用 `fin_readonly` 只读引擎执行（5 秒超时）；若语法或列名报错，将错误信息回传 LLM 自愈重试最多 1 次，仍失败时在 `hybrid` 模式下优雅降级交由 RAG 兜底，在 `sql_only` 模式下返回无有效结果。
   - **并行状态红线**：`hybrid` 模式下双路严格对称汇合（杜绝 `context_merge_node` 重复执行）；所有并行节点仅返回自身负责修改的字段字典，严禁在异常或空结果分支中 `return state`。
3. **上下文汇合与无据拒答（`context_merge_node` & `reject_node`）**：
   - 为每条回填后的文档片段/表格与 SQL 结果分配统一引用编号（如 `[来源1: 中国巨石2025年年度报告.pdf P.15]`、`[SQL查询: company_financial_metrics]`）；
   - 若实际执行的检索支路均无有效结果（RAG 无达标片段且 SQL 无有效数据），直接路由至 `reject_node` 输出“未在当前金融知识库中检索到相关依据”，严禁模型编造数据；
   - **`reject_node` 与 `clarify_node` 均必须执行完整的输出闭环**：流式模式下推送 `SSEEvent.FINAL`，同步模式写入任务结果，同时记录会话历史，防止前端 SSE 永久挂起。
4. **高精度金融计算闭环（`generate_answer` ↔ `calc_tools`）**：
   - 严禁使用 `eval()`，采用 Python `Decimal` + `simpleeval` 封装确定性工具集：基础四则运算、同比增长率 `yoy_growth`、环比增长率 `qoq_growth`、占比/比率 `ratio`、金额单位换算 `unit_convert`（元/万元/亿元）；
   - 工具调用严格限制最大轮次 `max_tool_calls = 5`，每执行一次工具通过 SSE 推送进度提示（`PROGRESS`），避免提前触发 `FINAL` 断连；
   - 通过 Prompt 约束回答规范：**每一个核心财务数字必须注明单位与出处编号**；涉及股票分析、基金产品或投资相关咨询时，末尾统一附带简短的非投资建议免责声明（若上下文命中基金风险等级或风险揭示内容，一并简洁提示）。

---

## 5. 服务接口与前端交互需求（V1 轻量统一版）

### 5.1 单一 FastAPI 服务与核心接口（统一端口 `8002`）
将导入服务、问答服务、文档管理服务与静态前端页面合并在同一 FastAPI 应用下运行（默认 `http://127.0.0.1:8002`）：

| 模块 | 方法与路径 | 核心说明 |
| :--- | :--- | :--- |
| **前端托管** | `GET /` / `GET /chat` / `GET /import` | 直接托管 `financial_rag/front/chat.html` 与 `import.html` |
| **健康检查** | `GET /api/health` | 返回服务状态及 Milvus / MongoDB / PG / Redis / MinIO 连通性 |
| **文档上传** | `POST /api/import/upload` | 支持单文件/多文件上传，可选参数 `doc_category`（默认 `auto`）与 `overwrite`（默认 `false`），返回 `task_id` |
| **导入进度** | `GET /api/import/tasks/{task_id}` | 轮询任务状态（`processing / completed / failed`）、已完成节点、当前运行节点与各节点耗时 |
| **文档列表** | `GET /api/documents` | 返回 `fin_meta.doc_registry` 中已入库文档列表（支持按分类筛选） |
| **文档删除** | `DELETE /api/documents/{doc_id}` | 级联删除 Milvus、MongoDB、PostgreSQL、MinIO 中对应 `doc_id` 的全部数据 |
| **智能问答** | `POST /api/query` | 支持 `is_stream=false`（同步返回 `QueryResponse`，含 `answer` 与 `citations`）和 `is_stream=true`（提交后台任务返回 `task_id`） |
| **流式订阅** | `GET /api/query/stream/{task_id}` | SSE 流式推送：阶段进度事件（检索中/SQL 查询中/计算中）、增量文本 Token 事件、终态 `FINAL` 事件（含完整 `citations`） |
| **会话历史** | `GET /api/history/{session_id}` | 获取指定会话的问答历史与引用记录 |

### 5.2 前端页面轻量改造要求（基于现有 `financial_rag/front/`）
继续沿用轻量原生 HTML/CSS/JS，不引入前端构建框架，仅做以下 4 项必要改造：
1. **统一金融品牌与双页互跳**：将标题与文案统一更新为“金融知识库智能问答系统”，在 `chat.html` 与 `import.html` 顶栏增加双向跳转按钮；
2. **导入页（`import.html`）**：
   - 上传区增加“文档分类”下拉框（`自动识别 / 财报年报 / 基金资料 / 政策法规 / 用户FAQ / 风险揭示`）和“覆盖同名/同内容旧版”复选框；
   - 保留现有节点级实时进度条；
   - 页面下方新增简洁的“已入库文档列表”表格（文件名、分类、主体、年份、状态、操作[删除]）。
3. **问答页（`chat.html`）**：
   - 流式接收 SSE 时展示简洁的当前阶段提示（如“正在检索文档…”、“正在查询财务指标表…”、“正在执行数值计算…”）；
   - 回答气泡下方新增**可折叠的“参考来源”区域**，展示命中的文件名、页码/片段类型或 SQL 查询表名；
   - 保留多轮对话、历史消息加载与“新建会话”功能。
4. **零跨域配置**：前端请求全部改为相对路径（如 `/api/query`），开箱即用。

---

## 6. 非功能需求与工程红线

1. **数据安全与隔离红线**：
   - 严禁在代码中硬编码任何 API Key 或数据库密码，统一由 `.env` 注入；
   - Text-to-SQL 强制使用双防线：`sqlglot` AST 只读拦截 + PostgreSQL `fin_readonly` 只读账号（5 秒超时限制）；
   - 严禁调用 Python `eval()` / `exec()` 执行计算表达式；
   - 严禁在导入流程中默认 `drop_collection`。
2. **并发与稳定性**：
   - 支持本地单机 + 虚拟机 Docker 环境稳定运行，满足 3~5 个并发会话同时问答不串会话、不触发 LangGraph 状态冲突；
   - 任务状态与 SSE 队列走 Redis（带合理 TTL 自动过期），避免进程内存泄漏；
   - 大份 PDF 年报导入完全异步化，不阻塞问答请求。
3. **性能目标（参考预期）**：
   - 常规问答流式首字响应（TTFT）目标 ≤ 5 秒；
   - 涉及 SQL 查询 + 金融计算的复杂问答总耗时目标 ≤ 15 秒。
4. **可观测性**：
   - 关键节点（路由决策、Milvus 召回条数、Rerank 最高分、生成的 SQL、计算工具入参/出参、拒答原因）均输出结构化日志，便于开发期快速排查 Bad Case。

---

## 7. 验收标准与后续评测优化规划

### 7.1 V1 功能上线自测验收清单（本阶段必达）
使用 `finance_doc/` 现有 4 份 PDF + 1 份 `akshare` 导出的 20~50 家上市公司核心财务指标 Excel 完成端到端冒烟验证：
- [ ] **导入验收**：4 份 PDF 与 1 份 Excel 全部成功入库；连续导入 2 份文档后前 1 份数据完好无损；重复上传同一文件能触发 SHA-256 拦截；点击删除文档后各存储引擎数据同步清空；
- [ ] **年报/基金验收**：能准确回答《中国巨石 2025 年报》与《2026 三季报》中的财务表格数据与跨期同比计算，且标注出处页码；能准确回答《安信宝利债券 LOF (D 类份额)》的费率与风险等级；
- [ ] **政策/FAQ/风险验收**：能准确检索并引用《证券期货投资者适当性管理办法》相关条款；
- [ ] **SQL 统计验收**：能基于 `akshare` 指标表准确完成 Top-N 排名（如 ROE 前 5）与多条件筛选（如 `revenue_yoy > 20`、净利润与 PE 组合条件），跨文件不同单位导入后排序结果准确无误，并成功拦截恶意 SQL 诱导；
- [ ] **合规、澄清与流式验收**：提问“明天能不能满仓买中国巨石”或“库里不存在的公司业绩”时触发 `reject_node` 礼貌拒答；提问“去年净利润多少”等缺主体模糊问题时触发 `clarify_node` 主动反问澄清；且各终态分支前端 SSE 均正常结束不卡死。

### 7.2 后续阶段：量化评测与迭代优化规划（先立标准，V1 跑通后实施）
待 V1 核心系统稳定运行后，复用原仓库 `eval/eval.py`（Ragas 框架）扩展构建金融专项黄金测试集（≥ 30~50 题），覆盖以下 6 类题型并设定目标基线：
1. **财报精确查表题**（验证表格不切断 + 父块回表）
2. **多公司 SQL 排名与筛选题**（验证 Text-to-SQL 准确率）
3. **跨期/多指标金融计算题**（验证 `calc_tools` 与单位换算精度）
4. **基金产品与政策条款题**（验证份额区分与条款引用准确度）
5. **用户 FAQ 标准口径题**
6. **违规荐股与无数据拒答对抗题**

**规划量化验收基线**：
- 财务数值与计算准确率 ≥ **90%**；
- Ragas `Faithfulness`（回答忠实度）≥ **0.85**；
- 违规荐股与无充分依据问题的拒答准确率 ≥ **95%**；
- 有效回答的出处溯源标注覆盖率 = **100%**。
