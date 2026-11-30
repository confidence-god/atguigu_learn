-- ============================================================================
-- Financial RAG - PostgreSQL 初始化脚本（V1）
-- 在容器首次启动时由 docker-entrypoint-initdb.d 自动执行
-- 与 docs/DESIGN.md §3.1 严格对齐
-- ============================================================================

-- 1. 创建独立 Schema：
--    fin_meta: 存放文档注册表、公司主表、结构化表元数据目录
--    fin_data: 存放由 Excel/CSV 归一化导入的财务指标数据表
CREATE SCHEMA IF NOT EXISTS fin_meta;
CREATE SCHEMA IF NOT EXISTS fin_data;

-- 2. 创建专供 Text-to-SQL 查询使用的只读角色（安全隔离防 DROP/DELETE/UPDATE）
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'fin_readonly') THEN
        CREATE ROLE fin_readonly LOGIN PASSWORD 'FinRagReadOnly2026!';
    END IF;
END
$$;

-- 仅授予 fin_readonly 对 fin_data 和 fin_meta 的只读查询权限
REVOKE ALL ON SCHEMA public FROM fin_readonly;
GRANT USAGE ON SCHEMA fin_data TO fin_readonly;
GRANT USAGE ON SCHEMA fin_meta TO fin_readonly;

-- 确保后续通过 fin_admin 在 fin_data / fin_meta 新建的财务表，fin_readonly 自动拥有 SELECT 权限
ALTER DEFAULT PRIVILEGES IN SCHEMA fin_data GRANT SELECT ON TABLES TO fin_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA fin_meta GRANT SELECT ON TABLES TO fin_readonly;

-- 强制限制只读账号单条 SQL 最长执行时间为 5 秒，且默认只读事务
ALTER ROLE fin_readonly SET statement_timeout = '5000ms';
ALTER ROLE fin_readonly SET default_transaction_read_only = on;

-- 3. 文档注册与版本幂等表（用于 SHA-256 去重、泛化分类管理与修订版覆盖）
CREATE TABLE IF NOT EXISTS fin_meta.doc_registry (
    doc_id          VARCHAR(64) PRIMARY KEY,
    file_name       VARCHAR(512) NOT NULL,
    file_ext        VARCHAR(16) NOT NULL,
    file_hash       VARCHAR(64) NOT NULL UNIQUE,
    minio_object    VARCHAR(1024),
    doc_category    VARCHAR(32) NOT NULL DEFAULT 'financial_report', -- financial_report|fund_doc|policy|faq|risk_disclosure
    entity_type     VARCHAR(32) NOT NULL DEFAULT 'general',          -- company|fund|policy|general
    entity_code     VARCHAR(64) NOT NULL DEFAULT '',                 -- 股票/基金代码或政策文号（兼容原 company_code）
    entity_name     VARCHAR(256) NOT NULL DEFAULT '',                -- 实体标准名称（兼容原 company_name）
    report_year     SMALLINT NOT NULL DEFAULT 0,
    covered_years   SMALLINT[] NOT NULL DEFAULT '{}',
    status          VARCHAR(32) NOT NULL DEFAULT 'processing',       -- processing|completed|failed
    chunk_count     INTEGER NOT NULL DEFAULT 0,
    parent_count    INTEGER NOT NULL DEFAULT 0,
    error_message   TEXT DEFAULT '',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_doc_registry_cat_entity
    ON fin_meta.doc_registry (doc_category, entity_code, report_year);

-- 4. 金融公司实体标准主表（解决全称 / 简称 / 股票代码对齐问题）
CREATE TABLE IF NOT EXISTS fin_meta.company_master (
    company_code    VARCHAR(32) PRIMARY KEY,            -- 如 600176.SH / 600519.SH / 00700.HK
    full_name       VARCHAR(256) NOT NULL,              -- 如 中国巨石股份有限公司
    short_name      VARCHAR(128) NOT NULL,              -- 如 中国巨石
    aliases         JSONB NOT NULL DEFAULT '[]'::jsonb, -- 如 ["巨石", "600176"]
    industry        VARCHAR(128) DEFAULT '',
    market          VARCHAR(32) DEFAULT '',             -- A股 / 港股 / 美股
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Excel/CSV 结构化表元数据目录（供 Text-to-SQL 动态读取表语义与样例行）
CREATE TABLE IF NOT EXISTS fin_meta.table_catalog (
    table_name      VARCHAR(128) PRIMARY KEY,           -- 如 fin_data.company_financial_metrics
    doc_id          VARCHAR(64) REFERENCES fin_meta.doc_registry(doc_id) ON DELETE SET NULL,
    source_file     VARCHAR(512) NOT NULL DEFAULT '',
    sheet_name      VARCHAR(256) DEFAULT '',
    company_code    VARCHAR(32) DEFAULT '',
    company_name    VARCHAR(256) DEFAULT '',
    covered_years   SMALLINT[] NOT NULL DEFAULT '{}',
    currency_unit   VARCHAR(64) DEFAULT '亿元',         -- 金额统一单位说明（亿元）
    table_summary   TEXT DEFAULT '',                    -- 业务语义描述
    columns_schema  JSONB NOT NULL DEFAULT '[]'::jsonb, -- [{"col": "revenue", "cn": "营业总收入", "type": "NUMERIC", "unit": "亿元"}]
    sample_rows     JSONB NOT NULL DEFAULT '[]'::jsonb, -- 前 3 行样例供 LLM 写 SQL 参考
    row_count       INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_table_catalog_company
    ON fin_meta.table_catalog (company_code);

-- 6. V1 固定核心财务指标表（多公司横向排名 / 筛选 / 统计）
-- 防坑铁律：
--   (1) revenue / net_profit 强制统一换算为【亿元】，source_unit 仅作原始审计留痕；
--   (2) report_period 强制归一化为 YYYY-MM-DD，联合主键 (stock_code, report_period) 保障幂等 UPSERT。
CREATE TABLE IF NOT EXISTS fin_data.company_financial_metrics (
    stock_code      VARCHAR(32) NOT NULL,                 -- 股票代码，如 600176.SH 或 600176
    company_name    VARCHAR(128) NOT NULL,                -- 公司简称，如 中国巨石
    report_period   VARCHAR(16) NOT NULL,                 -- 强制归一化 YYYY-MM-DD（如 2025-12-31）
    report_year     SMALLINT NOT NULL,                    -- 由 report_period 前4位提取
    revenue         NUMERIC(20, 4),                       -- 营业总收入（强制统一换算为：亿元）
    revenue_yoy     NUMERIC(10, 4),                       -- 营收同比增长率（百分比数值，如 15.23 表示 15.23%）
    net_profit      NUMERIC(20, 4),                       -- 净利润/归母净利润（强制统一换算为：亿元）
    net_profit_yoy  NUMERIC(10, 4),                       -- 净利润同比增长率（百分比数值）
    roe             NUMERIC(10, 4),                       -- 净资产收益率（百分比数值）
    pe_ratio        NUMERIC(12, 4),                       -- 市盈率（倍）
    industry        VARCHAR(128) DEFAULT '',              -- 所属行业
    source_unit     VARCHAR(32) DEFAULT '亿元',           -- 原表金额单位（仅审计留痕，库内已统一为亿元）
    extra_metrics   JSONB NOT NULL DEFAULT '{}'::jsonb,   -- 未映射扩展列
    doc_id          VARCHAR(64) REFERENCES fin_meta.doc_registry(doc_id) ON DELETE CASCADE,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (stock_code, report_period)
);

CREATE INDEX IF NOT EXISTS idx_cfm_year_roe
    ON fin_data.company_financial_metrics (report_year, roe DESC);
CREATE INDEX IF NOT EXISTS idx_cfm_company_name
    ON fin_data.company_financial_metrics (company_name);
CREATE INDEX IF NOT EXISTS idx_cfm_doc_id
    ON fin_data.company_financial_metrics (doc_id);

-- 7. 建表完成后显式授予 fin_readonly 只读权限（确保所有已建表立即可读）
GRANT SELECT ON ALL TABLES IN SCHEMA fin_data TO fin_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA fin_meta TO fin_readonly;
