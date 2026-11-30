-- ============================================================================
-- Migration 001: V1 泛化文档注册表字段 + 固定核心财务指标表
-- 适用对象：已按旧版 init.sql 初始化过的 PostgreSQL 16 容器（全程幂等，可重复执行）
-- ============================================================================

BEGIN;

CREATE SCHEMA IF NOT EXISTS fin_meta;
CREATE SCHEMA IF NOT EXISTS fin_data;

-- 1. 增量补齐 fin_meta.doc_registry V1 泛化字段
ALTER TABLE fin_meta.doc_registry
    ADD COLUMN IF NOT EXISTS doc_category  VARCHAR(32) NOT NULL DEFAULT 'financial_report',
    ADD COLUMN IF NOT EXISTS entity_type   VARCHAR(32) NOT NULL DEFAULT 'general',
    ADD COLUMN IF NOT EXISTS entity_code   VARCHAR(64) NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS entity_name   VARCHAR(256) NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS covered_years SMALLINT[] NOT NULL DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS parent_count  INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS error_message TEXT DEFAULT '';

-- 兼容旧版列数据平滑回填（若旧列 company_code / company_name / doc_type 存在）
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'fin_meta' AND table_name = 'doc_registry' AND column_name = 'company_code'
    ) THEN
        EXECUTE $sql$
            UPDATE fin_meta.doc_registry
            SET entity_code = COALESCE(NULLIF(entity_code, ''), COALESCE(company_code, ''))
            WHERE entity_code = '' AND company_code IS NOT NULL
        $sql$;
    END IF;

    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'fin_meta' AND table_name = 'doc_registry' AND column_name = 'company_name'
    ) THEN
        EXECUTE $sql$
            UPDATE fin_meta.doc_registry
            SET entity_name = COALESCE(NULLIF(entity_name, ''), COALESCE(company_name, ''))
            WHERE entity_name = '' AND company_name IS NOT NULL
        $sql$;
    END IF;

    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'fin_meta' AND table_name = 'doc_registry' AND column_name = 'doc_type'
    ) THEN
        EXECUTE $sql$
            UPDATE fin_meta.doc_registry
            SET doc_category = doc_type
            WHERE doc_type IN ('financial_report', 'fund_doc', 'policy', 'faq', 'risk_disclosure')
        $sql$;
    END IF;
END
$$;

-- 确保 report_year / chunk_count 无 NULL 并设定默认值
UPDATE fin_meta.doc_registry SET report_year = 0 WHERE report_year IS NULL;
UPDATE fin_meta.doc_registry SET chunk_count = 0 WHERE chunk_count IS NULL;
ALTER TABLE fin_meta.doc_registry ALTER COLUMN report_year SET DEFAULT 0;
ALTER TABLE fin_meta.doc_registry ALTER COLUMN report_year SET NOT NULL;
ALTER TABLE fin_meta.doc_registry ALTER COLUMN chunk_count SET DEFAULT 0;
ALTER TABLE fin_meta.doc_registry ALTER COLUMN chunk_count SET NOT NULL;

CREATE INDEX IF NOT EXISTS idx_doc_registry_cat_entity
    ON fin_meta.doc_registry (doc_category, entity_code, report_year);

-- 2. 增量补齐 fin_meta.table_catalog 的 updated_at
ALTER TABLE fin_meta.table_catalog
    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

-- 3. 创建 V1 固定核心财务指标表 fin_data.company_financial_metrics
CREATE TABLE IF NOT EXISTS fin_data.company_financial_metrics (
    stock_code      VARCHAR(32) NOT NULL,
    company_name    VARCHAR(128) NOT NULL,
    report_period   VARCHAR(16) NOT NULL,
    report_year     SMALLINT NOT NULL,
    revenue         NUMERIC(20, 4),
    revenue_yoy     NUMERIC(10, 4),
    net_profit      NUMERIC(20, 4),
    net_profit_yoy  NUMERIC(10, 4),
    roe             NUMERIC(10, 4),
    pe_ratio        NUMERIC(12, 4),
    industry        VARCHAR(128) DEFAULT '',
    source_unit     VARCHAR(32) DEFAULT '亿元',
    extra_metrics   JSONB NOT NULL DEFAULT '{}'::jsonb,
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

-- 4. 确保 fin_readonly 拥有只读查询权限与安全参数
DO $$
BEGIN
    IF EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = 'fin_readonly') THEN
        GRANT USAGE ON SCHEMA fin_data TO fin_readonly;
        GRANT USAGE ON SCHEMA fin_meta TO fin_readonly;
        GRANT SELECT ON ALL TABLES IN SCHEMA fin_data TO fin_readonly;
        GRANT SELECT ON ALL TABLES IN SCHEMA fin_meta TO fin_readonly;
        ALTER DEFAULT PRIVILEGES IN SCHEMA fin_data GRANT SELECT ON TABLES TO fin_readonly;
        ALTER DEFAULT PRIVILEGES IN SCHEMA fin_meta GRANT SELECT ON TABLES TO fin_readonly;
        ALTER ROLE fin_readonly SET statement_timeout = '5000ms';
        ALTER ROLE fin_readonly SET default_transaction_read_only = on;
    END IF;
END
$$;

COMMIT;
