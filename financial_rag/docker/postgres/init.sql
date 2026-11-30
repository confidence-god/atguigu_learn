-- ============================================================================
-- Financial RAG - PostgreSQL 初始化脚本
-- 在容器首次启动时由 docker-entrypoint-initdb.d 自动执行
-- ============================================================================

-- 1. 创建独立 Schema：
--    fin_meta: 存放文档注册表、公司主表、Excel/CSV 表结构目录
--    fin_data: 存放由 Excel/CSV 动态导入的财务明细数据表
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
GRANT SELECT ON ALL TABLES IN SCHEMA fin_data TO fin_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA fin_meta TO fin_readonly;

-- 确保后续通过 fin_admin 在 fin_data / fin_meta 新建的财务表，fin_readonly 自动拥有 SELECT 权限
ALTER DEFAULT PRIVILEGES IN SCHEMA fin_data GRANT SELECT ON TABLES TO fin_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA fin_meta GRANT SELECT ON TABLES TO fin_readonly;

-- 强制限制只读账号单条 SQL 最长执行时间为 5 秒，防止慢查询拖垮数据库
ALTER ROLE fin_readonly SET statement_timeout = '5000ms';
ALTER ROLE fin_readonly SET default_transaction_read_only = on;

-- 3. 文档注册与版本幂等表（用于 SHA256 去重与修订版覆盖）
CREATE TABLE IF NOT EXISTS fin_meta.doc_registry (
    doc_id          VARCHAR(64) PRIMARY KEY,
    file_name       VARCHAR(512) NOT NULL,
    file_ext        VARCHAR(16) NOT NULL,
    file_hash       VARCHAR(64) NOT NULL UNIQUE,
    minio_object    VARCHAR(1024),
    company_code    VARCHAR(32),
    company_name    VARCHAR(256),
    report_year     SMALLINT,
    doc_type        VARCHAR(64),
    status          VARCHAR(32) NOT NULL DEFAULT 'processing',
    chunk_count     INTEGER DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_doc_registry_company_year
    ON fin_meta.doc_registry (company_code, report_year);

-- 4. 金融公司实体标准主表（解决全称 / 简称 / 股票代码对齐问题）
CREATE TABLE IF NOT EXISTS fin_meta.company_master (
    company_code    VARCHAR(32) PRIMARY KEY,        -- 如 600519.SH / 00700.HK / AAPL
    full_name       VARCHAR(256) NOT NULL,          -- 如 贵州茅台酒股份有限公司
    short_name      VARCHAR(128) NOT NULL,          -- 如 贵州茅台
    aliases         JSONB NOT NULL DEFAULT '[]'::jsonb, -- 如 ["茅台", "600519", "Kweichow Moutai"]
    industry        VARCHAR(128),
    market          VARCHAR(32),                    -- A股 / 港股 / 美股
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 5. Excel/CSV 结构化表元数据目录（供 Text-to-SQL 动态检索相关表 Schema）
CREATE TABLE IF NOT EXISTS fin_meta.table_catalog (
    table_name      VARCHAR(128) PRIMARY KEY,       -- fin_data 下的实际物理表名
    doc_id          VARCHAR(64) REFERENCES fin_meta.doc_registry(doc_id) ON DELETE CASCADE,
    source_file     VARCHAR(512) NOT NULL,
    sheet_name      VARCHAR(256),
    company_code    VARCHAR(32),
    company_name    VARCHAR(256),
    covered_years   SMALLINT[] DEFAULT '{}',
    currency_unit   VARCHAR(64),                    -- 如 人民币万元 / 亿元
    table_summary   TEXT,                           -- 业务语义描述
    columns_schema  JSONB NOT NULL DEFAULT '[]'::jsonb, -- [{"col": "revenue", "cn": "营业收入", "type": "NUMERIC", "unit": "万元"}]
    sample_rows     JSONB NOT NULL DEFAULT '[]'::jsonb, -- 前 3 行样例供 LLM 写 SQL 参考
    row_count       INTEGER DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_table_catalog_company
    ON fin_meta.table_catalog (company_code);
