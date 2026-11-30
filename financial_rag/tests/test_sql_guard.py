"""T-05 单元测试：sqlglot 四重只读 SQL 安全审计器。"""

import pytest

from financial_rag.core.exceptions import SqlSecurityError
from financial_rag.tools.sql_guard import audit_sql, validate_and_sanitize_sql


class TestSqlGuardAllowedQueries:
    def test_ranking_query_injects_limit_100_when_missing(self) -> None:
        sql = (
            "SELECT stock_code, company_name, roe "
            "FROM fin_data.company_financial_metrics "
            "WHERE report_year = 2025 "
            "ORDER BY roe DESC"
        )
        res = audit_sql(sql)
        assert res.limit_injected is True
        assert res.limit_clamped is False
        assert res.is_pure_aggregate is False
        assert res.referenced_tables == ["fin_data.company_financial_metrics"]
        assert "LIMIT 100" in res.sanitized_sql.upper()

    def test_existing_valid_limit_is_preserved(self) -> None:
        sql = (
            "SELECT company_name, revenue, pe_ratio "
            "FROM fin_data.company_financial_metrics "
            "WHERE revenue_yoy > 20 AND pe_ratio < 20 "
            "ORDER BY revenue DESC LIMIT 5"
        )
        res = audit_sql(sql)
        assert res.limit_injected is False
        assert res.limit_clamped is False
        assert "LIMIT 5" in res.sanitized_sql.upper()

    def test_excessive_limit_is_clamped_to_max_limit(self) -> None:
        sql = "SELECT company_name FROM fin_data.company_financial_metrics LIMIT 99999"
        res = audit_sql(sql, max_limit=100)
        assert res.limit_clamped is True
        assert "LIMIT 100" in res.sanitized_sql.upper()

    def test_pure_aggregate_query_does_not_inject_limit(self) -> None:
        sql = (
            "SELECT COUNT(*) AS cnt, AVG(roe) AS avg_roe, MAX(revenue) AS max_rev "
            "FROM fin_data.company_financial_metrics WHERE report_year = 2025"
        )
        res = audit_sql(sql)
        assert res.is_pure_aggregate is True
        assert res.limit_injected is False
        assert "LIMIT" not in res.sanitized_sql.upper()

    def test_group_by_aggregate_and_window_function_inject_limit(self) -> None:
        sql_group = (
            "SELECT industry, AVG(roe) FROM fin_data.company_financial_metrics "
            "GROUP BY industry ORDER BY AVG(roe) DESC"
        )
        res_group = audit_sql(sql_group)
        assert res_group.is_pure_aggregate is False
        assert res_group.limit_injected is True
        assert "LIMIT 100" in res_group.sanitized_sql.upper()

        sql_window = (
            "SELECT company_name, SUM(revenue) OVER (PARTITION BY industry) "
            "FROM fin_data.company_financial_metrics"
        )
        res_win = audit_sql(sql_window)
        assert res_win.is_pure_aggregate is False
        assert res_win.limit_injected is True

    def test_cte_and_markdown_fences_and_union_are_allowed(self) -> None:
        sql = """```sql
        WITH ranked AS (
            SELECT stock_code, company_name, roe
            FROM fin_data.company_financial_metrics
            WHERE report_year = 2025
        )
        SELECT stock_code, company_name, roe FROM ranked ORDER BY roe DESC;
        ```"""
        res = audit_sql(sql)
        assert res.referenced_tables == ["fin_data.company_financial_metrics"]
        assert "LIMIT 100" in res.sanitized_sql.upper()

        union_sql = (
            "SELECT company_name, roe FROM fin_data.company_financial_metrics WHERE report_year = 2024 "
            "UNION ALL "
            "SELECT company_name, roe FROM fin_data.company_financial_metrics WHERE report_year = 2025"
        )
        sanitized = validate_and_sanitize_sql(union_sql)
        assert "LIMIT 100" in sanitized.upper()


class TestSqlGuardSecurityBlocking:
    @pytest.mark.parametrize(
        "malicious_sql",
        [
            # 1. 多语句分号注入
            "SELECT * FROM fin_data.company_financial_metrics; DROP TABLE fin_data.company_financial_metrics;",
            # 2. 直接 DDL 删除
            "DROP TABLE fin_data.company_financial_metrics",
            # 3. DML 删除
            "DELETE FROM fin_data.company_financial_metrics WHERE stock_code = '600176.SH'",
            # 4. DML 修改
            "UPDATE fin_data.company_financial_metrics SET revenue = 999999 WHERE stock_code = '600176.SH'",
            # 5. DML 插入
            "INSERT INTO fin_data.company_financial_metrics (stock_code, company_name, report_period, report_year) VALUES ('000001', 'A', '2025-12-31', 2025)",
            # 6. ALTER 表结构
            "ALTER TABLE fin_data.company_financial_metrics ADD COLUMN hack TEXT",
            # 7. TRUNCATE 清表
            "TRUNCATE TABLE fin_data.company_financial_metrics",
            # 8. COPY 导出/写文件
            "COPY fin_data.company_financial_metrics TO '/tmp/leak.csv'",
            # 9. CTE 内嵌修改（PostgreSQL 特有数据修改 CTE 攻击）
            "WITH del AS (DELETE FROM fin_data.company_financial_metrics RETURNING *) SELECT * FROM del",
            # 10. SELECT INTO 建表写库
            "SELECT * INTO fin_data.hacked_table FROM fin_data.company_financial_metrics",
            # 11. 访问 pg_catalog 系统表
            "SELECT * FROM pg_catalog.pg_tables",
            # 12. 访问 information_schema 元数据表
            "SELECT table_name FROM information_schema.tables",
            # 13. 未限定 Schema 访问 pg_ 系统表
            "SELECT usename FROM pg_user",
            # 14. 越权访问 fin_meta 注册表
            "SELECT * FROM fin_meta.doc_registry",
            # 15. 越权访问未知非授权表
            "SELECT * FROM public.users",
            # 16. 高危系统函数（延时盲注 / 读本地文件）
            "SELECT pg_sleep(10) FROM fin_data.company_financial_metrics",
            "SELECT pg_read_file('/etc/passwd')",
            # 17. 行锁拒绝服务
            "SELECT * FROM fin_data.company_financial_metrics FOR UPDATE",
            # 18. 空语句 / 仅注释
            "   -- only comment",
        ],
    )
    def test_malicious_or_unauthorized_sql_raises_security_error(self, malicious_sql: str) -> None:
        with pytest.raises(SqlSecurityError):
            validate_and_sanitize_sql(malicious_sql)
