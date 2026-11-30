"""T-01 单元测试：PostgreSQL 固定表 DDL 契约与 PGRepository DAO 离线测试。"""

from contextlib import contextmanager
from decimal import Decimal
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pytest

from financial_rag.core.exceptions import PostgresError
from financial_rag.storage.pg_repository import DEFAULT_METRICS_TABLE, PGRepository


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INIT_SQL_PATH = PROJECT_ROOT / "docker" / "postgres" / "init.sql"
MIGRATION_001_PATH = PROJECT_ROOT / "docker" / "postgres" / "migrations" / "001_v1_metrics_and_meta.sql"


class _FakeRow:
    def __init__(self, data: Dict[str, Any]) -> None:
        self._mapping = data


class _FakeResult:
    def __init__(
        self,
        *,
        rows: Optional[List[Dict[str, Any]]] = None,
        scalar_value: Any = None,
        rowcount: int = 1,
    ) -> None:
        self._rows = [_FakeRow(r) for r in (rows or [])]
        self._scalar_value = scalar_value
        self.rowcount = rowcount

    def fetchone(self) -> Optional[_FakeRow]:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> List[_FakeRow]:
        return list(self._rows)

    def scalar(self) -> Any:
        return self._scalar_value


class _FakeConnection:
    def __init__(self, engine: "_FakeEngine") -> None:
        self._engine = engine

    def execute(self, statement: Any, parameters: Any = None) -> _FakeResult:
        sql_text = str(statement)
        self._engine.executed.append((sql_text, parameters))
        if self._engine.raise_error is not None:
            raise self._engine.raise_error
        return self._engine.next_result


class _FakeEngine:
    def __init__(
        self,
        next_result: Optional[_FakeResult] = None,
        raise_error: Optional[Exception] = None,
    ) -> None:
        self.executed: List[Tuple[str, Any]] = []
        self.next_result = next_result or _FakeResult()
        self.raise_error = raise_error

    @contextmanager
    def begin(self):
        yield _FakeConnection(self)

    @contextmanager
    def connect(self):
        yield _FakeConnection(self)


# =============================================================================
# 1. DDL 与增量迁移脚本契约验证
# =============================================================================


class TestPostgresDDLContracts:
    def test_init_sql_contains_v1_tables_and_readonly_grants(self) -> None:
        sql = INIT_SQL_PATH.read_text(encoding="utf-8")

        # 泛化 doc_registry 字段
        for col in [
            "doc_category",
            "entity_type",
            "entity_code",
            "entity_name",
            "covered_years",
            "parent_count",
            "error_message",
        ]:
            assert col in sql, f"init.sql 缺少 doc_registry 字段: {col}"

        # V1 固定核心财务指标表关键字段与联合主键
        assert "fin_data.company_financial_metrics" in sql
        for col in [
            "stock_code",
            "company_name",
            "report_period",
            "report_year",
            "revenue",
            "revenue_yoy",
            "net_profit",
            "net_profit_yoy",
            "roe",
            "pe_ratio",
            "source_unit",
            "extra_metrics",
            "PRIMARY KEY (stock_code, report_period)",
        ]:
            assert col in sql, f"init.sql 缺少 company_financial_metrics 定义: {col}"

        # 只读角色权限与安全超时
        assert "GRANT SELECT ON ALL TABLES IN SCHEMA fin_data TO fin_readonly" in sql
        assert "GRANT SELECT ON ALL TABLES IN SCHEMA fin_meta TO fin_readonly" in sql
        assert "default_transaction_read_only = on" in sql
        assert "statement_timeout = '5000ms'" in sql

    def test_migration_001_is_idempotent_and_complete(self) -> None:
        assert MIGRATION_001_PATH.exists(), "缺少迁移脚本 001_v1_metrics_and_meta.sql"
        sql = MIGRATION_001_PATH.read_text(encoding="utf-8")

        assert "ADD COLUMN IF NOT EXISTS doc_category" in sql
        assert "ADD COLUMN IF NOT EXISTS covered_years" in sql
        assert "CREATE TABLE IF NOT EXISTS fin_data.company_financial_metrics" in sql
        assert "PRIMARY KEY (stock_code, report_period)" in sql
        assert "GRANT SELECT ON ALL TABLES IN SCHEMA fin_data TO fin_readonly" in sql


# =============================================================================
# 2. PGRepository DAO 离线单元测试
# =============================================================================


class TestDocRegistryDAO:
    def test_upsert_doc_registry_success_and_compat_fields(self) -> None:
        returned = {
            "doc_id": "doc_001",
            "file_name": "中国巨石2025年年度报告.pdf",
            "doc_category": "financial_report",
            "entity_code": "600176.SH",
            "entity_name": "中国巨石",
            "covered_years": [2023, 2024, 2025],
            "status": "processing",
        }
        engine = _FakeEngine(next_result=_FakeResult(rows=[returned]))
        repo = PGRepository(engine=engine)

        res = repo.upsert_doc_registry(
            {
                "doc_id": "doc_001",
                "file_name": "中国巨石2025年年度报告.pdf",
                "file_ext": ".pdf",
                "file_hash": "a" * 64,
                "company_code": "600176.SH",
                "company_name": "中国巨石",
                "report_year": 2025,
                "covered_years": [2023, "2024", 2025, 2025],
            }
        )

        assert res["doc_id"] == "doc_001"
        sql, params = engine.executed[0]
        assert "INSERT INTO fin_meta.doc_registry" in sql
        assert "ON CONFLICT (doc_id) DO UPDATE" in sql
        assert params["entity_code"] == "600176.SH"
        assert params["entity_name"] == "中国巨石"
        assert params["covered_years"] == [2023, 2024, 2025]

    def test_upsert_doc_registry_missing_required_raises_value_error(self) -> None:
        repo = PGRepository(engine=_FakeEngine())
        with pytest.raises(ValueError, match="必填字段缺失"):
            repo.upsert_doc_registry({"doc_id": "doc_001", "file_name": "a.pdf"})

    def test_list_docs_with_filters(self) -> None:
        engine = _FakeEngine(next_result=_FakeResult(rows=[{"doc_id": "d1"}, {"doc_id": "d2"}]))
        repo = PGRepository(engine=engine)

        docs = repo.list_docs(doc_category="fund_doc", status="completed", limit=10, offset=5)
        assert len(docs) == 2
        sql, params = engine.executed[0]
        assert "doc_category = :doc_category" in sql
        assert "status = :status" in sql
        assert params == {"doc_category": "fund_doc", "status": "completed", "limit": 10, "offset": 5}

    def test_update_doc_status_partial_fields(self) -> None:
        engine = _FakeEngine(next_result=_FakeResult(rowcount=1))
        repo = PGRepository(engine=engine)

        updated = repo.update_doc_status(
            "doc_001",
            "completed",
            chunk_count=128,
            parent_count=24,
            covered_years=[2024, 2025],
        )
        assert updated is True
        sql, params = engine.executed[0]
        assert "UPDATE fin_meta.doc_registry SET" in sql
        assert "chunk_count = :chunk_count" in sql
        assert "parent_count = :parent_count" in sql
        assert "covered_years = :covered_years" in sql
        assert "error_message =" not in sql
        assert params["chunk_count"] == 128
        assert params["parent_count"] == 24
        assert params["covered_years"] == [2024, 2025]

    def test_get_and_delete_doc_registry(self) -> None:
        engine = _FakeEngine(next_result=_FakeResult(rows=[{"doc_id": "doc_1"}], rowcount=1))
        repo = PGRepository(engine=engine)

        assert repo.get_doc_by_hash("") is None
        assert repo.get_doc_by_id("") is None
        assert repo.get_doc_by_hash("abc")["doc_id"] == "doc_1"
        assert repo.get_doc_by_id("doc_1")["doc_id"] == "doc_1"
        assert repo.delete_doc_registry("doc_1") == 1
        assert repo.delete_doc_registry("") == 0


class TestCompanyAndCatalogDAO:
    def test_upsert_companies_batch_and_empty(self) -> None:
        engine = _FakeEngine()
        repo = PGRepository(engine=engine)

        assert repo.upsert_companies([]) == 0
        assert len(engine.executed) == 0

        count = repo.upsert_companies(
            [
                {
                    "stock_code": "600176.SH",
                    "company_name": "中国巨石",
                    "aliases": ["巨石", "600176"],
                    "industry": "玻璃玻纤",
                },
                {
                    "company_code": "600519.SH",
                    "short_name": "贵州茅台",
                    "full_name": "贵州茅台酒股份有限公司",
                },
            ]
        )
        assert count == 2
        sql, params = engine.executed[0]
        assert "INSERT INTO fin_meta.company_master" in sql
        assert "ON CONFLICT (company_code) DO UPDATE" in sql
        assert len(params) == 2
        assert params[0]["company_code"] == "600176.SH"
        assert json.loads(params[0]["aliases"]) == ["巨石", "600176"]
        assert params[1]["full_name"] == "贵州茅台酒股份有限公司"

    def test_upsert_and_get_table_catalog_with_decimal_samples(self) -> None:
        engine = _FakeEngine(
            next_result=_FakeResult(rows=[{"table_name": DEFAULT_METRICS_TABLE, "row_count": 30}])
        )
        repo = PGRepository(engine=engine)

        repo.upsert_table_catalog(
            {
                "table_name": DEFAULT_METRICS_TABLE,
                "doc_id": "doc_excel_1",
                "source_file": "listed_companies_2025.xlsx",
                "covered_years": [2024, 2025],
                "currency_unit": "亿元",
                "table_summary": "多公司核心财务指标表，金额统一亿元",
                "columns_schema": [{"col": "revenue", "cn": "营业总收入", "unit": "亿元"}],
                "sample_rows": [{"stock_code": "600176.SH", "revenue": Decimal("158.5600")}],
                "row_count": 30,
            }
        )

        sql, params = engine.executed[0]
        assert "INSERT INTO fin_meta.table_catalog" in sql
        assert "ON CONFLICT (table_name) DO UPDATE" in sql
        parsed_samples = json.loads(params["sample_rows"])
        assert parsed_samples[0]["revenue"] == pytest.approx(158.56)

        catalog = repo.get_table_catalog()
        assert catalog is not None
        assert catalog["table_name"] == DEFAULT_METRICS_TABLE


class TestFinancialMetricsDAO:
    def test_upsert_financial_metrics_extracts_year_and_serializes_extra(self) -> None:
        engine = _FakeEngine()
        repo = PGRepository(engine=engine)

        assert repo.upsert_financial_metrics([]) == 0

        affected = repo.upsert_financial_metrics(
            [
                {
                    "stock_code": "600176.SH",
                    "company_name": "中国巨石",
                    "report_period": "2025-12-31",
                    "revenue": Decimal("158.5600"),
                    "revenue_yoy": Decimal("12.3400"),
                    "net_profit": Decimal("24.4500"),
                    "net_profit_yoy": Decimal("18.2000"),
                    "roe": Decimal("11.5000"),
                    "pe_ratio": Decimal("16.8000"),
                    "industry": "建材",
                    "source_unit": "万元",
                    "extra_metrics": {"pb": Decimal("1.92"), "gross_margin": 28.5},
                    "doc_id": "doc_excel_1",
                }
            ]
        )

        assert affected == 1
        sql, params = engine.executed[0]
        assert "INSERT INTO fin_data.company_financial_metrics" in sql
        assert "ON CONFLICT (stock_code, report_period) DO UPDATE" in sql
        assert len(params) == 1
        row = params[0]
        assert row["report_year"] == 2025
        assert row["source_unit"] == "万元"
        assert json.loads(row["extra_metrics"]) == {"pb": 1.92, "gross_margin": 28.5}

    def test_upsert_financial_metrics_invalid_period_raises_value_error(self) -> None:
        repo = PGRepository(engine=_FakeEngine())
        with pytest.raises(ValueError, match="report_year"):
            repo.upsert_financial_metrics(
                [{"stock_code": "600176.SH", "company_name": "中国巨石", "report_period": "INVALID"}]
            )

    def test_delete_count_and_sample_metrics(self) -> None:
        engine = _FakeEngine(
            next_result=_FakeResult(
                rows=[{"stock_code": "600176.SH", "revenue": Decimal("158.56")}],
                scalar_value=42,
                rowcount=15,
            )
        )
        repo = PGRepository(engine=engine)

        assert repo.delete_financial_metrics_by_doc_id("doc_excel_1") == 15
        assert repo.delete_financial_metrics_by_doc_id("") == 0
        assert repo.count_financial_metrics() == 42
        samples = repo.get_sample_financial_metrics(limit=3)
        assert len(samples) == 1

    def test_database_error_wrapped_as_postgres_error(self) -> None:
        engine = _FakeEngine(raise_error=RuntimeError("connection reset"))
        repo = PGRepository(engine=engine)

        with pytest.raises(PostgresError, match="doc_registry"):
            repo.get_doc_by_id("doc_001")

        with pytest.raises(PostgresError, match="company_financial_metrics"):
            repo.delete_financial_metrics_by_doc_id("doc_001")
