"""PostgreSQL 元数据与核心财务指标数据访问层（DAO）。

覆盖 V1 四张核心表（与 docs/DESIGN.md §3.1 严格对齐）：
1. fin_meta.doc_registry            — 文档注册、SHA-256 幂等去重与状态管理
2. fin_meta.company_master          — 公司实体标准主表（股票代码 / 简称 / 别名 / 行业）
3. fin_meta.table_catalog           — 结构化财务表语义与样例目录（供 Text-to-SQL 使用）
4. fin_data.company_financial_metrics — V1 固定核心财务指标表（金额亿元、报告期 YYYY-MM-DD）

说明：
- 所有外部调用均采用 SQLAlchemy 参数化绑定，杜绝字符串拼接注入；
- 支持通过 `PGRepository(engine=...)` 注入自定义 Engine，便于离线单元测试；
- 在 LangGraph 异步节点中调用本模块同步方法时，请配合 `await asyncio.to_thread(...)`。
"""

from datetime import date, datetime
from decimal import Decimal
import json
import logging
from typing import Any, Dict, List, Optional, Sequence

from sqlalchemy import text
from sqlalchemy.engine import Engine

from financial_rag.core.exceptions import PostgresError

logger = logging.getLogger(__name__)

DEFAULT_METRICS_TABLE = "fin_data.company_financial_metrics"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _dumps_json(value: Any, default_empty: str) -> str:
    if value is None:
        return default_empty
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _normalize_int_array(values: Optional[Sequence[Any]]) -> List[int]:
    if not values:
        return []
    seen = set()
    result: List[int] = []
    for item in values:
        if item is None or item == "":
            continue
        iv = int(item)
        if iv not in seen:
            seen.add(iv)
            result.append(iv)
    return result


def _extract_report_year(report_period: str, report_year: Optional[Any] = None) -> int:
    if report_year is not None and str(report_year).strip() != "":
        return int(report_year)
    period = str(report_period or "").strip()
    if len(period) >= 4 and period[:4].isdigit():
        return int(period[:4])
    raise ValueError(f"无法从 report_period='{report_period}' 提取有效的 report_year")


def _row_to_dict(row: Any) -> Dict[str, Any]:
    if row is None:
        return {}
    if isinstance(row, dict):
        return dict(row)
    return dict(row._mapping)


class PGRepository:
    """PostgreSQL 元数据与核心财务指标 DAO。"""

    def __init__(self, engine: Optional[Engine] = None) -> None:
        self._engine = engine

    @property
    def engine(self) -> Engine:
        if self._engine is not None:
            return self._engine
        from financial_rag.utils.client.storage_clients import StorageClients

        return StorageClients.get_pg_engine()

    # =========================================================================
    # 1. fin_meta.doc_registry
    # =========================================================================

    def upsert_doc_registry(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        """按 doc_id 幂等写入或更新文档注册记录。"""
        doc_id = str(doc.get("doc_id") or "").strip()
        file_name = str(doc.get("file_name") or "").strip()
        file_ext = str(doc.get("file_ext") or "").strip()
        file_hash = str(doc.get("file_hash") or "").strip()
        if not doc_id or not file_name or not file_ext or not file_hash:
            raise ValueError("doc_registry 必填字段缺失：doc_id / file_name / file_ext / file_hash")

        params = {
            "doc_id": doc_id,
            "file_name": file_name,
            "file_ext": file_ext,
            "file_hash": file_hash,
            "minio_object": doc.get("minio_object") or "",
            "doc_category": doc.get("doc_category") or "financial_report",
            "entity_type": doc.get("entity_type") or "general",
            "entity_code": doc.get("entity_code") or doc.get("company_code") or "",
            "entity_name": doc.get("entity_name") or doc.get("company_name") or "",
            "report_year": int(doc.get("report_year") or 0),
            "covered_years": _normalize_int_array(doc.get("covered_years")),
            "status": doc.get("status") or "processing",
            "chunk_count": int(doc.get("chunk_count") or 0),
            "parent_count": int(doc.get("parent_count") or 0),
            "error_message": doc.get("error_message") or "",
        }

        sql = text(
            """
            INSERT INTO fin_meta.doc_registry (
                doc_id, file_name, file_ext, file_hash, minio_object,
                doc_category, entity_type, entity_code, entity_name,
                report_year, covered_years, status, chunk_count, parent_count,
                error_message, updated_at
            )
            VALUES (
                :doc_id, :file_name, :file_ext, :file_hash, :minio_object,
                :doc_category, :entity_type, :entity_code, :entity_name,
                :report_year, :covered_years, :status, :chunk_count, :parent_count,
                :error_message, NOW()
            )
            ON CONFLICT (doc_id) DO UPDATE SET
                file_name = EXCLUDED.file_name,
                file_ext = EXCLUDED.file_ext,
                file_hash = EXCLUDED.file_hash,
                minio_object = EXCLUDED.minio_object,
                doc_category = EXCLUDED.doc_category,
                entity_type = EXCLUDED.entity_type,
                entity_code = EXCLUDED.entity_code,
                entity_name = EXCLUDED.entity_name,
                report_year = EXCLUDED.report_year,
                covered_years = EXCLUDED.covered_years,
                status = EXCLUDED.status,
                chunk_count = EXCLUDED.chunk_count,
                parent_count = EXCLUDED.parent_count,
                error_message = EXCLUDED.error_message,
                updated_at = NOW()
            RETURNING *
            """
        )

        try:
            with self.engine.begin() as conn:
                row = conn.execute(sql, params).fetchone()
                return _row_to_dict(row) if row is not None else dict(params)
        except Exception as e:
            logger.error("upsert_doc_registry 失败 (doc_id=%s): %s", doc_id, e)
            raise PostgresError(f"写入 doc_registry 失败: {e}", node_name="pg_repository", cause=e) from e

    def get_doc_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """按 SHA-256 文件哈希查询文档注册记录（用于重复上传拦截）。"""
        if not file_hash:
            return None
        sql = text("SELECT * FROM fin_meta.doc_registry WHERE file_hash = :file_hash LIMIT 1")
        try:
            with self.engine.connect() as conn:
                row = conn.execute(sql, {"file_hash": file_hash}).fetchone()
                return _row_to_dict(row) if row is not None else None
        except Exception as e:
            logger.error("get_doc_by_hash 失败: %s", e)
            raise PostgresError(f"按 file_hash 查询 doc_registry 失败: {e}", node_name="pg_repository", cause=e) from e

    def get_doc_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """按 doc_id 查询单条文档注册记录。"""
        if not doc_id:
            return None
        sql = text("SELECT * FROM fin_meta.doc_registry WHERE doc_id = :doc_id LIMIT 1")
        try:
            with self.engine.connect() as conn:
                row = conn.execute(sql, {"doc_id": doc_id}).fetchone()
                return _row_to_dict(row) if row is not None else None
        except Exception as e:
            logger.error("get_doc_by_id 失败 (doc_id=%s): %s", doc_id, e)
            raise PostgresError(f"按 doc_id 查询 doc_registry 失败: {e}", node_name="pg_repository", cause=e) from e

    def list_docs(
        self,
        doc_category: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 200,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """分页列出已注册文档（支持按分类、状态筛选，按创建时间倒序）。"""
        where_clauses: List[str] = []
        params: Dict[str, Any] = {"limit": int(limit), "offset": int(offset)}

        if doc_category:
            where_clauses.append("doc_category = :doc_category")
            params["doc_category"] = doc_category
        if status:
            where_clauses.append("status = :status")
            params["status"] = status

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        sql = text(
            f"""
            SELECT * FROM fin_meta.doc_registry
            {where_sql}
            ORDER BY created_at DESC, doc_id DESC
            LIMIT :limit OFFSET :offset
            """
        )
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(sql, params).fetchall()
                return [_row_to_dict(r) for r in rows]
        except Exception as e:
            logger.error("list_docs 失败: %s", e)
            raise PostgresError(f"查询文档列表失败: {e}", node_name="pg_repository", cause=e) from e

    def update_doc_status(
        self,
        doc_id: str,
        status: str,
        *,
        chunk_count: Optional[int] = None,
        parent_count: Optional[int] = None,
        error_message: Optional[str] = None,
        doc_category: Optional[str] = None,
        entity_type: Optional[str] = None,
        entity_code: Optional[str] = None,
        entity_name: Optional[str] = None,
        report_year: Optional[int] = None,
        covered_years: Optional[Sequence[int]] = None,
    ) -> bool:
        """增量更新文档处理状态与元数据统计字段。"""
        if not doc_id:
            raise ValueError("doc_id 不能为空")

        set_clauses = ["status = :status", "updated_at = NOW()"]
        params: Dict[str, Any] = {"doc_id": doc_id, "status": status}

        optional_updates: Dict[str, Any] = {
            "chunk_count": int(chunk_count) if chunk_count is not None else None,
            "parent_count": int(parent_count) if parent_count is not None else None,
            "error_message": error_message,
            "doc_category": doc_category,
            "entity_type": entity_type,
            "entity_code": entity_code,
            "entity_name": entity_name,
            "report_year": int(report_year) if report_year is not None else None,
            "covered_years": _normalize_int_array(covered_years) if covered_years is not None else None,
        }
        for col, val in optional_updates.items():
            if val is not None:
                set_clauses.append(f"{col} = :{col}")
                params[col] = val

        sql = text(f"UPDATE fin_meta.doc_registry SET {', '.join(set_clauses)} WHERE doc_id = :doc_id")
        try:
            with self.engine.begin() as conn:
                result = conn.execute(sql, params)
                return bool(result.rowcount and result.rowcount > 0)
        except Exception as e:
            logger.error("update_doc_status 失败 (doc_id=%s): %s", doc_id, e)
            raise PostgresError(f"更新 doc_registry 状态失败: {e}", node_name="pg_repository", cause=e) from e

    def delete_doc_registry(self, doc_id: str) -> int:
        """按 doc_id 删除文档注册记录，返回受影响行数。"""
        if not doc_id:
            return 0
        sql = text("DELETE FROM fin_meta.doc_registry WHERE doc_id = :doc_id")
        try:
            with self.engine.begin() as conn:
                result = conn.execute(sql, {"doc_id": doc_id})
                return int(result.rowcount or 0)
        except Exception as e:
            logger.error("delete_doc_registry 失败 (doc_id=%s): %s", doc_id, e)
            raise PostgresError(f"删除 doc_registry 记录失败: {e}", node_name="pg_repository", cause=e) from e

    # =========================================================================
    # 2. fin_meta.company_master
    # =========================================================================

    def upsert_companies(self, companies: Sequence[Dict[str, Any]]) -> int:
        """批量幂等 upsert 公司标准主表（按 company_code 去重合并）。"""
        if not companies:
            return 0

        payloads: List[Dict[str, Any]] = []
        for item in companies:
            code = str(item.get("company_code") or item.get("stock_code") or "").strip()
            short_name = str(item.get("short_name") or item.get("company_name") or "").strip()
            full_name = str(item.get("full_name") or short_name).strip()
            if not code or not short_name:
                raise ValueError("company_master 记录缺少必填字段 company_code / short_name")

            payloads.append(
                {
                    "company_code": code,
                    "full_name": full_name,
                    "short_name": short_name,
                    "aliases": _dumps_json(item.get("aliases"), "[]"),
                    "industry": str(item.get("industry") or "").strip(),
                    "market": str(item.get("market") or "").strip(),
                }
            )

        sql = text(
            """
            INSERT INTO fin_meta.company_master (
                company_code, full_name, short_name, aliases, industry, market, updated_at
            )
            VALUES (
                :company_code, :full_name, :short_name, CAST(:aliases AS jsonb), :industry, :market, NOW()
            )
            ON CONFLICT (company_code) DO UPDATE SET
                full_name = CASE WHEN EXCLUDED.full_name <> '' THEN EXCLUDED.full_name ELSE fin_meta.company_master.full_name END,
                short_name = EXCLUDED.short_name,
                aliases = CASE
                    WHEN EXCLUDED.aliases <> '[]'::jsonb THEN EXCLUDED.aliases
                    ELSE fin_meta.company_master.aliases
                END,
                industry = CASE WHEN EXCLUDED.industry <> '' THEN EXCLUDED.industry ELSE fin_meta.company_master.industry END,
                market = CASE WHEN EXCLUDED.market <> '' THEN EXCLUDED.market ELSE fin_meta.company_master.market END,
                updated_at = NOW()
            """
        )

        try:
            with self.engine.begin() as conn:
                conn.execute(sql, payloads)
            logger.info("company_master 批量 upsert 完成，共 %d 条", len(payloads))
            return len(payloads)
        except Exception as e:
            logger.error("upsert_companies 失败: %s", e)
            raise PostgresError(f"批量写入 company_master 失败: {e}", node_name="pg_repository", cause=e) from e

    def get_company_by_code(self, company_code: str) -> Optional[Dict[str, Any]]:
        """按标准代码查询单家公司实体信息。"""
        if not company_code:
            return None
        sql = text("SELECT * FROM fin_meta.company_master WHERE company_code = :company_code LIMIT 1")
        try:
            with self.engine.connect() as conn:
                row = conn.execute(sql, {"company_code": company_code}).fetchone()
                return _row_to_dict(row) if row is not None else None
        except Exception as e:
            logger.error("get_company_by_code 失败: %s", e)
            raise PostgresError(f"查询 company_master 失败: {e}", node_name="pg_repository", cause=e) from e

    def list_companies(self, limit: int = 500) -> List[Dict[str, Any]]:
        """列出公司标准主表记录（供 query_analyze 实体对齐使用）。"""
        sql = text(
            """
            SELECT company_code, full_name, short_name, aliases, industry, market
            FROM fin_meta.company_master
            ORDER BY company_code ASC
            LIMIT :limit
            """
        )
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(sql, {"limit": int(limit)}).fetchall()
                return [_row_to_dict(r) for r in rows]
        except Exception as e:
            logger.error("list_companies 失败: %s", e)
            raise PostgresError(f"读取 company_master 列表失败: {e}", node_name="pg_repository", cause=e) from e

    # =========================================================================
    # 3. fin_meta.table_catalog
    # =========================================================================

    def upsert_table_catalog(self, catalog: Dict[str, Any]) -> None:
        """注册或刷新结构化财务表目录元数据（含语义、统一单位与样例行）。"""
        table_name = str(catalog.get("table_name") or "").strip()
        if not table_name:
            raise ValueError("table_catalog 缺少必填字段 table_name")

        params = {
            "table_name": table_name,
            "doc_id": catalog.get("doc_id"),
            "source_file": str(catalog.get("source_file") or ""),
            "sheet_name": str(catalog.get("sheet_name") or ""),
            "company_code": str(catalog.get("company_code") or ""),
            "company_name": str(catalog.get("company_name") or ""),
            "covered_years": _normalize_int_array(catalog.get("covered_years")),
            "currency_unit": str(catalog.get("currency_unit") or "亿元"),
            "table_summary": str(catalog.get("table_summary") or ""),
            "columns_schema": _dumps_json(catalog.get("columns_schema"), "[]"),
            "sample_rows": _dumps_json(catalog.get("sample_rows"), "[]"),
            "row_count": int(catalog.get("row_count") or 0),
        }

        sql = text(
            """
            INSERT INTO fin_meta.table_catalog (
                table_name, doc_id, source_file, sheet_name, company_code, company_name,
                covered_years, currency_unit, table_summary, columns_schema, sample_rows,
                row_count, updated_at
            )
            VALUES (
                :table_name, :doc_id, :source_file, :sheet_name, :company_code, :company_name,
                :covered_years, :currency_unit, :table_summary,
                CAST(:columns_schema AS jsonb), CAST(:sample_rows AS jsonb),
                :row_count, NOW()
            )
            ON CONFLICT (table_name) DO UPDATE SET
                doc_id = EXCLUDED.doc_id,
                source_file = EXCLUDED.source_file,
                sheet_name = EXCLUDED.sheet_name,
                company_code = EXCLUDED.company_code,
                company_name = EXCLUDED.company_name,
                covered_years = EXCLUDED.covered_years,
                currency_unit = EXCLUDED.currency_unit,
                table_summary = EXCLUDED.table_summary,
                columns_schema = EXCLUDED.columns_schema,
                sample_rows = EXCLUDED.sample_rows,
                row_count = EXCLUDED.row_count,
                updated_at = NOW()
            """
        )

        try:
            with self.engine.begin() as conn:
                conn.execute(sql, params)
            logger.info("table_catalog 已更新: %s (rows=%d)", table_name, params["row_count"])
        except Exception as e:
            logger.error("upsert_table_catalog 失败 (table=%s): %s", table_name, e)
            raise PostgresError(f"写入 table_catalog 失败: {e}", node_name="pg_repository", cause=e) from e

    def get_table_catalog(self, table_name: str = DEFAULT_METRICS_TABLE) -> Optional[Dict[str, Any]]:
        """按表名读取表结构元数据目录。"""
        sql = text("SELECT * FROM fin_meta.table_catalog WHERE table_name = :table_name LIMIT 1")
        try:
            with self.engine.connect() as conn:
                row = conn.execute(sql, {"table_name": table_name}).fetchone()
                return _row_to_dict(row) if row is not None else None
        except Exception as e:
            logger.error("get_table_catalog 失败 (table=%s): %s", table_name, e)
            raise PostgresError(f"查询 table_catalog 失败: {e}", node_name="pg_repository", cause=e) from e

    def list_table_catalogs(self) -> List[Dict[str, Any]]:
        """列出全部已注册结构化财务表目录。"""
        sql = text("SELECT * FROM fin_meta.table_catalog ORDER BY table_name ASC")
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(sql).fetchall()
                return [_row_to_dict(r) for r in rows]
        except Exception as e:
            logger.error("list_table_catalogs 失败: %s", e)
            raise PostgresError(f"查询全部 table_catalog 失败: {e}", node_name="pg_repository", cause=e) from e

    # =========================================================================
    # 4. fin_data.company_financial_metrics
    # =========================================================================

    def upsert_financial_metrics(self, rows: Sequence[Dict[str, Any]]) -> int:
        """批量按 (stock_code, report_period) 幂等 UPSERT 核心财务指标行。

        约定：上游 excel_cleaner 已将 revenue/net_profit 统一换算为亿元、report_period 归一化为 YYYY-MM-DD。
        """
        if not rows:
            return 0

        payloads: List[Dict[str, Any]] = []
        for item in rows:
            stock_code = str(item.get("stock_code") or "").strip()
            company_name = str(item.get("company_name") or "").strip()
            report_period = str(item.get("report_period") or "").strip()
            if not stock_code or not company_name or not report_period:
                raise ValueError(
                    "company_financial_metrics 记录缺少必填字段：stock_code / company_name / report_period"
                )

            report_year = _extract_report_year(report_period, item.get("report_year"))
            payloads.append(
                {
                    "stock_code": stock_code,
                    "company_name": company_name,
                    "report_period": report_period,
                    "report_year": report_year,
                    "revenue": item.get("revenue"),
                    "revenue_yoy": item.get("revenue_yoy"),
                    "net_profit": item.get("net_profit"),
                    "net_profit_yoy": item.get("net_profit_yoy"),
                    "roe": item.get("roe"),
                    "pe_ratio": item.get("pe_ratio"),
                    "industry": str(item.get("industry") or "").strip(),
                    "source_unit": str(item.get("source_unit") or "亿元").strip(),
                    "extra_metrics": _dumps_json(item.get("extra_metrics"), "{}"),
                    "doc_id": item.get("doc_id"),
                }
            )

        sql = text(
            """
            INSERT INTO fin_data.company_financial_metrics (
                stock_code, company_name, report_period, report_year,
                revenue, revenue_yoy, net_profit, net_profit_yoy,
                roe, pe_ratio, industry, source_unit, extra_metrics, doc_id, updated_at
            )
            VALUES (
                :stock_code, :company_name, :report_period, :report_year,
                :revenue, :revenue_yoy, :net_profit, :net_profit_yoy,
                :roe, :pe_ratio, :industry, :source_unit, CAST(:extra_metrics AS jsonb), :doc_id, NOW()
            )
            ON CONFLICT (stock_code, report_period) DO UPDATE SET
                company_name = EXCLUDED.company_name,
                report_year = EXCLUDED.report_year,
                revenue = EXCLUDED.revenue,
                revenue_yoy = EXCLUDED.revenue_yoy,
                net_profit = EXCLUDED.net_profit,
                net_profit_yoy = EXCLUDED.net_profit_yoy,
                roe = EXCLUDED.roe,
                pe_ratio = EXCLUDED.pe_ratio,
                industry = EXCLUDED.industry,
                source_unit = EXCLUDED.source_unit,
                extra_metrics = EXCLUDED.extra_metrics,
                doc_id = EXCLUDED.doc_id,
                updated_at = NOW()
            """
        )

        try:
            with self.engine.begin() as conn:
                conn.execute(sql, payloads)
            logger.info("company_financial_metrics 批量 upsert 完成，共 %d 行", len(payloads))
            return len(payloads)
        except Exception as e:
            logger.error("upsert_financial_metrics 失败: %s", e)
            raise PostgresError(
                f"批量写入 company_financial_metrics 失败: {e}",
                node_name="pg_repository",
                cause=e,
            ) from e

    def delete_financial_metrics_by_doc_id(self, doc_id: str) -> int:
        """按 doc_id 幂等删除关联的财务指标行（支持文档级联删除或覆盖重导）。"""
        if not doc_id:
            return 0
        sql = text("DELETE FROM fin_data.company_financial_metrics WHERE doc_id = :doc_id")
        try:
            with self.engine.begin() as conn:
                result = conn.execute(sql, {"doc_id": doc_id})
                deleted = int(result.rowcount or 0)
            logger.info("已从 company_financial_metrics 删除 doc_id=%s 的 %d 行", doc_id, deleted)
            return deleted
        except Exception as e:
            logger.error("delete_financial_metrics_by_doc_id 失败 (doc_id=%s): %s", doc_id, e)
            raise PostgresError(
                f"按 doc_id 删除 company_financial_metrics 失败: {e}",
                node_name="pg_repository",
                cause=e,
            ) from e

    def count_financial_metrics(self) -> int:
        """统计核心财务指标表总行数。"""
        sql = text("SELECT COUNT(*) FROM fin_data.company_financial_metrics")
        try:
            with self.engine.connect() as conn:
                val = conn.execute(sql).scalar()
                return int(val or 0)
        except Exception as e:
            logger.error("count_financial_metrics 失败: %s", e)
            raise PostgresError(f"统计 company_financial_metrics 失败: {e}", node_name="pg_repository", cause=e) from e

    def get_sample_financial_metrics(self, limit: int = 3) -> List[Dict[str, Any]]:
        """获取最新若干行样例数据（用于刷新 fin_meta.table_catalog.sample_rows）。"""
        sql = text(
            """
            SELECT stock_code, company_name, report_period, report_year,
                   revenue, revenue_yoy, net_profit, net_profit_yoy,
                   roe, pe_ratio, industry, source_unit
            FROM fin_data.company_financial_metrics
            ORDER BY updated_at DESC, stock_code ASC
            LIMIT :limit
            """
        )
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(sql, {"limit": int(limit)}).fetchall()
                return [_row_to_dict(r) for r in rows]
        except Exception as e:
            logger.error("get_sample_financial_metrics 失败: %s", e)
            raise PostgresError(
                f"获取 company_financial_metrics 样例失败: {e}",
                node_name="pg_repository",
                cause=e,
            ) from e


# =========================================================================
# 模块级默认实例便捷函数
# =========================================================================

_default_repo = PGRepository()


def upsert_doc_registry(doc: Dict[str, Any]) -> Dict[str, Any]:
    return _default_repo.upsert_doc_registry(doc)


def get_doc_by_hash(file_hash: str) -> Optional[Dict[str, Any]]:
    return _default_repo.get_doc_by_hash(file_hash)


def get_doc_by_id(doc_id: str) -> Optional[Dict[str, Any]]:
    return _default_repo.get_doc_by_id(doc_id)


def list_docs(
    doc_category: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 200,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    return _default_repo.list_docs(doc_category=doc_category, status=status, limit=limit, offset=offset)


def update_doc_status(doc_id: str, status: str, **kwargs: Any) -> bool:
    return _default_repo.update_doc_status(doc_id, status, **kwargs)


def delete_doc_registry(doc_id: str) -> int:
    return _default_repo.delete_doc_registry(doc_id)


def upsert_companies(companies: Sequence[Dict[str, Any]]) -> int:
    return _default_repo.upsert_companies(companies)


def list_companies(limit: int = 500) -> List[Dict[str, Any]]:
    return _default_repo.list_companies(limit=limit)


def upsert_table_catalog(catalog: Dict[str, Any]) -> None:
    _default_repo.upsert_table_catalog(catalog)


def get_table_catalog(table_name: str = DEFAULT_METRICS_TABLE) -> Optional[Dict[str, Any]]:
    return _default_repo.get_table_catalog(table_name=table_name)


def list_table_catalogs() -> List[Dict[str, Any]]:
    return _default_repo.list_table_catalogs()


def upsert_financial_metrics(rows: Sequence[Dict[str, Any]]) -> int:
    return _default_repo.upsert_financial_metrics(rows)


def delete_financial_metrics_by_doc_id(doc_id: str) -> int:
    return _default_repo.delete_financial_metrics_by_doc_id(doc_id)
