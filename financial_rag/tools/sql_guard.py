"""基于 `sqlglot` AST 的四重只读 SQL 安全审计器（T-05）。

严格遵循 docs/DESIGN.md §5.3(3) 与 AGENTS.md 红线 #5：
1. 仅允许恰好 1 条 PostgreSQL 语句（拦截分号多语句注入）；
2. 根节点仅允许 `SELECT` / 集合查询（`UNION` / `INTERSECT` / `EXCEPT`），并全树禁止任何写操作、DDL、管理命令、`SELECT ... INTO`、行锁与高危系统函数；
3. 禁止访问 `pg_catalog`、`information_schema`、`pg_*` 系统表及越权 Schema（默认仅放行 `fin_data` Schema 与 `WITH` 定义的 CTE 别名）；
4. 非纯聚合单行查询若缺少 `LIMIT`，自动改写 AST 补齐 `LIMIT 100`；若已有 `LIMIT` 超过上限，自动钳位至上限。

任何安全违规一律抛出 `SqlSecurityError`（禁止重试绕过）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
from typing import Iterable, List, Optional, Sequence, Set, Tuple, Type

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from financial_rag.core.exceptions import SqlSecurityError

logger = logging.getLogger(__name__)

DEFAULT_ALLOWED_SCHEMAS: Tuple[str, ...] = ("fin_data",)
DEFAULT_ALLOWED_UNQUALIFIED_TABLES: Tuple[str, ...] = ("company_financial_metrics",)
DEFAULT_MAX_LIMIT: int = 100

FORBIDDEN_SCHEMAS: Set[str] = {
    "pg_catalog",
    "information_schema",
    "pg_toast",
    "pg_temp",
}

FORBIDDEN_FUNCTIONS: Set[str] = {
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_stat_file",
    "pg_sleep",
    "pg_terminate_backend",
    "pg_cancel_backend",
    "pg_reload_conf",
    "pg_rotate_logfile",
    "lo_import",
    "lo_export",
    "lo_get",
    "lo_put",
    "dblink",
    "dblink_exec",
    "dblink_connect",
    "dblink_send_query",
    "set_config",
    "current_setting",
    "query_to_xml",
    "query_to_json",
    "copy_to",
}

_FORBIDDEN_NODE_NAMES: Tuple[str, ...] = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "AlterColumn",
    "Create",
    "Copy",
    "Command",
    "Merge",
    "TruncateTable",
    "Truncate",
    "Grant",
    "Revoke",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
    "SetItem",
    "Use",
    "LoadData",
    "Into",
    "Lock",
    "Call",
    "Execute",
    "Pragma",
    "Refresh",
    "Analyze",
    "Vacuum",
    "Explain",
    "Show",
    "Describe",
    "Kill",
)


def _resolve_node_types(names: Sequence[str]) -> Tuple[Type[exp.Expression], ...]:
    resolved: List[Type[exp.Expression]] = []
    for name in names:
        cls = getattr(exp, name, None)
        if isinstance(cls, type) and issubclass(cls, exp.Expression):
            resolved.append(cls)
    return tuple(resolved)


FORBIDDEN_NODE_TYPES: Tuple[Type[exp.Expression], ...] = _resolve_node_types(_FORBIDDEN_NODE_NAMES)
ALLOWED_ROOT_TYPES: Tuple[Type[exp.Expression], ...] = _resolve_node_types(
    ("Select", "Union", "Intersect", "Except")
)

_CODE_FENCE_RE = re.compile(r"^\s*```(?:sql|postgresql|postgres)?\s*\n?(.*?)\n?```\s*$", re.IGNORECASE | re.DOTALL)


@dataclass
class SqlAuditResult:
    """SQL 安全审计结果。"""

    sanitized_sql: str
    referenced_tables: List[str] = field(default_factory=list)
    limit_injected: bool = False
    limit_clamped: bool = False
    is_pure_aggregate: bool = False


def _strip_markdown_fences(sql: str) -> str:
    text = (sql or "").strip()
    m = _CODE_FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    return text


def _contains_window(node: exp.Expression) -> bool:
    return any(isinstance(sub, exp.Window) for sub in node.walk())


def _expr_is_scalar_aggregate(expr: exp.Expression) -> bool:
    """判断单个 SELECT 投影表达式是否仅由聚合函数与常量构成（不含窗口函数与未聚合裸列）。"""
    if _contains_window(expr):
        return False

    # 剥离别名外壳
    inner = expr.this if isinstance(expr, exp.Alias) else expr
    if isinstance(inner, exp.Star):
        return False

    has_agg = False

    def _walk_check(node: exp.Expression) -> bool:
        nonlocal has_agg
        if isinstance(node, exp.AggFunc):
            has_agg = True
            return True
        if isinstance(node, exp.Column):
            return False
        if isinstance(node, exp.Star):
            return False
        if isinstance(node, exp.Subquery):
            return False
        for child in node.iter_expressions():
            if not _walk_check(child):
                return False
        return True

    ok = _walk_check(inner)
    return ok and has_agg


def _is_pure_scalar_aggregate_query(ast: exp.Expression) -> bool:
    """判断是否为无 GROUP BY 且全部投影均为聚合函数的单行聚合查询。"""
    if not isinstance(ast, exp.Select):
        return False
    if ast.args.get("group") is not None:
        return False
    if ast.args.get("having") is not None:
        return False
    if ast.args.get("distinct") is not None:
        return False
    projections = ast.expressions
    if not projections:
        return False
    return all(_expr_is_scalar_aggregate(proj) for proj in projections)


def _extract_limit_int(limit_node: exp.Limit) -> Optional[int]:
    """提取 LIMIT 子句中的整数字面量（若为表达式或非法值返回 None）。"""
    expr = limit_node.expression
    if isinstance(expr, exp.Literal) and expr.is_int:
        try:
            return int(expr.this)
        except ValueError:
            return None
    return None


def _check_forbidden_nodes_and_functions(ast: exp.Expression) -> None:
    """防线 ②：全 AST 遍历拦截一切写操作、DDL、管理命令、行锁与高危 PG 函数。"""
    for node in ast.walk():
        if isinstance(node, FORBIDDEN_NODE_TYPES):
            raise SqlSecurityError(
                f"检测到禁止的 SQL 操作节点: {type(node).__name__}",
                node_name="sql_guard",
            )

        if isinstance(node, exp.Select) and node.args.get("locks"):
            raise SqlSecurityError("禁止在只读查询中使用行级锁（FOR UPDATE / FOR SHARE）", node_name="sql_guard")

        # 检查高危系统函数（含 Anonymous 与内置 Func）
        func_name = ""
        if isinstance(node, exp.Anonymous):
            func_name = (node.name or "").strip().lower()
        elif isinstance(node, exp.Func):
            func_name = (node.sql_name() or "").strip().lower()
        if func_name and func_name in FORBIDDEN_FUNCTIONS:
            raise SqlSecurityError(f"检测到禁止调用的系统/高危函数: {func_name}", node_name="sql_guard")


def _check_tables_and_schemas(
    ast: exp.Expression,
    allowed_schemas: Set[str],
    allowed_unqualified_tables: Set[str],
) -> List[str]:
    """防线 ③：校验全部表访问权限，拦截系统表与越权 Schema（自动放行 CTE 别名）。"""
    cte_names: Set[str] = set()
    for cte in ast.find_all(exp.CTE):
        alias = (cte.alias_or_name or "").strip().lower()
        if alias:
            cte_names.add(alias)

    referenced: List[str] = []
    for table in ast.find_all(exp.Table):
        catalog = (table.catalog or "").strip().lower()
        schema = (table.db or "").strip().lower()
        table_name = (table.name or "").strip().lower()

        if catalog:
            raise SqlSecurityError(f"禁止跨数据库访问: {catalog}.{schema}.{table_name}", node_name="sql_guard")

        if not schema and table_name in cte_names:
            continue

        if schema in FORBIDDEN_SCHEMAS or schema.startswith("pg_"):
            raise SqlSecurityError(f"禁止访问系统 Schema: {schema}", node_name="sql_guard")

        if table_name.startswith("pg_"):
            raise SqlSecurityError(f"禁止访问 PostgreSQL 系统表: {table_name}", node_name="sql_guard")

        if schema:
            if schema not in allowed_schemas:
                raise SqlSecurityError(
                    f"禁止访问未授权 Schema '{schema}'（仅允许: {sorted(allowed_schemas)}）",
                    node_name="sql_guard",
                )
            referenced.append(f"{schema}.{table_name}")
        else:
            if table_name not in allowed_unqualified_tables:
                raise SqlSecurityError(
                    f"禁止访问未限定 Schema 的表 '{table_name}'，请显式使用授权 Schema（如 fin_data.*）",
                    node_name="sql_guard",
                )
            referenced.append(table_name)

    return list(dict.fromkeys(referenced))


def audit_sql(
    sql: str,
    *,
    max_limit: int = DEFAULT_MAX_LIMIT,
    allowed_schemas: Iterable[str] = DEFAULT_ALLOWED_SCHEMAS,
    allowed_unqualified_tables: Iterable[str] = DEFAULT_ALLOWED_UNQUALIFIED_TABLES,
) -> SqlAuditResult:
    """执行四重只读 SQL 审计并返回改写后的安全 SQL 及审计详情。"""
    if max_limit <= 0:
        raise ValueError("max_limit 必须大于 0")

    cleaned = _strip_markdown_fences(sql)
    if not cleaned:
        raise SqlSecurityError("SQL 语句为空", node_name="sql_guard")

    # 防线 ①：PostgreSQL 方言解析并强制恰好 1 条语句
    try:
        parsed_list = sqlglot.parse(cleaned, read="postgres")
    except ParseError as e:
        raise SqlSecurityError(f"SQL 语法解析失败，拒绝执行: {e}", node_name="sql_guard", cause=e) from e

    statements = [stmt for stmt in parsed_list if stmt is not None]
    if len(statements) == 0:
        raise SqlSecurityError("未解析出有效的 SQL 语句", node_name="sql_guard")
    if len(statements) > 1:
        raise SqlSecurityError(
            f"检测到多语句注入风险（共 {len(statements)} 条语句），仅允许单条 SELECT 查询",
            node_name="sql_guard",
        )

    ast = statements[0]

    # 防线 ②：根节点类型白名单 + 全 AST 禁写/禁高危函数遍历
    if not isinstance(ast, ALLOWED_ROOT_TYPES):
        raise SqlSecurityError(
            f"仅允许只读 SELECT 查询，已拦截语句类型: {type(ast).__name__}",
            node_name="sql_guard",
        )
    _check_forbidden_nodes_and_functions(ast)

    # 防线 ③：Schema 与系统表拦截
    schema_set = {s.strip().lower() for s in allowed_schemas if s and s.strip()}
    unqualified_set = {t.strip().lower() for t in allowed_unqualified_tables if t and t.strip()}
    referenced_tables = _check_tables_and_schemas(ast, schema_set, unqualified_set)

    # 防线 ④：自动补齐或钳位 LIMIT
    is_pure_agg = _is_pure_scalar_aggregate_query(ast)
    limit_injected = False
    limit_clamped = False

    existing_limit = ast.args.get("limit")
    if existing_limit is not None:
        limit_val = _extract_limit_int(existing_limit)
        if limit_val is None or limit_val <= 0 or limit_val > max_limit:
            ast.set("limit", exp.Limit(expression=exp.Literal.number(max_limit)))
            limit_clamped = True
    elif not is_pure_agg:
        ast = ast.limit(max_limit)
        limit_injected = True

    sanitized_sql = ast.sql(dialect="postgres")
    logger.debug(
        "SQL 审计放行 (tables=%s, limit_injected=%s, limit_clamped=%s): %s",
        referenced_tables,
        limit_injected,
        limit_clamped,
        sanitized_sql,
    )
    return SqlAuditResult(
        sanitized_sql=sanitized_sql,
        referenced_tables=referenced_tables,
        limit_injected=limit_injected,
        limit_clamped=limit_clamped,
        is_pure_aggregate=is_pure_agg,
    )


def validate_and_sanitize_sql(
    sql: str,
    *,
    max_limit: int = DEFAULT_MAX_LIMIT,
    allowed_schemas: Iterable[str] = DEFAULT_ALLOWED_SCHEMAS,
    allowed_unqualified_tables: Iterable[str] = DEFAULT_ALLOWED_UNQUALIFIED_TABLES,
) -> str:
    """四重只读 SQL 审计便捷入口，直接返回通过校验并规范化后的安全 PostgreSQL 语句。"""
    return audit_sql(
        sql,
        max_limit=max_limit,
        allowed_schemas=allowed_schemas,
        allowed_unqualified_tables=allowed_unqualified_tables,
    ).sanitized_sql
