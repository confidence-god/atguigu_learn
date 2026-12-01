"""导入工作流 Claim-Check 轻量 State 定义（T-09，对齐 docs/DESIGN.md §4.1 & AGENTS.md 红线 #2）。

红线约束：
- `ImportGraphState` 仅存放标量元数据、工件文件路径/对象名与统计计数（快照体积 < 2 KB）；
- 严禁将全量 Markdown 内容、切片列表或向量矩阵写入 State；
- 所有节点必须增量返回自己修改的字段字典，严禁 `return state`。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, TypedDict

logger = logging.getLogger(__name__)

SUPPORTED_IMPORT_EXTENSIONS = frozenset({".pdf", ".md", ".xlsx", ".xls", ".csv"})


class ImportGraphState(TypedDict, total=False):
    # 任务与幂等标识
    task_id: str
    doc_id: str
    file_hash: str
    overwrite: bool

    # 路径与 Claim-Check 工件指针（仅传路径/对象名，不传大对象）
    raw_file_path: str            # 本地原始文件临时路径
    file_name: str                # 原始文件名
    file_ext: str                 # .pdf | .md | .xlsx | .xls | .csv
    minio_object: str             # MinIO raw/{doc_id}/{file_name}
    work_dir: str                 # 本地任务工作目录 temp_data/{doc_id}/
    md_file_path: str             # MinerU 转换或原生 MD / FAQ MD 路径
    enriched_md_path: str         # 注入图片 VLM 摘要后的 MD 路径
    chunks_jsonl_path: str        # 切分后子块 JSONL 文件路径（每行 1 个子块 dict）
    vectors_artifact_path: str    # 向量化产物 JSONL 路径

    # 泛化金融元数据（metadata_tag_node 产出）
    requested_category: str       # 用户上传时选择的分类，默认 "auto"
    doc_category: str             # financial_report | fund_doc | policy | faq | risk_disclosure
    entity_type: str              # company | fund | policy | general
    entity_code: str
    entity_name: str
    report_year: int
    covered_years: List[int]

    # 路由控制与执行结果摘要
    route_branch: str             # pdf | md | excel | faq_table | skip | error
    skip_reason: str
    parent_count: int
    chunk_count: int
    sql_rows_upserted: int
    status: str                   # processing | completed | skipped | failed
    error_message: str


def create_initial_import_state(
    raw_file_path: str,
    *,
    task_id: str = "",
    file_name: str = "",
    requested_category: str = "auto",
    overwrite: bool = False,
    doc_id: str = "",
) -> ImportGraphState:
    """构造导入工作流初始轻量 State。"""
    resolved_name = file_name.strip() if file_name else Path(raw_file_path).name
    ext = Path(resolved_name).suffix.lower() if resolved_name else Path(raw_file_path).suffix.lower()
    state: ImportGraphState = {
        "task_id": task_id,
        "raw_file_path": str(raw_file_path),
        "file_name": resolved_name,
        "file_ext": ext,
        "requested_category": (requested_category or "auto").strip().lower(),
        "overwrite": bool(overwrite),
        "status": "processing",
        "parent_count": 0,
        "chunk_count": 0,
        "sql_rows_upserted": 0,
        "covered_years": [],
    }
    if doc_id:
        state["doc_id"] = doc_id
    return state


def should_cleanup_temp_dir() -> bool:
    """读取 CLEANUP_TEMP_DIR 开关（默认 True，失败场景不清理以保留现场）。"""
    raw = os.getenv("CLEANUP_TEMP_DIR", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def cleanup_work_dir(work_dir: str, *, force: bool = False) -> bool:
    """安全清理任务临时工作目录。"""
    if not work_dir:
        return False
    if not force and not should_cleanup_temp_dir():
        logger.debug("CLEANUP_TEMP_DIR=false，保留临时目录: %s", work_dir)
        return False
    target = Path(work_dir)
    if not target.exists():
        return False
    try:
        shutil.rmtree(target, ignore_errors=True)
        logger.info("已清理导入任务临时工作目录: %s", target)
        return True
    except Exception as e:
        logger.warning("清理临时工作目录失败 (%s): %s", target, e)
        return False


def estimate_state_json_bytes(state: Dict[str, Any]) -> int:
    """估算当前 State 序列化 JSON 字节数（用于 Claim-Check 体积审计）。"""
    import json

    return len(json.dumps(state, ensure_ascii=False, default=str).encode("utf-8"))
