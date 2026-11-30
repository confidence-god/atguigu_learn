"""MongoDB Parent DocStore 工具模块（复用现有 MongoDB 承载父子切分完整父块与原始大表格）。

设计目的：
- Milvus 仅存储用于检索的子块/表格摘要文本 + 向量 + parent_id，避免 65535 字节超限与冗余膨胀；
- 完整章节父块与完整未切断 HTML/Markdown 财务表格统一存入 MongoDB `parent_docs` 集合；
- 检索阶段在 bge_rerank_node 之后按 parent_id 批量回表并自动去重。
"""

from datetime import datetime
import logging
from typing import Any, Dict, List

from pymongo import UpdateOne
from pymongo.collection import Collection

from financial_rag.utils.client.storage_clients import StorageClients

logger = logging.getLogger(__name__)


def _get_parent_collection() -> Collection:
    col = StorageClients.get_mongo_db()["parent_docs"]
    return col


def ensure_parent_docstore_indexes() -> None:
    """确保 parent_docs 集合的 doc_id / parent_id 索引已建立（幂等调用）。"""
    col = _get_parent_collection()
    col.create_index("parent_id", unique=True)
    col.create_index("doc_id")


def upsert_parent_docs(parent_docs: List[Dict[str, Any]]) -> int:
    """批量幂等写入父块/完整表格文档。

    每条文档建议包含：
    - parent_id (str, 唯一主键)
    - doc_id (str, 所属文档 ID)
    - doc_type (str, "text_parent" | "full_table" | "chart_detail")
    - content (str, 完整正文或完整 HTML/MD 表格)
    - title (str), page_num (int), company_code (str), report_year (int) 等元数据
    """
    if not parent_docs:
        return 0

    col = _get_parent_collection()
    now_ts = datetime.now().timestamp()
    operations = []
    for doc in parent_docs:
        parent_id = doc.get("parent_id")
        if not parent_id:
            raise ValueError("Parent 文档缺少必需字段 parent_id")
        payload = {**doc, "updated_at": now_ts}
        operations.append(
            UpdateOne(
                {"parent_id": parent_id},
                {"$set": payload, "$setOnInsert": {"created_at": now_ts}},
                upsert=True,
            )
        )

    result = col.bulk_write(operations, ordered=False)
    affected = result.upserted_count + result.modified_count
    logger.info(f"Parent DocStore 批量写入完成，请求 {len(parent_docs)} 条，影响 {affected} 条")
    return affected


def get_parent_docs_by_ids(parent_ids: List[str]) -> Dict[str, Dict[str, Any]]:
    """根据 parent_id 列表批量回表，返回 {parent_id: doc} 映射（自动去重）。"""
    unique_ids = list(dict.fromkeys(pid for pid in parent_ids if pid))
    if not unique_ids:
        return {}

    col = _get_parent_collection()
    cursor = col.find({"parent_id": {"$in": unique_ids}}, {"_id": 0})
    return {doc["parent_id"]: doc for doc in cursor}


def delete_parent_docs_by_doc_id(doc_id: str) -> int:
    """按 doc_id 清理旧版文档关联的全部父块（支持修订版幂等重导）。"""
    col = _get_parent_collection()
    result = col.delete_many({"doc_id": doc_id})
    logger.info(f"已从 Parent DocStore 删除 doc_id={doc_id} 的 {result.deleted_count} 条父文档")
    return result.deleted_count
