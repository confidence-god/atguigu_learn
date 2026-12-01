"""MongoDB 多轮会话历史工具（迁移自 knowledge/utils/mongo_history_util.py）。

修复与升级：
1. 将原商品字段 item_names 升级为金融实体字段 company_codes / company_names；
2. 修复 get_recent_messages 按时间戳降序直接返回导致历史对话逆序拼接的问题（返回正序：旧 -> 新）。
"""

from datetime import datetime
import logging
from typing import Any, Dict, List, Optional

from bson import ObjectId
from pymongo import DESCENDING
from pymongo.collection import Collection

from financial_rag.utils.client.storage_clients import StorageClients

logger = logging.getLogger(__name__)


def _get_collection() -> Collection:
    """获取 chat_message 集合。"""
    return StorageClients.get_mongo_db()["chat_message"]


def save_chat_message(
    session_id: str,
    role: str,
    text: str,
    rewritten_query: str = "",
    company_codes: Optional[List[str]] = None,
    company_names: Optional[List[str]] = None,
    entity_codes: Optional[List[str]] = None,
    entity_names: Optional[List[str]] = None,
    route_type: str = "",
    citations: Optional[List[Dict[str, Any]]] = None,
    message_id: Optional[str] = None,
) -> str:
    """写入或更新单条对话记录（兼容 company_codes/entity_codes 与 route_type）。"""
    resolved_codes = list(entity_codes if entity_codes is not None else (company_codes or []))
    resolved_names = list(entity_names if entity_names is not None else (company_names or []))
    document = {
        "session_id": session_id,
        "role": role,
        "text": text,
        "rewritten_query": rewritten_query,
        "entity_codes": resolved_codes,
        "entity_names": resolved_names,
        "company_codes": resolved_codes,
        "company_names": resolved_names,
        "route_type": str(route_type or ""),
        "citations": citations or [],
        "ts": datetime.now().timestamp(),
    }

    collection = _get_collection()
    if message_id:
        collection.update_one(
            {"_id": ObjectId(message_id)},
            {"$set": document},
        )
        return message_id

    result = collection.insert_one(document)
    return str(result.inserted_id)


def get_recent_messages(session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """获取最近 N 条历史消息，并按时间正序（从旧到新）返回。"""
    try:
        cursor = (
            _get_collection()
            .find({"session_id": session_id})
            .sort("ts", DESCENDING)
            .limit(limit)
        )
        records = list(cursor)
        records.reverse()
        return records
    except Exception as e:
        logger.error(f"获取历史会话失败 (session_id={session_id}): {e}")
        return []


def clear_history(session_id: str) -> int:
    """清空指定会话的全部历史记录。"""
    try:
        result = _get_collection().delete_many({"session_id": session_id})
        logger.info(f"已清空会话 {session_id} 历史记录，共删除 {result.deleted_count} 条")
        return result.deleted_count
    except Exception as e:
        logger.error(f"清空会话历史失败 (session_id={session_id}): {e}")
        return 0
