"""Milvus 2.5 `fin_chunks_v1` 集合 Schema 初始化与幂等写入管理（对齐 docs/DESIGN.md §3.2）。

工程红线（AGENTS.md #4）：
- 导入数据必须按 `doc_id` 先 `delete(filter=f'doc_id == "{doc_id}"')` 再 `insert`；
- 绝对禁止在任何业务流程中调用 `drop_collection()`。
"""

import logging
import os
from typing import Any, Dict, List, Optional, Sequence

from pymilvus import CollectionSchema, DataType, Function, FunctionType, MilvusClient
from pymilvus.milvus_client import IndexParams

from financial_rag.core.exceptions import MilvusError

logger = logging.getLogger(__name__)

DENSE_VECTOR_DIM = 1024
CONTENT_MAX_LENGTH = 16384
COVERED_YEARS_MAX_CAPACITY = 20
DEFAULT_INSERT_BATCH_SIZE = 128

FIN_CHUNKS_OUTPUT_FIELDS: List[str] = [
    "chunk_id",
    "doc_id",
    "parent_id",
    "doc_category",
    "entity_type",
    "entity_code",
    "entity_name",
    "report_year",
    "covered_years",
    "chunk_type",
    "source_file",
    "page_num",
    "section_title",
    "content",
]


def get_fin_chunks_collection_name(collection_name: Optional[str] = None) -> str:
    """获取金融文档切片集合名称，默认读取环境变量 FIN_CHUNKS_COLLECTION。"""
    if collection_name and collection_name.strip():
        return collection_name.strip()
    return os.getenv("FIN_CHUNKS_COLLECTION", "fin_chunks_v1").strip() or "fin_chunks_v1"


def _resolve_milvus_client(milvus_client: Optional[MilvusClient] = None) -> MilvusClient:
    if milvus_client is not None:
        return milvus_client
    from financial_rag.utils.client.storage_clients import StorageClients

    return StorageClients.get_milvus_client()


def build_fin_chunks_schema() -> CollectionSchema:
    """构建 Milvus 2.5 `fin_chunks_v1` 集合 Schema（Dense + Sparse + 原生中文 BM25）。"""
    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
        description="Financial RAG V1 chunks collection (Dense + BGE Sparse + Native Chinese BM25)",
    )

    # 主键与关联键
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
    schema.add_field("parent_id", DataType.VARCHAR, max_length=64)

    # 泛化金融元数据标量字段
    schema.add_field("doc_category", DataType.VARCHAR, max_length=32)
    schema.add_field("entity_type", DataType.VARCHAR, max_length=32)
    schema.add_field("entity_code", DataType.VARCHAR, max_length=64)
    schema.add_field("entity_name", DataType.VARCHAR, max_length=256)
    schema.add_field("report_year", DataType.INT16)
    schema.add_field(
        "covered_years",
        DataType.ARRAY,
        element_type=DataType.INT16,
        max_capacity=COVERED_YEARS_MAX_CAPACITY,
    )

    # 切片溯源信息
    schema.add_field("chunk_type", DataType.VARCHAR, max_length=32)
    schema.add_field("source_file", DataType.VARCHAR, max_length=512)
    schema.add_field("page_num", DataType.INT16)
    schema.add_field("section_title", DataType.VARCHAR, max_length=512)

    # 原文与中文分词器（BM25 输入源）
    schema.add_field(
        "content",
        DataType.VARCHAR,
        max_length=CONTENT_MAX_LENGTH,
        enable_analyzer=True,
        analyzer_params={"type": "chinese"},
    )

    # 三路检索向量字段
    schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=DENSE_VECTOR_DIM)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("bm25_sparse", DataType.SPARSE_FLOAT_VECTOR)

    # Milvus 2.5 原生 BM25 服务端函数：由 content 自动计算 bm25_sparse
    bm25_function = Function(
        name="content_bm25_emb",
        function_type=FunctionType.BM25,
        input_field_names=["content"],
        output_field_names=["bm25_sparse"],
    )
    schema.add_function(bm25_function)

    return schema


def build_fin_chunks_index_params() -> IndexParams:
    """构建三路向量与核心标量过滤字段索引参数。"""
    index_params = MilvusClient.prepare_index_params()

    # 向量索引
    index_params.add_index(
        field_name="dense_vector",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
    )
    index_params.add_index(
        field_name="bm25_sparse",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
    )

    # 标量倒排索引（加速按 doc_id 幂等删除与分类/主体过滤）
    index_params.add_index(field_name="doc_id", index_type="INVERTED")
    index_params.add_index(field_name="doc_category", index_type="INVERTED")
    index_params.add_index(field_name="entity_code", index_type="INVERTED")

    return index_params


def ensure_fin_chunks_collection(
    milvus_client: Optional[MilvusClient] = None,
    collection_name: Optional[str] = None,
) -> str:
    """幂等确保 `fin_chunks_v1` 集合已创建并加载（严禁删除已有集合）。"""
    client = _resolve_milvus_client(milvus_client)
    col_name = get_fin_chunks_collection_name(collection_name)

    try:
        if client.has_collection(col_name):
            logger.info("Milvus 集合已存在，跳过建表并确保加载: %s", col_name)
            client.load_collection(col_name)
            return col_name

        schema = build_fin_chunks_schema()
        index_params = build_fin_chunks_index_params()
        client.create_collection(
            collection_name=col_name,
            schema=schema,
            index_params=index_params,
        )
        client.load_collection(col_name)
        logger.info("Milvus 集合创建并加载完成: %s", col_name)
        return col_name
    except Exception as e:
        logger.error("初始化 Milvus 集合失败 (collection=%s): %s", col_name, e)
        raise MilvusError(f"初始化 Milvus 集合 {col_name} 失败: {e}", node_name="milvus_schema", cause=e) from e


def _escape_milvus_str(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _truncate_utf8(text: str, max_bytes: int) -> str:
    """按 UTF-8 字节上限安全裁剪标量元数据字符串（仅用于防止超长异常，正文子块上游已控长）。"""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _normalize_covered_years(years: Optional[Sequence[Any]]) -> List[int]:
    if not years:
        return []
    seen = set()
    normalized: List[int] = []
    for y in years:
        if y is None or str(y).strip() == "":
            continue
        iy = int(y)
        if iy not in seen:
            seen.add(iy)
            normalized.append(iy)
        if len(normalized) >= COVERED_YEARS_MAX_CAPACITY:
            break
    return normalized


def prepare_chunk_row(doc_id: str, row: Dict[str, Any]) -> Dict[str, Any]:
    """将业务切片字典标准化为符合 `fin_chunks_v1` Schema 的待插入记录。"""
    chunk_id = str(row.get("chunk_id") or "").strip()
    parent_id = str(row.get("parent_id") or "").strip()
    if not chunk_id or not parent_id:
        raise ValueError("Milvus 切片记录缺少必填字段：chunk_id / parent_id")

    dense_vector = row.get("dense_vector")
    sparse_vector = row.get("sparse_vector")
    if dense_vector is None or sparse_vector is None:
        raise ValueError(f"切片 {chunk_id} 缺少 dense_vector 或 sparse_vector")

    entity_code = str(row.get("entity_code") or row.get("company_code") or "").strip()
    entity_name = str(row.get("entity_name") or row.get("company_name") or "").strip()
    content = str(row.get("content") or "")

    # 注意：bm25_sparse 由 Milvus 2.5 Function(BM25) 服务端自动生成，严禁客户端写入该键
    return {
        "chunk_id": _truncate_utf8(chunk_id, 64),
        "doc_id": _truncate_utf8(str(row.get("doc_id") or doc_id).strip(), 64),
        "parent_id": _truncate_utf8(parent_id, 64),
        "doc_category": _truncate_utf8(str(row.get("doc_category") or "financial_report").strip(), 32),
        "entity_type": _truncate_utf8(str(row.get("entity_type") or "general").strip(), 32),
        "entity_code": _truncate_utf8(entity_code, 64),
        "entity_name": _truncate_utf8(entity_name, 256),
        "report_year": int(row.get("report_year") or 0),
        "covered_years": _normalize_covered_years(row.get("covered_years")),
        "chunk_type": _truncate_utf8(str(row.get("chunk_type") or "text").strip(), 32),
        "source_file": _truncate_utf8(str(row.get("source_file") or "").strip(), 512),
        "page_num": int(row.get("page_num") or 0),
        "section_title": _truncate_utf8(str(row.get("section_title") or "").strip(), 512),
        "content": _truncate_utf8(content, CONTENT_MAX_LENGTH),
        "dense_vector": list(dense_vector),
        "sparse_vector": dict(sparse_vector),
    }


def delete_doc_chunks(
    doc_id: str,
    milvus_client: Optional[MilvusClient] = None,
    collection_name: Optional[str] = None,
) -> Any:
    """按 doc_id 幂等删除该文档在 Milvus 中的全部切片（严禁 drop_collection）。"""
    if not doc_id or not str(doc_id).strip():
        raise ValueError("doc_id 不能为空")

    client = _resolve_milvus_client(milvus_client)
    col_name = get_fin_chunks_collection_name(collection_name)
    safe_doc_id = _escape_milvus_str(str(doc_id).strip())
    filter_expr = f'doc_id == "{safe_doc_id}"'

    try:
        res = client.delete(collection_name=col_name, filter=filter_expr)
        logger.info("已按 doc_id 清理 Milvus 切片 (collection=%s, doc_id=%s)", col_name, doc_id)
        return res
    except Exception as e:
        logger.error("按 doc_id 删除 Milvus 切片失败 (doc_id=%s): %s", doc_id, e)
        raise MilvusError(f"删除 Milvus 文档切片失败 (doc_id={doc_id}): {e}", node_name="milvus_schema", cause=e) from e


def upsert_doc_chunks(
    doc_id: str,
    rows: Sequence[Dict[str, Any]],
    milvus_client: Optional[MilvusClient] = None,
    collection_name: Optional[str] = None,
    *,
    batch_size: int = DEFAULT_INSERT_BATCH_SIZE,
) -> int:
    """按 doc_id 幂等替换写入切片：先 delete(filter=doc_id)，再分批 insert。"""
    if not doc_id or not str(doc_id).strip():
        raise ValueError("doc_id 不能为空")
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    client = _resolve_milvus_client(milvus_client)
    col_name = get_fin_chunks_collection_name(collection_name)

    # 1. 先按 doc_id 清理旧切片（绝对禁止 drop_collection）
    delete_doc_chunks(doc_id=doc_id, milvus_client=client, collection_name=col_name)

    if not rows:
        return 0

    # 2. 规范化切片记录（剥离 bm25_sparse 等非客户端输入字段）
    normalized_rows = [prepare_chunk_row(doc_id, row) for row in rows]

    # 3. 分批写入
    total_inserted = 0
    try:
        for i in range(0, len(normalized_rows), batch_size):
            batch = normalized_rows[i : i + batch_size]
            client.insert(collection_name=col_name, data=batch)
            total_inserted += len(batch)
        logger.info(
            "Milvus 切片幂等写入完成 (collection=%s, doc_id=%s, count=%d)",
            col_name,
            doc_id,
            total_inserted,
        )
        return total_inserted
    except Exception as e:
        logger.error("写入 Milvus 切片失败 (collection=%s, doc_id=%s): %s", col_name, doc_id, e)
        raise MilvusError(f"写入 Milvus 切片失败 (doc_id={doc_id}): {e}", node_name="milvus_schema", cause=e) from e
