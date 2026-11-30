"""Milvus 2.5 混合检索工具模块（V1 泛化版，对齐 docs/DESIGN.md §3.2 & §5.3）。

升级要点（T-03）：
1. 支持 Milvus 2.5 原生三路混合检索（Dense + BGE Sparse + BM25 Full-Text）；
2. 支持 RRFRanker 与 WeightedRanker 两种服务端融合排序器；
3. `build_financial_filter` 升级支持泛化字段 `entity_codes`、`years`（`array_contains_any(covered_years, ...)`）、
   `doc_categories`，同时向下兼容旧参数 `company_codes` / `doc_types` 别名。
"""

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker, WeightedRanker

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_FIELDS: List[str] = [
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


def _merge_str_list(*groups: Optional[Sequence[str]]) -> List[str]:
    seen = set()
    merged: List[str] = []
    for group in groups:
        if not group:
            continue
        for item in group:
            val = str(item or "").strip()
            if val and val not in seen:
                seen.add(val)
                merged.append(val)
    return merged


def _merge_int_list(values: Optional[Sequence[Any]]) -> List[int]:
    if not values:
        return []
    seen = set()
    merged: List[int] = []
    for item in values:
        if item is None or str(item).strip() == "":
            continue
        iv = int(item)
        if iv not in seen:
            seen.add(iv)
            merged.append(iv)
    return merged


def create_hybrid_search_requests(
    dense_vector: List[float],
    sparse_vector: Optional[Dict[int, float]] = None,
    bm25_query_text: Optional[str] = None,
    dense_params: Optional[Dict[str, Any]] = None,
    sparse_params: Optional[Dict[str, Any]] = None,
    bm25_params: Optional[Dict[str, Any]] = None,
    expr: Optional[str] = None,
    expr_params: Optional[Dict[str, Any]] = None,
    limit: int = 10,
) -> List[AnnSearchRequest]:
    """构建 Milvus 2.5 混合检索请求列表（支持 1/2/3 路：Dense + BGE Sparse + Native BM25）。"""
    if dense_vector is None:
        raise ValueError("dense_vector 不能为 None")

    try:
        requests: List[AnnSearchRequest] = []

        # 1. 稠密语义检索请求
        requests.append(
            AnnSearchRequest(
                data=[dense_vector],
                anns_field="dense_vector",
                param=dense_params or {"metric_type": "COSINE"},
                expr=expr,
                expr_params=expr_params,
                limit=limit,
            )
        )

        # 2. BGE-M3 神经稀疏向量检索请求
        if sparse_vector:
            requests.append(
                AnnSearchRequest(
                    data=[sparse_vector],
                    anns_field="sparse_vector",
                    param=sparse_params or {"metric_type": "IP"},
                    expr=expr,
                    expr_params=expr_params,
                    limit=limit,
                )
            )

        # 3. Milvus 2.5 原生 BM25 精确词面检索请求（对股票代码、基金代码、会计科目极有效）
        if bm25_query_text and bm25_query_text.strip():
            requests.append(
                AnnSearchRequest(
                    data=[bm25_query_text.strip()],
                    anns_field="bm25_sparse",
                    param=bm25_params or {"metric_type": "BM25"},
                    expr=expr,
                    expr_params=expr_params,
                    limit=limit,
                )
            )

        return requests
    except Exception as e:
        raise RuntimeError(f"创建 Milvus 混合搜索请求失败: {e}") from e


def execute_hybrid_search_query(
    milvus_client: MilvusClient,
    collection_name: str,
    search_requests: List[AnnSearchRequest],
    ranker_type: str = "rrf",
    rrf_k: int = 60,
    ranker_weights: Optional[Tuple[float, ...]] = None,
    norm_score: bool = True,
    limit: int = 10,
    output_fields: Optional[List[str]] = None,
    search_params: Optional[Dict[str, Any]] = None,
):
    """执行 Milvus 混合搜索。"""
    if milvus_client is None:
        raise ValueError("milvus_client 不能为 None")
    if not search_requests:
        raise ValueError("search_requests 不能为空")

    try:
        if ranker_type == "weighted":
            weights = ranker_weights or tuple(1.0 / len(search_requests) for _ in search_requests)
            ranker = WeightedRanker(*weights, norm_score=norm_score)
        else:
            ranker = RRFRanker(k=rrf_k)

        fields = output_fields or list(DEFAULT_OUTPUT_FIELDS)

        res = milvus_client.hybrid_search(
            collection_name=collection_name,
            reqs=search_requests,
            ranker=ranker,
            limit=limit,
            output_fields=fields,
            search_params=search_params,
        )

        total_hits = sum(len(hits) for hits in res) if res else 0
        logger.info(
            "Milvus 混合搜索完成 (collection=%s, paths=%d, hits=%d)",
            collection_name,
            len(search_requests),
            total_hits,
        )
        return res
    except Exception as e:
        raise RuntimeError(f"执行 Milvus 混合搜索失败 (collection={collection_name}): {e}") from e


def build_financial_filter(
    entity_codes: Optional[List[str]] = None,
    years: Optional[List[int]] = None,
    doc_categories: Optional[List[str]] = None,
    *,
    company_codes: Optional[List[str]] = None,
    doc_types: Optional[List[str]] = None,
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """构造泛化金融 RAG 的 Milvus 标量过滤表达式。

    支持字段：
    - `entity_codes`（向下兼容 `company_codes` 别名）：匹配 `entity_code in {entity_codes}`
    - `years`：匹配 `array_contains_any(covered_years, {years})`，防跨年对比表被误杀
    - `doc_categories`（向下兼容 `doc_types` 别名）：匹配 `doc_category in {doc_categories}`
    """
    clauses: List[str] = []
    params: Dict[str, Any] = {}

    merged_codes = _merge_str_list(entity_codes, company_codes)
    if merged_codes:
        clauses.append("entity_code in {entity_codes}")
        params["entity_codes"] = merged_codes

    merged_years = _merge_int_list(years)
    if merged_years:
        clauses.append("array_contains_any(covered_years, {years})")
        params["years"] = merged_years

    merged_categories = _merge_str_list(doc_categories, doc_types)
    if merged_categories:
        clauses.append("doc_category in {doc_categories}")
        params["doc_categories"] = merged_categories

    if not clauses:
        return None, None

    return " and ".join(clauses), params
