"""Milvus 2.5 混合检索工具模块。

迁移自 knowledge/utils/milvus_util.py，并升级适配金融 RAG：
1. 支持 Milvus 2.5 原生三路混合检索（Dense + BGE Sparse + BM25 Full-Text）；
2. 支持 RRFRanker 与 WeightedRanker 两种服务端融合排序器；
3. 新增金融场景标量过滤表达式构造器（公司代码列表 + 覆盖年份数组 + 文档类型）。
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker, WeightedRanker

logger = logging.getLogger(__name__)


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
    """构建 Milvus 2.5 混合检索请求列表（支持 2 路或 3 路）。

    Args:
        dense_vector: BGE-M3 稠密向量。
        sparse_vector: BGE-M3 稀疏向量（可选）。
        bm25_query_text: Milvus 2.5 原生 BM25 原文查询字符串（可选，对应 bm25_sparse 字段）。
        expr: Milvus 标量过滤表达式。
        expr_params: 标量过滤模板参数。
        limit: 每路召回上限。
    """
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

        # 3. Milvus 2.5 原生 BM25 精确词面检索请求（对股票代码、会计科目极有效）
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
    """执行 Milvus 混合搜索。

    Args:
        ranker_type: "rrf" 使用服务端 RRFRanker（默认推荐），"weighted" 使用 WeightedRanker。
        rrf_k: RRF 平滑常数，默认 60。
        ranker_weights: 当 ranker_type="weighted" 时各路权重，长度需与 search_requests 一致。
    """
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

        fields = output_fields or [
            "chunk_id",
            "doc_id",
            "parent_id",
            "chunk_type",
            "content",
            "company_code",
            "company_name",
            "report_year",
            "page_num",
        ]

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
            f"Milvus 混合搜索完成 (collection={collection_name}, paths={len(search_requests)}, hits={total_hits})"
        )
        return res
    except Exception as e:
        raise RuntimeError(f"执行 Milvus 混合搜索失败 (collection={collection_name}): {e}") from e


def build_financial_filter(
    company_codes: Optional[List[str]] = None,
    years: Optional[List[int]] = None,
    doc_types: Optional[List[str]] = None,
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """构造金融 RAG 的 Milvus 标量过滤表达式（支持多公司与多覆盖年份）。

    注意：针对多年度对比财报，年份过滤匹配 `covered_years` 数组字段（ARRAY<INT16>），
    避免 2024 年报中包含的 2023 对比表被误杀。
    """
    clauses: List[str] = []
    params: Dict[str, Any] = {}

    if company_codes:
        clauses.append("company_code in {company_codes}")
        params["company_codes"] = company_codes

    if years:
        clauses.append("array_contains_any(covered_years, {years})")
        params["years"] = [int(y) for y in years]

    if doc_types:
        clauses.append("doc_type in {doc_types}")
        params["doc_types"] = doc_types

    if not clauses:
        return None, None

    return " and ".join(clauses), params
