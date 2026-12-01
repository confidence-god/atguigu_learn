"""非结构化文档检索独立子图（`rag_subgraph`，T-11）。

严格遵循 docs/DESIGN.md §5.3(2) 与 AGENTS.md 红线 #1 / #3 / #8：
1. 子图由 4 个全异步 `BaseNode` 组成：
   `query_encode` -> `milvus_hybrid_search` -> `bge_rerank_node` -> `parent_hydrate_node`；
2. 本地 BGE-M3 编码与 FlagReranker 精排全部通过全局 `asyncio.Semaphore(2)` + `asyncio.to_thread` 保护；
3. Milvus 2.5 三路混合检索（Dense + BGE Sparse + Native BM25 + RRF）实现 **3 级标量过滤降级**：
   - Level 1（严格）：`entity_codes + years + doc_categories`
   - Level 2（放宽年份/分类）：命中 `< 3` 时仅保留 `entity_codes` 重试
   - Level 3（全局语义兜底）：仍 `< 3` 时取消标量过滤执行全局检索（`limit=15`）
4. `bge_rerank_node` 施加 **绝对最低分阈值**（默认 `RERANK_MIN_SCORE=0.35`），绝不保底硬塞低分噪声，
   再执行 Top-K（默认 6）与断崖截断去尾噪；
5. `parent_hydrate_node` 按 `parent_id` 一次性批量回表 MongoDB `parent_docs` 并去重，保留最高子块 Rerank 分；
6. 编译子图声明 `input_schema=RagSubgraphInput` / `output_schema=RagSubgraphOutput`，仅向主图输出
   `{"rag_parent_blocks", "rag_top_score"}`，与 `sql_subgraph` 输出键严格互斥，杜绝并行汇合冲突。
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

from langgraph.graph import END, START, StateGraph

from financial_rag.processor.base_node import BaseNode
from financial_rag.processor.query_process.state import (
    RagSubgraphInput,
    RagSubgraphOutput,
    RagSubgraphState,
)
from financial_rag.storage.milvus_schema import get_fin_chunks_collection_name
from financial_rag.utils.milvus_util import (
    DEFAULT_OUTPUT_FIELDS,
    build_financial_filter,
    create_hybrid_search_requests,
    execute_hybrid_search_query,
)

# 检索侧 BGE 推理并发限流信号量（与 DESIGN §2.1 一致，防 CPU/内存尖刺）
BGE_QUERY_SEMAPHORE = asyncio.Semaphore(2)

DEFAULT_MILVUS_LIMIT = 15
DEFAULT_DEGRADE_MIN_HITS = 3
DEFAULT_RERANK_TOP_K = 6
DEFAULT_RERANK_MIN_SCORE = 0.35
DEFAULT_RERANK_CLIFF_GAP = 0.25


def _get_default_rerank_min_score() -> float:
    raw = os.getenv("RERANK_MIN_SCORE", "").strip()
    if not raw:
        return DEFAULT_RERANK_MIN_SCORE
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_RERANK_MIN_SCORE


def _normalize_milvus_hits(raw_result: Any) -> List[Dict[str, Any]]:
    """兼容 pymilvus 不同版本/测试替身的 `hybrid_search` 返回结构，规范化为字典列表。"""
    if not raw_result:
        return []

    first_batch = raw_result[0] if isinstance(raw_result, (list, tuple)) and raw_result else raw_result
    if isinstance(first_batch, dict):
        items: Sequence[Any] = [first_batch]
    elif isinstance(first_batch, (list, tuple)):
        items = first_batch
    else:
        try:
            items = list(first_batch)
        except TypeError:
            return []

    normalized: List[Dict[str, Any]] = []
    for hit in items:
        if isinstance(hit, dict):
            entity = hit.get("entity")
            row = dict(entity) if isinstance(entity, dict) else dict(hit)
            score = hit.get("distance") if hit.get("distance") is not None else hit.get("score")
            if "chunk_id" not in row and hit.get("id") is not None:
                row["chunk_id"] = str(hit.get("id"))
        else:
            entity = getattr(hit, "entity", None)
            if isinstance(entity, dict):
                row = dict(entity)
            elif entity is not None and hasattr(entity, "to_dict"):
                row = dict(entity.to_dict())
            else:
                row = {}
                for field in DEFAULT_OUTPUT_FIELDS:
                    val = getattr(hit, field, None)
                    if val is not None:
                        row[field] = val
            score = getattr(hit, "distance", getattr(hit, "score", None))
            if "chunk_id" not in row and getattr(hit, "id", None) is not None:
                row["chunk_id"] = str(getattr(hit, "id"))

        if score is not None:
            row["milvus_score"] = float(score)
        normalized.append(row)
    return normalized


def _merge_hits_by_chunk_id(
    primary: Sequence[Dict[str, Any]],
    secondary: Sequence[Dict[str, Any]],
    *,
    max_total: int,
) -> List[Dict[str, Any]]:
    """按 chunk_id 去重合并严格检索与降级检索结果，保留严格命中在前的顺序。"""
    merged: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for item in (*primary, *secondary):
        cid = str(item.get("chunk_id") or "").strip()
        key = cid or f"__anon_{len(merged)}_{hash(item.get('content', ''))}"
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
        if len(merged) >= max_total:
            break
    return merged


def _infer_block_type(parent_doc: Optional[Dict[str, Any]], fallback_chunk: Dict[str, Any]) -> str:
    if parent_doc:
        raw = str(parent_doc.get("block_type") or parent_doc.get("doc_type") or "").strip().lower()
        if raw in ("full_table", "chart_detail", "text_parent"):
            return raw
    chunk_type = str(fallback_chunk.get("chunk_type") or "").strip().lower()
    if "table" in chunk_type:
        return "full_table"
    if "chart" in chunk_type or "img" in chunk_type:
        return "chart_detail"
    return "text_parent"


class QueryEncodeNode(BaseNode):
    """查询单次 BGE-M3 混合向量编码节点（Dense + Sparse）。"""

    name: str = "query_encode"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        embed_model: Optional[Any] = None,
        embed_fn: Optional[Callable[[Any, List[str], bool], Dict[str, List[Any]]]] = None,
    ) -> None:
        super().__init__(config=config)
        self._embed_model = embed_model
        self._embed_fn = embed_fn

    def _get_embed_fn(self) -> Callable[[Any, List[str], bool], Dict[str, List[Any]]]:
        if self._embed_fn is not None:
            return self._embed_fn
        from financial_rag.utils.embedding_util import generate_bge_m3_hybrid_vectors

        return generate_bge_m3_hybrid_vectors

    def _get_embed_model(self) -> Any:
        if self._embed_model is not None:
            return self._embed_model
        from financial_rag.utils.client.ai_clients import AIClients

        return AIClients.get_bge_m3_client()

    async def process(self, state: RagSubgraphState) -> Dict[str, Any]:
        query = str(state.get("rewritten_query") or state.get("original_query") or "").strip()
        if not query:
            self.logger.warning("query_encode 收到空查询，跳过编码")
            return {"query_dense_vector": [], "query_sparse_vector": {}}

        model = self._get_embed_model()
        embed_fn = self._get_embed_fn()
        async with BGE_QUERY_SEMAPHORE:
            vectors = await asyncio.to_thread(embed_fn, model, [query], True)

        dense_list = vectors.get("dense") or []
        sparse_list = vectors.get("sparse") or []
        dense_vec = list(dense_list[0]) if dense_list else []
        sparse_vec = dict(sparse_list[0]) if sparse_list else {}

        self.log_step("向量编码", f"dense_dim={len(dense_vec)}, sparse_terms={len(sparse_vec)}")
        return {
            "query_dense_vector": dense_vec,
            "query_sparse_vector": sparse_vec,
        }


class MilvusHybridSearchNode(BaseNode):
    """Milvus 2.5 三路混合检索节点（Dense + BGE Sparse + Native BM25 + 3 级标量过滤降级）。"""

    name: str = "milvus_hybrid_search"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        milvus_client: Optional[Any] = None,
        collection_name: Optional[str] = None,
        limit: int = DEFAULT_MILVUS_LIMIT,
        min_hits_threshold: int = DEFAULT_DEGRADE_MIN_HITS,
        rrf_k: int = 60,
    ) -> None:
        super().__init__(config=config)
        self._milvus_client = milvus_client
        self._collection_name = collection_name
        self.limit = int(limit)
        self.min_hits_threshold = int(min_hits_threshold)
        self.rrf_k = int(rrf_k)

    def _get_milvus_client(self) -> Any:
        if self._milvus_client is not None:
            return self._milvus_client
        from financial_rag.utils.client.storage_clients import StorageClients

        return StorageClients.get_milvus_client()

    async def _run_search(
        self,
        client: Any,
        collection_name: str,
        *,
        dense_vector: List[float],
        sparse_vector: Dict[int, float],
        bm25_query_text: str,
        expr: Optional[str],
        expr_params: Optional[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        reqs = create_hybrid_search_requests(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector or None,
            bm25_query_text=bm25_query_text,
            expr=expr,
            expr_params=expr_params,
            limit=self.limit,
        )
        raw = await asyncio.to_thread(
            execute_hybrid_search_query,
            client,
            collection_name,
            reqs,
            "rrf",
            self.rrf_k,
            None,
            True,
            self.limit,
            list(DEFAULT_OUTPUT_FIELDS),
            None,
        )
        return _normalize_milvus_hits(raw)

    async def process(self, state: RagSubgraphState) -> Dict[str, Any]:
        dense_vec = state.get("query_dense_vector") or []
        sparse_vec = state.get("query_sparse_vector") or {}
        query = str(state.get("rewritten_query") or state.get("original_query") or "").strip()

        if not dense_vec or not query:
            return {"milvus_hits": [], "filter_level": 0}

        collection_name = get_fin_chunks_collection_name(self._collection_name)
        client = self._get_milvus_client()

        has_col_fn = getattr(client, "has_collection", None)
        if callable(has_col_fn):
            exists = await asyncio.to_thread(has_col_fn, collection_name)
            if not exists:
                self.logger.warning("Milvus 集合 '%s' 尚未创建，返回空检索结果", collection_name)
                return {"milvus_hits": [], "filter_level": 0}

        entity_codes = list(state.get("entity_codes") or [])
        years = list(state.get("years") or [])
        doc_categories = list(state.get("doc_categories") or [])

        # 构建 3 级标量过滤降级计划（自动去重避免对相同条件重复检索）
        level1_expr, level1_params = build_financial_filter(
            entity_codes=entity_codes,
            years=years,
            doc_categories=doc_categories,
        )
        level2_expr, level2_params = build_financial_filter(entity_codes=entity_codes)

        plan: List[tuple[int, Optional[str], Optional[Dict[str, Any]]]] = []
        if level1_expr:
            plan.append((1, level1_expr, level1_params))
        if level2_expr and level2_expr != level1_expr:
            plan.append((2, level2_expr, level2_params))
        plan.append((3, None, None))

        accumulated: List[Dict[str, Any]] = []
        final_level = 3

        for level, expr, expr_params in plan:
            final_level = level
            hits = await self._run_search(
                client,
                collection_name,
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
                bm25_query_text=query,
                expr=expr,
                expr_params=expr_params,
            )
            accumulated = _merge_hits_by_chunk_id(accumulated, hits, max_total=self.limit)
            self.log_step(
                "混合检索",
                f"level={level} | expr={expr or 'GLOBAL'} | batch_hits={len(hits)} | total={len(accumulated)}",
            )
            if len(accumulated) >= self.min_hits_threshold:
                break

        return {
            "milvus_hits": accumulated,
            "filter_level": final_level,
        }


class BgeRerankNode(BaseNode):
    """交叉编码精排 + 绝对最低阈值防线 + 断崖截断节点。"""

    name: str = "bge_rerank_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        rerank_model: Optional[Any] = None,
        min_score: Optional[float] = None,
        top_k: int = DEFAULT_RERANK_TOP_K,
        cliff_gap: float = DEFAULT_RERANK_CLIFF_GAP,
    ) -> None:
        super().__init__(config=config)
        self._rerank_model = rerank_model
        self._min_score = min_score
        self.top_k = int(top_k)
        self.cliff_gap = float(cliff_gap)

    def _get_rerank_model(self) -> Any:
        if self._rerank_model is not None:
            return self._rerank_model
        from financial_rag.utils.client.ai_clients import AIClients

        return AIClients.get_bge_rerank_client()

    def _effective_min_score(self) -> float:
        if self._min_score is not None:
            return float(self._min_score)
        return _get_default_rerank_min_score()

    def _apply_cliff_cutoff(self, scored_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """在已通过绝对阈值的 Top-K 文档内执行最大断崖去尾噪。"""
        upper = min(self.top_k, len(scored_docs))
        if upper <= 1:
            return scored_docs[:upper]

        cut_off = upper
        max_gap = 0.0
        for i in range(upper - 1):
            curr_s = float(scored_docs[i]["rerank_score"])
            next_s = float(scored_docs[i + 1]["rerank_score"])
            gap = curr_s - next_s
            if gap >= self.cliff_gap and gap > max_gap:
                max_gap = gap
                cut_off = i + 1

        if cut_off < upper:
            self.log_step("断崖截断", f"cut_off={cut_off}/{upper} (max_gap={max_gap:.4f})")
        return scored_docs[:cut_off]

    async def process(self, state: RagSubgraphState) -> Dict[str, Any]:
        query = str(state.get("rewritten_query") or state.get("original_query") or "").strip()
        candidates = [
            hit
            for hit in (state.get("milvus_hits") or [])
            if isinstance(hit, dict) and str(hit.get("content") or "").strip()
        ]
        if not query or not candidates:
            return {"reranked_chunks": [], "rag_top_score": 0.0}

        reranker = self._get_rerank_model()
        pairs = [(query, str(doc.get("content") or "")) for doc in candidates]

        async with BGE_QUERY_SEMAPHORE:
            raw_scores = await asyncio.to_thread(reranker.compute_score, pairs, normalize=True)

        if isinstance(raw_scores, (int, float)):
            scores = [float(raw_scores)]
        else:
            scores = [float(s) for s in raw_scores]

        scored: List[Dict[str, Any]] = []
        for doc, score in zip(candidates, scores):
            scored.append({**doc, "rerank_score": score, "score": score})

        scored.sort(key=lambda d: d["rerank_score"], reverse=True)
        top_score = round(float(scored[0]["rerank_score"]), 4) if scored else 0.0

        # 绝对最低相关性阈值防线：不设保底，低分噪声全部过滤为空
        threshold = self._effective_min_score()
        qualified = [doc for doc in scored if doc["rerank_score"] >= threshold]
        if not qualified:
            self.log_step(
                "精排阈值拦截",
                f"candidates={len(scored)}, top_score={top_score:.4f} < min_score={threshold:.2f}, 返回空结果",
            )
            return {"reranked_chunks": [], "rag_top_score": top_score}

        selected = self._apply_cliff_cutoff(qualified)
        self.log_step(
            "交叉精排",
            f"candidates={len(scored)} -> qualified={len(qualified)} -> selected={len(selected)} (top_score={top_score:.4f})",
        )
        return {
            "reranked_chunks": selected,
            "rag_top_score": top_score,
        }


class ParentHydrateNode(BaseNode):
    """按 `parent_id` 批量回表 MongoDB `parent_docs` 并去重节点。"""

    name: str = "parent_hydrate_node"

    def __init__(
        self,
        config: Optional[Any] = None,
        *,
        parent_fetcher: Optional[Callable[[List[str]], Dict[str, Dict[str, Any]]]] = None,
    ) -> None:
        super().__init__(config=config)
        self._parent_fetcher = parent_fetcher

    def _get_parent_fetcher(self) -> Callable[[List[str]], Dict[str, Dict[str, Any]]]:
        if self._parent_fetcher is not None:
            return self._parent_fetcher
        from financial_rag.utils.docstore_util import get_parent_docs_by_ids

        return get_parent_docs_by_ids

    async def process(self, state: RagSubgraphState) -> Dict[str, Any]:
        reranked = state.get("reranked_chunks") or []
        if not reranked:
            return {"rag_parent_blocks": []}

        # 1. 按 parent_id 聚合去重，每个父块保留其命中子块的最高 Rerank 分
        grouped: Dict[str, Dict[str, Any]] = {}
        parent_ids_to_fetch: List[str] = []
        standalone_chunks: List[Dict[str, Any]] = []

        for chunk in reranked:
            pid = str(chunk.get("parent_id") or "").strip()
            score = float(chunk.get("rerank_score") if chunk.get("rerank_score") is not None else chunk.get("score") or 0.0)
            if not pid:
                standalone_chunks.append({**chunk, "score": score})
                continue

            if pid not in grouped:
                grouped[pid] = {"best_score": score, "best_chunk": chunk}
                parent_ids_to_fetch.append(pid)
            elif score > grouped[pid]["best_score"]:
                grouped[pid]["best_score"] = score
                grouped[pid]["best_chunk"] = chunk

        # 2. 一次性批量回查 MongoDB parent_docs（to_thread 防阻塞）
        fetched_map: Dict[str, Dict[str, Any]] = {}
        if parent_ids_to_fetch:
            try:
                fetcher = self._get_parent_fetcher()
                fetched_map = await asyncio.to_thread(fetcher, parent_ids_to_fetch)
            except Exception as e:
                self.logger.warning("MongoDB parent_docs 回表失败，回退使用命中子块内容: %s", e)
                fetched_map = {}

        # 3. 拼装回表后的原子父块列表
        hydrated: List[Dict[str, Any]] = []
        for pid in parent_ids_to_fetch:
            info = grouped[pid]
            best_score = round(float(info["best_score"]), 4)
            chunk = info["best_chunk"]
            parent_doc = fetched_map.get(pid)

            if parent_doc and str(parent_doc.get("content") or "").strip():
                block = {
                    "parent_id": pid,
                    "doc_id": parent_doc.get("doc_id") or chunk.get("doc_id") or "",
                    "doc_category": parent_doc.get("doc_category") or chunk.get("doc_category") or "",
                    "block_type": _infer_block_type(parent_doc, chunk),
                    "entity_code": parent_doc.get("entity_code") or parent_doc.get("company_code") or chunk.get("entity_code") or "",
                    "entity_name": parent_doc.get("entity_name") or parent_doc.get("company_name") or chunk.get("entity_name") or "",
                    "report_year": int(parent_doc.get("report_year") or chunk.get("report_year") or 0),
                    "covered_years": list(parent_doc.get("covered_years") or chunk.get("covered_years") or []),
                    "source_file": parent_doc.get("source_file") or parent_doc.get("file_name") or chunk.get("source_file") or "",
                    "section_title": parent_doc.get("section_title") or parent_doc.get("title") or chunk.get("section_title") or "",
                    "page_num": int(parent_doc.get("page_num") or chunk.get("page_num") or 0),
                    "content": str(parent_doc.get("content") or ""),
                    "score": best_score,
                    "rerank_score": best_score,
                }
            else:
                # 兜底：若 MongoDB 未查到父块，回退子块自身，避免丢数据
                block = {
                    "parent_id": pid,
                    "doc_id": chunk.get("doc_id") or "",
                    "doc_category": chunk.get("doc_category") or "",
                    "block_type": _infer_block_type(None, chunk),
                    "entity_code": chunk.get("entity_code") or "",
                    "entity_name": chunk.get("entity_name") or "",
                    "report_year": int(chunk.get("report_year") or 0),
                    "covered_years": list(chunk.get("covered_years") or []),
                    "source_file": chunk.get("source_file") or "",
                    "section_title": chunk.get("section_title") or "",
                    "page_num": int(chunk.get("page_num") or 0),
                    "content": str(chunk.get("content") or ""),
                    "score": best_score,
                    "rerank_score": best_score,
                }
            hydrated.append(block)

        for chunk in standalone_chunks:
            best_score = round(float(chunk.get("score") or 0.0), 4)
            hydrated.append(
                {
                    "parent_id": str(chunk.get("chunk_id") or ""),
                    "doc_id": chunk.get("doc_id") or "",
                    "doc_category": chunk.get("doc_category") or "",
                    "block_type": _infer_block_type(None, chunk),
                    "entity_code": chunk.get("entity_code") or "",
                    "entity_name": chunk.get("entity_name") or "",
                    "report_year": int(chunk.get("report_year") or 0),
                    "covered_years": list(chunk.get("covered_years") or []),
                    "source_file": chunk.get("source_file") or "",
                    "section_title": chunk.get("section_title") or "",
                    "page_num": int(chunk.get("page_num") or 0),
                    "content": str(chunk.get("content") or ""),
                    "score": best_score,
                    "rerank_score": best_score,
                }
            )

        hydrated.sort(key=lambda b: float(b.get("score") or 0.0), reverse=True)
        self.log_step(
            "父块回表",
            f"reranked_chunks={len(reranked)} -> unique_parents={len(hydrated)} (mongo_hits={len(fetched_map)})",
        )
        return {"rag_parent_blocks": hydrated}


def create_rag_subgraph(
    *,
    embed_model: Optional[Any] = None,
    embed_fn: Optional[Callable[[Any, List[str], bool], Dict[str, List[Any]]]] = None,
    milvus_client: Optional[Any] = None,
    collection_name: Optional[str] = None,
    milvus_limit: int = DEFAULT_MILVUS_LIMIT,
    min_hits_threshold: int = DEFAULT_DEGRADE_MIN_HITS,
    rerank_model: Optional[Any] = None,
    rerank_min_score: Optional[float] = None,
    rerank_top_k: int = DEFAULT_RERANK_TOP_K,
    rerank_cliff_gap: float = DEFAULT_RERANK_CLIFF_GAP,
    parent_fetcher: Optional[Callable[[List[str]], Dict[str, Dict[str, Any]]]] = None,
) -> Any:
    """构建并编译独立的异步 `rag_subgraph`（输出键仅限 `rag_parent_blocks` 与 `rag_top_score`）。"""
    workflow = StateGraph(
        RagSubgraphState,
        input_schema=RagSubgraphInput,
        output_schema=RagSubgraphOutput,
    )

    workflow.add_node("query_encode", QueryEncodeNode(embed_model=embed_model, embed_fn=embed_fn))
    workflow.add_node(
        "milvus_hybrid_search",
        MilvusHybridSearchNode(
            milvus_client=milvus_client,
            collection_name=collection_name,
            limit=milvus_limit,
            min_hits_threshold=min_hits_threshold,
        ),
    )
    workflow.add_node(
        "bge_rerank_node",
        BgeRerankNode(
            rerank_model=rerank_model,
            min_score=rerank_min_score,
            top_k=rerank_top_k,
            cliff_gap=rerank_cliff_gap,
        ),
    )
    workflow.add_node("parent_hydrate_node", ParentHydrateNode(parent_fetcher=parent_fetcher))

    workflow.add_edge(START, "query_encode")
    workflow.add_edge("query_encode", "milvus_hybrid_search")
    workflow.add_edge("milvus_hybrid_search", "bge_rerank_node")
    workflow.add_edge("bge_rerank_node", "parent_hydrate_node")
    workflow.add_edge("parent_hydrate_node", END)

    compiled = workflow.compile()
    # 强制流式/astream_events 模式下也仅向主图回写 output_schema 声明的互斥输出键，
    # 避免 hybrid 并行汇合时回传 task_id 等共享输入键触发 INVALID_CONCURRENT_GRAPH_UPDATE
    compiled.stream_channels = list(compiled.output_channels)
    return compiled


rag_subgraph = create_rag_subgraph()
