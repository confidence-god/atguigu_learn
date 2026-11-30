"""T-03 单元测试：Milvus 2.5 集合 Schema、幂等写入与泛化混合检索工具。"""

import json
from typing import Any, Dict, List, Tuple
from pymilvus import DataType, FunctionType, RRFRanker, WeightedRanker
import pytest

from financial_rag.core.exceptions import MilvusError
from financial_rag.storage.milvus_schema import (
    DENSE_VECTOR_DIM,
    build_fin_chunks_index_params,
    build_fin_chunks_schema,
    ensure_fin_chunks_collection,
    prepare_chunk_row,
    upsert_doc_chunks,
)
from financial_rag.utils.milvus_util import (
    DEFAULT_OUTPUT_FIELDS,
    build_financial_filter,
    create_hybrid_search_requests,
    execute_hybrid_search_query,
)


class _FakeMilvusClient:
    """离线 MilvusClient 替身，记录所有调用次序并严禁 drop_collection。"""

    def __init__(self, *, exists: bool = False, raise_on_insert: bool = False) -> None:
        self.exists = exists
        self.raise_on_insert = raise_on_insert
        self.calls: List[Tuple[str, Dict[str, Any]]] = []
        self.drop_called = False

    def has_collection(self, collection_name: str) -> bool:
        self.calls.append(("has_collection", {"collection_name": collection_name}))
        return self.exists

    def create_collection(self, **kwargs: Any) -> None:
        self.calls.append(("create_collection", kwargs))
        self.exists = True

    def load_collection(self, collection_name: str) -> None:
        self.calls.append(("load_collection", {"collection_name": collection_name}))

    def drop_collection(self, collection_name: str) -> None:
        self.drop_called = True
        self.calls.append(("drop_collection", {"collection_name": collection_name}))

    def delete(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(("delete", kwargs))
        return {"delete_count": 2}

    def insert(self, **kwargs: Any) -> Dict[str, Any]:
        if self.raise_on_insert:
            raise RuntimeError("milvus insert timeout")
        self.calls.append(("insert", kwargs))
        return {"insert_count": len(kwargs["data"])}

    def hybrid_search(self, **kwargs: Any) -> List[List[Dict[str, Any]]]:
        self.calls.append(("hybrid_search", kwargs))
        return [[{"chunk_id": "c1", "distance": 0.91}]]


# =============================================================================
# 1. 过滤表达式构造测试（泛化 + 向下兼容）
# =============================================================================


class TestBuildFinancialFilter:
    def test_empty_returns_none(self) -> None:
        assert build_financial_filter() == (None, None)
        assert build_financial_filter(entity_codes=[], years=[], doc_categories=[]) == (None, None)

    def test_full_generalized_filter(self) -> None:
        expr, params = build_financial_filter(
            entity_codes=["600176.SH", "600519.SH"],
            years=[2024, 2025],
            doc_categories=["financial_report", "fund_doc"],
        )
        assert expr == (
            "entity_code in {entity_codes} and "
            "array_contains_any(covered_years, {years}) and "
            "doc_category in {doc_categories}"
        )
        assert params == {
            "entity_codes": ["600176.SH", "600519.SH"],
            "years": [2024, 2025],
            "doc_categories": ["financial_report", "fund_doc"],
        }

    def test_backward_compatible_company_codes_and_doc_types_aliases(self) -> None:
        expr, params = build_financial_filter(
            company_codes=["600176.SH", " 600176.SH ", ""],
            years=["2025", 2025],
            doc_types=["policy"],
        )
        assert expr == (
            "entity_code in {entity_codes} and "
            "array_contains_any(covered_years, {years}) and "
            "doc_category in {doc_categories}"
        )
        assert params == {
            "entity_codes": ["600176.SH"],
            "years": [2025],
            "doc_categories": ["policy"],
        }


# =============================================================================
# 2. 三路混合检索请求组装与执行测试
# =============================================================================


class TestHybridSearchRequests:
    def test_three_path_requests_dense_sparse_bm25(self) -> None:
        expr, expr_params = build_financial_filter(entity_codes=["600176.SH"], years=[2025])
        reqs = create_hybrid_search_requests(
            dense_vector=[0.1, 0.2, 0.3],
            sparse_vector={10: 0.8, 25: 0.4},
            bm25_query_text="中国巨石 600176 营业收入",
            expr=expr,
            expr_params=expr_params,
            limit=15,
        )

        assert len(reqs) == 3
        assert [r.anns_field for r in reqs] == ["dense_vector", "sparse_vector", "bm25_sparse"]
        assert all(r.limit == 15 for r in reqs)
        assert all(r.expr == expr for r in reqs)

    def test_one_and_two_path_requests(self) -> None:
        reqs_dense_only = create_hybrid_search_requests(dense_vector=[0.1, 0.2], bm25_query_text="   ")
        assert [r.anns_field for r in reqs_dense_only] == ["dense_vector"]

        reqs_two_path = create_hybrid_search_requests(
            dense_vector=[0.1, 0.2],
            sparse_vector={1: 0.5},
        )
        assert [r.anns_field for r in reqs_two_path] == ["dense_vector", "sparse_vector"]

    def test_none_dense_vector_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="dense_vector"):
            create_hybrid_search_requests(dense_vector=None)

    def test_execute_hybrid_search_uses_rrf_and_generalized_output_fields(self) -> None:
        client = _FakeMilvusClient(exists=True)
        reqs = create_hybrid_search_requests(
            dense_vector=[0.1] * 4,
            sparse_vector={1: 0.5},
            bm25_query_text="安信宝利 D类份额",
        )

        res = execute_hybrid_search_query(
            milvus_client=client,
            collection_name="fin_chunks_v1",
            search_requests=reqs,
            ranker_type="rrf",
            limit=8,
        )
        assert len(res[0]) == 1
        call_name, kwargs = client.calls[-1]
        assert call_name == "hybrid_search"
        assert isinstance(kwargs["ranker"], RRFRanker)
        assert kwargs["output_fields"] == DEFAULT_OUTPUT_FIELDS
        assert "entity_code" in kwargs["output_fields"]
        assert "doc_category" in kwargs["output_fields"]

        execute_hybrid_search_query(
            milvus_client=client,
            collection_name="fin_chunks_v1",
            search_requests=reqs,
            ranker_type="weighted",
            ranker_weights=(0.5, 0.25, 0.25),
        )
        assert isinstance(client.calls[-1][1]["ranker"], WeightedRanker)


# =============================================================================
# 3. Schema 初始化与幂等写入（严禁 drop_collection）测试
# =============================================================================


class TestMilvusSchemaAndUpsert:
    def test_schema_contains_all_v1_fields_and_chinese_bm25_function(self) -> None:
        schema = build_fin_chunks_schema()
        fields_by_name = {f.name: f for f in schema.fields}

        expected_fields = {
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
            "dense_vector",
            "sparse_vector",
            "bm25_sparse",
        }
        assert set(fields_by_name.keys()) == expected_fields
        assert fields_by_name["chunk_id"].is_primary is True
        assert fields_by_name["dense_vector"].dtype == DataType.FLOAT_VECTOR
        assert fields_by_name["dense_vector"].params["dim"] == DENSE_VECTOR_DIM
        assert fields_by_name["sparse_vector"].dtype == DataType.SPARSE_FLOAT_VECTOR
        assert fields_by_name["bm25_sparse"].dtype == DataType.SPARSE_FLOAT_VECTOR
        assert fields_by_name["covered_years"].dtype == DataType.ARRAY
        assert fields_by_name["covered_years"].element_type == DataType.INT16
        assert fields_by_name["content"].params.get("enable_analyzer") is True
        raw_analyzer = fields_by_name["content"].params.get("analyzer_params")
        parsed_analyzer = json.loads(raw_analyzer) if isinstance(raw_analyzer, str) else raw_analyzer
        assert parsed_analyzer == {"type": "chinese"}

        # BM25 服务端函数校验
        assert len(schema.functions) == 1
        fn = schema.functions[0]
        assert fn.type == FunctionType.BM25
        assert list(fn.input_field_names) == ["content"]
        assert list(fn.output_field_names) == ["bm25_sparse"]

        # 索引校验
        idx = build_fin_chunks_index_params()
        indexed_fields = {item.field_name: item for item in idx}
        assert {"dense_vector", "sparse_vector", "bm25_sparse", "doc_id", "doc_category", "entity_code"} <= set(
            indexed_fields.keys()
        )

    def test_ensure_collection_creates_once_and_never_drops(self) -> None:
        # 场景 A：集合不存在 -> create + load
        client_new = _FakeMilvusClient(exists=False)
        col = ensure_fin_chunks_collection(milvus_client=client_new, collection_name="fin_chunks_v1")
        assert col == "fin_chunks_v1"
        assert [name for name, _ in client_new.calls] == [
            "has_collection",
            "create_collection",
            "load_collection",
        ]
        assert client_new.drop_called is False

        # 场景 B：集合已存在 -> 仅 load，严禁重建或删除
        client_existing = _FakeMilvusClient(exists=True)
        ensure_fin_chunks_collection(milvus_client=client_existing, collection_name="fin_chunks_v1")
        assert [name for name, _ in client_existing.calls] == ["has_collection", "load_collection"]
        assert client_existing.drop_called is False

    def test_upsert_doc_chunks_deletes_before_batched_insert_and_strips_bm25(self) -> None:
        client = _FakeMilvusClient(exists=True)
        rows = [
            {
                "chunk_id": f"c_{i}",
                "parent_id": f"p_{i}",
                "company_code": "600176.SH",
                "company_name": "中国巨石",
                "report_year": 2025,
                "covered_years": [2024, 2025],
                "content": f"测试切片内容 {i}",
                "dense_vector": [0.01] * 4,
                "sparse_vector": {1: 0.9},
                "bm25_sparse": {99: 1.0},  # 应被自动剥离
            }
            for i in range(5)
        ]

        inserted = upsert_doc_chunks(
            doc_id="doc_600176_2025",
            rows=rows,
            milvus_client=client,
            collection_name="fin_chunks_v1",
            batch_size=2,
        )

        assert inserted == 5
        assert client.drop_called is False
        assert [name for name, _ in client.calls] == ["delete", "insert", "insert", "insert"]

        # 校验 delete 过滤器按 doc_id 精确删除
        del_kwargs = client.calls[0][1]
        assert del_kwargs["collection_name"] == "fin_chunks_v1"
        assert del_kwargs["filter"] == 'doc_id == "doc_600176_2025"'

        # 校验 insert 数据规范化（bm25_sparse 已剔除，company_code 映射至 entity_code）
        first_batch = client.calls[1][1]["data"]
        assert len(first_batch) == 2
        assert "bm25_sparse" not in first_batch[0]
        assert first_batch[0]["entity_code"] == "600176.SH"
        assert first_batch[0]["doc_id"] == "doc_600176_2025"

    def test_upsert_empty_rows_only_deletes_and_insert_error_wraps_milvus_error(self) -> None:
        client = _FakeMilvusClient(exists=True)
        assert upsert_doc_chunks("doc_empty", [], milvus_client=client) == 0
        assert [name for name, _ in client.calls] == ["delete"]

        failing_client = _FakeMilvusClient(exists=True, raise_on_insert=True)
        valid_row = prepare_chunk_row(
            "doc_err",
            {
                "chunk_id": "c1",
                "parent_id": "p1",
                "content": "hello",
                "dense_vector": [0.1, 0.2],
                "sparse_vector": {1: 0.2},
            },
        )
        with pytest.raises(MilvusError, match="写入 Milvus 切片失败"):
            upsert_doc_chunks("doc_err", [valid_row], milvus_client=failing_client)
