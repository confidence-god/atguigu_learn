"""M2 集成验证与骨架图测试（T-09 / T-10）。

聚焦高价值易错防线与骨架验证：
1. 输出并断言整个导入工作流（Import Graph）的完整 ASCII / Mermaid 骨架图与全部节点/边；
2. MD 路径端到端：含本地图表 VLM 摘要、大 HTML 表格不切断写 MongoDB、Claim-Check State 体积 < 4 KB、
   Milvus 按 doc_id 先 delete 再 insert 且绝不调用 drop_collection、成功后清理临时目录；
3. SHA-256 重复上传拦截（overwrite=False -> skip）与覆盖重导（overwrite=True 复用 doc_id 并级联清理）；
4. Excel/CSV 财务指标路径：GBK 编码、万元/元强制归一化为亿元、报告期归一化 YYYY-MM-DD、
   反哺 company_master / table_catalog / doc_registry；
5. FAQ 类 CSV 转 Markdown 汇入主干路径；
6. 非法文件格式进入 error 分支安全收敛结束。
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import pytest

from financial_rag.processor.import_process import (
    IMPORT_GRAPH_NODE_NAMES,
    create_import_graph,
    create_initial_import_state,
    estimate_state_json_bytes,
    get_import_graph_ascii,
    get_import_graph_mermaid,
    import_graph,
)
from financial_rag.processor.import_process.nodes import (
    BgeEmbeddingNode,
    ExcelSqlLoaderNode,
    ExcelToFaqMdNode,
    FileRouterNode,
    ImportMilvusNode,
    MdImgNode,
    MetadataTagNode,
    PdfToMdNode,
    TableSummaryAndSplitNode,
)
from financial_rag.prompt.schemas import DocMetadataOutput
from financial_rag.utils import task_util


# =============================================================================
# 轻量内存存储替身（零外部中间件依赖，严格校验红线行为）
# =============================================================================


class _FakePGRepo:
    def __init__(self) -> None:
        self.docs_by_id: Dict[str, Dict[str, Any]] = {}
        self.metrics: Dict[tuple[str, str], Dict[str, Any]] = {}
        self.companies: Dict[str, Dict[str, Any]] = {}
        self.catalogs: Dict[str, Dict[str, Any]] = {}
        self.deleted_metrics_doc_ids: List[str] = []

    def get_doc_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        for doc in self.docs_by_id.values():
            if doc.get("file_hash") == file_hash:
                return dict(doc)
        return None

    def upsert_doc_registry(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        record = dict(self.docs_by_id.get(doc["doc_id"], {}))
        record.update(doc)
        self.docs_by_id[doc["doc_id"]] = record
        return record

    def update_doc_status(self, doc_id: str, status: str, **kwargs: Any) -> bool:
        rec = self.docs_by_id.setdefault(doc_id, {"doc_id": doc_id})
        rec["status"] = status
        for k, v in kwargs.items():
            if v is not None:
                rec[k] = v
        return True

    def upsert_financial_metrics(self, rows: Sequence[Dict[str, Any]]) -> int:
        for row in rows:
            self.metrics[(row["stock_code"], row["report_period"])] = dict(row)
        return len(rows)

    def delete_financial_metrics_by_doc_id(self, doc_id: str) -> int:
        self.deleted_metrics_doc_ids.append(doc_id)
        to_del = [k for k, v in self.metrics.items() if v.get("doc_id") == doc_id]
        for k in to_del:
            del self.metrics[k]
        return len(to_del)

    def upsert_companies(self, companies: Sequence[Dict[str, Any]]) -> int:
        for comp in companies:
            self.companies[comp["company_code"]] = dict(comp)
        return len(companies)

    def upsert_table_catalog(self, catalog: Dict[str, Any]) -> None:
        self.catalogs[catalog["table_name"]] = dict(catalog)

    def count_financial_metrics(self) -> int:
        return len(self.metrics)

    def get_sample_financial_metrics(self, limit: int = 3) -> List[Dict[str, Any]]:
        return list(self.metrics.values())[:limit]


class _FakeMinio:
    def __init__(self) -> None:
        self.uploaded: List[tuple[str, str]] = []

    def fput_object(self, bucket: str, object_name: str, file_path: str) -> None:
        assert Path(file_path).exists()
        self.uploaded.append((bucket, object_name))


class _FakeMilvusClient:
    def __init__(self) -> None:
        self.collections: set[str] = {"fin_chunks_v1"}
        self.rows: List[Dict[str, Any]] = []
        self.call_log: List[str] = []

    def has_collection(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def load_collection(self, collection_name: str) -> None:
        self.call_log.append(f"load:{collection_name}")

    def create_collection(self, collection_name: str, **kwargs: Any) -> None:
        self.collections.add(collection_name)
        self.call_log.append(f"create:{collection_name}")

    def drop_collection(self, collection_name: str) -> None:
        raise AssertionError("严禁在业务导入流程中调用 drop_collection()！")

    def delete(self, collection_name: str, filter: str) -> Dict[str, Any]:
        self.call_log.append(f"delete:{filter}")
        # 解析 doc_id == "xxx"
        doc_id = filter.split('"', 2)[1] if '"' in filter else ""
        before = len(self.rows)
        self.rows = [r for r in self.rows if r.get("doc_id") != doc_id]
        return {"delete_count": before - len(self.rows)}

    def insert(self, collection_name: str, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        self.call_log.append(f"insert:{len(data)}")
        self.rows.extend(data)
        return {"insert_count": len(data)}


class _FakeParentStore:
    def __init__(self) -> None:
        self.docs: Dict[str, Dict[str, Any]] = {}
        self.deleted_doc_ids: List[str] = []

    def upsert(self, parent_docs: List[Dict[str, Any]]) -> int:
        for d in parent_docs:
            self.docs[d["parent_id"]] = dict(d)
        return len(parent_docs)

    def delete_by_doc_id(self, doc_id: str) -> int:
        self.deleted_doc_ids.append(doc_id)
        keys = [k for k, v in self.docs.items() if v.get("doc_id") == doc_id]
        for k in keys:
            del self.docs[k]
        return len(keys)


class _FakeLLM:
    def __init__(self, metadata_output: Optional[DocMetadataOutput] = None) -> None:
        self._meta = metadata_output or DocMetadataOutput(
            doc_category="financial_report",
            entity_type="company",
            entity_code="600176.SH",
            entity_name="中国巨石",
            report_year=2025,
            covered_years=[2024, 2025],
        )

    def with_structured_output(self, schema: Any) -> "_FakeLLM":
        return self

    async def ainvoke(self, messages: Any) -> Any:
        # 若调用自 MetadataTagNode 则返回结构化元数据，否则返回表格摘要文本
        sys_text = getattr(messages[0], "content", "") if messages else ""
        if "元数据归档专家" in sys_text:
            return self._meta

        class _Resp:
            content = "中国巨石2025年合并利润表摘要：营业收入158.56亿元，归母净利润24.45亿元，同比增长15.88%。"

        return _Resp()


def _fake_embed_fn(texts: List[str]) -> Dict[str, List[Any]]:
    return {
        "dense": [[0.01] * 1024 for _ in texts],
        "sparse": [{101: 0.85, 205: 0.42} for _ in texts],
    }


def _build_test_harness(tmp_path: Path, metadata_output: Optional[DocMetadataOutput] = None):
    pg_repo = _FakePGRepo()
    minio = _FakeMinio()
    milvus = _FakeMilvusClient()
    parents = _FakeParentStore()
    llm = _FakeLLM(metadata_output=metadata_output)

    graph = create_import_graph(
        nodes={
            "file_router": FileRouterNode(
                pg_repo=pg_repo,
                minio_client=minio,
                milvus_client=milvus,
                delete_parents_fn=parents.delete_by_doc_id,
                local_base_dir=str(tmp_path / "work"),
                minio_bucket="finance-rag-files",
            ),
            "pdf_to_md_node": PdfToMdNode(),
            "md_img_node": MdImgNode(
                minio_client=minio,
                vlm_summarize_fn=lambda p, title, ctx: "2023-2025年营业收入走势柱状图（单位：亿元）",
                minio_bucket="finance-rag-files",
                minio_endpoint="127.0.0.1:9000",
            ),
            "excel_to_faq_md": ExcelToFaqMdNode(),
            "metadata_tag_node": MetadataTagNode(llm=llm),
            "table_summary_and_split_node": TableSummaryAndSplitNode(
                llm=llm,
                upsert_parents_fn=parents.upsert,
            ),
            "bge_embedding_node": BgeEmbeddingNode(embed_fn=_fake_embed_fn, batch_size=2),
            "import_milvus_node": ImportMilvusNode(
                milvus_client=milvus,
                pg_repo=pg_repo,
                collection_name="fin_chunks_v1",
            ),
            "excel_sql_loader": ExcelSqlLoaderNode(pg_repo=pg_repo),
        }
    )
    return graph, pg_repo, minio, milvus, parents


@pytest.fixture(autouse=True)
def _isolate_task_memory():
    task_util.configure_task_backend(force_memory=True)
    task_util.reset_memory_tasks()
    yield
    task_util.reset_memory_tasks()


# =============================================================================
# 1. 导入主图骨架图输出与拓扑校验
# =============================================================================


class TestImportGraphSkeleton:
    def test_print_and_verify_import_graph_skeleton(self) -> None:
        """输出完整导入工作流 ASCII 与 Mermaid 骨架图，并校验全部节点与连边。"""
        drawable = import_graph.get_graph()
        ascii_diagram = get_import_graph_ascii(import_graph)
        mermaid_diagram = get_import_graph_mermaid(import_graph)

        print("\n" + "=" * 72)
        print("Financial RAG Import Graph 骨架图 (ASCII)")
        print("=" * 72)
        print(ascii_diagram)
        print("\n" + "=" * 72)
        print("Financial RAG Import Graph 骨架图 (Mermaid)")
        print("=" * 72)
        print(mermaid_diagram)

        # 校验全部 9 个业务节点与起止节点均存在
        graph_node_ids = set(drawable.nodes.keys())
        assert "__start__" in graph_node_ids
        assert "__end__" in graph_node_ids
        for node_name in IMPORT_GRAPH_NODE_NAMES:
            assert node_name in graph_node_ids, f"缺少节点: {node_name}"
            assert node_name in ascii_diagram
            assert node_name in mermaid_diagram

        # 校验核心主干与条件路由连边完整无缺
        edges = {(e.source, e.target) for e in drawable.edges}
        expected_edges = {
            ("__start__", "file_router"),
            ("file_router", "pdf_to_md_node"),
            ("file_router", "md_img_node"),
            ("file_router", "excel_to_faq_md"),
            ("file_router", "excel_sql_loader"),
            ("file_router", "__end__"),
            ("pdf_to_md_node", "md_img_node"),
            ("md_img_node", "metadata_tag_node"),
            ("excel_to_faq_md", "metadata_tag_node"),
            ("metadata_tag_node", "table_summary_and_split_node"),
            ("table_summary_and_split_node", "bge_embedding_node"),
            ("bge_embedding_node", "import_milvus_node"),
            ("import_milvus_node", "__end__"),
            ("excel_sql_loader", "__end__"),
        }
        assert expected_edges.issubset(edges)


# =============================================================================
# 2. 关键路径与易错点集成测试
# =============================================================================


class TestImportGraphEndToEnd:
    @pytest.mark.asyncio
    async def test_md_import_claim_check_table_intact_and_sha256_dedup_overwrite(
        self,
        tmp_path: Path,
    ) -> None:
        graph, pg_repo, minio, milvus, parents = _build_test_harness(tmp_path)

        # 构造带本地图表与大 HTML 财务表的 Markdown 文档
        img_dir = tmp_path / "src" / "images"
        img_dir.mkdir(parents=True)
        (img_dir / "rev_chart.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")

        big_html_table = (
            '<table border="1">'
            "<tr><th>项目</th><th>2025年(亿元)</th><th>2024年(亿元)</th></tr>"
            + "".join(f"<tr><td>科目{i}</td><td>{100 + i}.00</td><td>{90 + i}.00</td></tr>" for i in range(40))
            + "</table>"
        )
        md_file = tmp_path / "src" / "中国巨石2025年年度报告.md"
        md_file.write_text(
            "<!-- page: 10 -->\n"
            "# 第一节 经营概览\n"
            "公司 2025 年持续领跑玻璃纤维行业。\n\n"
            "![](images/rev_chart.png)\n\n"
            "## 1.2 核心财务报表\n"
            f"{big_html_table}\n",
            encoding="utf-8",
        )

        # 1) 首次导入：跑通完整 MD 路径
        state1 = create_initial_import_state(str(md_file), task_id="task_md_01")
        result1 = await graph.ainvoke(state1)

        assert result1["route_branch"] == "md"
        assert result1["status"] == "completed"
        assert result1["parent_count"] >= 2
        assert result1["chunk_count"] >= 2
        doc_id = result1["doc_id"]

        # 校验 Claim-Check 轻量 State 红线（< 4 KB，不含全文/向量）
        state_bytes = estimate_state_json_bytes(result1)
        assert state_bytes < 4096, f"State 快照过大: {state_bytes} bytes"

        # 校验完整 HTML 原表完好存入 MongoDB parent_docs（未切断）
        full_tables = [d for d in parents.docs.values() if d["block_type"] == "full_table"]
        assert len(full_tables) == 1
        assert full_tables[0]["content"] == big_html_table

        # 校验 Milvus 幂等写入顺序：先 delete(doc_id) 再 insert，且严禁 drop_collection
        assert any(c.startswith("delete:") for c in milvus.call_log)
        assert any(c.startswith("insert:") for c in milvus.call_log)
        assert milvus.call_log.index(next(c for c in milvus.call_log if c.startswith("delete:"))) < milvus.call_log.index(
            next(c for c in milvus.call_log if c.startswith("insert:"))
        )
        assert len(milvus.rows) == result1["chunk_count"]
        assert pg_repo.docs_by_id[doc_id]["status"] == "completed"
        # 校验原文件与图表均上传至 MinIO
        assert any(obj.startswith(f"raw/{doc_id}/") for _, obj in minio.uploaded)
        assert any(obj.startswith(f"images/{doc_id}/") for _, obj in minio.uploaded)
        # 校验完成后自动清理临时 work_dir
        assert not Path(result1["work_dir"]).exists()

        # 2) 重复上传（overwrite=False）：触发 SHA-256 跳过拦截
        state2 = create_initial_import_state(str(md_file), task_id="task_md_02", overwrite=False)
        result2 = await graph.ainvoke(state2)
        assert result2["route_branch"] == "skip"
        assert result2["status"] == "skipped"
        assert result2["doc_id"] == doc_id
        assert "SHA-256" in result2["skip_reason"]

        # 3) 覆盖重导（overwrite=True）：复用原 doc_id 并先清理旧数据再重导
        state3 = create_initial_import_state(str(md_file), task_id="task_md_03", overwrite=True)
        result3 = await graph.ainvoke(state3)
        assert result3["status"] == "completed"
        assert result3["doc_id"] == doc_id
        assert doc_id in parents.deleted_doc_ids
        assert doc_id in pg_repo.deleted_metrics_doc_ids
        assert len(milvus.rows) == result3["chunk_count"]

    @pytest.mark.asyncio
    async def test_excel_csv_financial_metrics_normalization_and_catalog_sync(
        self,
        tmp_path: Path,
    ) -> None:
        graph, pg_repo, _, _, _ = _build_test_harness(tmp_path)

        # 构造 GBK 编码 + 万元/元混合单位 + 中文报告期 CSV
        csv_file = tmp_path / "akshare_metrics.csv"
        csv_content = (
            "股票代码,股票简称,报告期,营业总收入(万元),营收同比,归母净利润(元),ROE,市盈率,所属行业\n"
            "600176.SH,中国巨石,2025年报,\"1,585,600\",+4.32%,\"2,445,000,000\",11.50%,18.2,建筑材料\n"
            "000001.SZ,平安银行,2026三季报,\"12,000,000\",-1.20%,\"35,000,000,000\",10.80%,6.5,银行\n"
        )
        csv_file.write_bytes(csv_content.encode("gb18030"))

        state = create_initial_import_state(str(csv_file), task_id="task_excel_01")
        result = await graph.ainvoke(state)

        assert result["route_branch"] == "excel"
        assert result["status"] == "completed"
        assert result["sql_rows_upserted"] == 2
        assert result["covered_years"] == [2025, 2026]
        assert estimate_state_json_bytes(result) < 4096

        # 验证强制单位换算为亿元 + 报告期 YYYY-MM-DD
        row_jushi = pg_repo.metrics[("600176.SH", "2025-12-31")]
        assert row_jushi["revenue"] == Decimal("158.5600")
        assert row_jushi["net_profit"] == Decimal("24.4500")
        assert row_jushi["source_unit"] == "万元/元"

        row_pingan = pg_repo.metrics[("000001.SZ", "2026-09-30")]
        assert row_pingan["revenue"] == Decimal("1200.0000")
        assert row_pingan["net_profit"] == Decimal("350.0000")

        # 验证 company_master 与 table_catalog 同步更新
        assert "600176.SH" in pg_repo.companies
        assert "000001.SZ" in pg_repo.companies
        catalog = pg_repo.catalogs["fin_data.company_financial_metrics"]
        assert catalog["currency_unit"] == "亿元"
        assert catalog["row_count"] == 2
        assert len(catalog["sample_rows"]) == 2
        assert pg_repo.docs_by_id[result["doc_id"]]["status"] == "completed"

    @pytest.mark.asyncio
    async def test_faq_csv_routes_through_excel_to_faq_md_and_enters_milvus(
        self,
        tmp_path: Path,
    ) -> None:
        faq_meta = DocMetadataOutput(
            doc_category="faq",
            entity_type="general",
            entity_code="",
            entity_name="基金申赎常见问题",
            report_year=0,
            covered_years=[],
        )
        graph, pg_repo, _, milvus, parents = _build_test_harness(tmp_path, metadata_output=faq_meta)

        faq_csv = tmp_path / "fund_faq.csv"
        faq_csv.write_text(
            "问题,标准答案,分类\n"
            "基金D类份额是否收取申购费？,不收取申购费，但按日计提0.40%年化销售服务费。,基金费率\n"
            "赎回资金几个交易日到账？,一般为T+3至T+4个交易日到账。,交易规则\n",
            encoding="utf-8-sig",
        )

        state = create_initial_import_state(
            str(faq_csv),
            task_id="task_faq_01",
            requested_category="faq",
        )
        result = await graph.ainvoke(state)

        assert result["route_branch"] == "faq_table"
        assert result["doc_category"] == "faq"
        assert result["status"] == "completed"
        assert result["chunk_count"] >= 1
        assert len(milvus.rows) == result["chunk_count"]
        assert all(r["doc_category"] == "faq" for r in milvus.rows)
        assert any("销售服务费" in p["content"] for p in parents.docs.values())
        assert pg_repo.docs_by_id[result["doc_id"]]["status"] == "completed"

    @pytest.mark.asyncio
    async def test_unsupported_extension_routes_to_error_and_ends_cleanly(
        self,
        tmp_path: Path,
    ) -> None:
        graph, _, _, _, _ = _build_test_harness(tmp_path)

        bad_file = tmp_path / "notes.docx"
        bad_file.write_text("unsupported", encoding="utf-8")

        state = create_initial_import_state(str(bad_file), task_id="task_err_01")
        result = await graph.ainvoke(state)

        assert result["route_branch"] == "error"
        assert result["status"] == "failed"
        assert "不支持的文件格式" in result["error_message"]
