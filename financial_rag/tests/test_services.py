"""M4 业务服务层核心防线单元测试（T-14）。

聚焦高风险易错边界（零外部中间件依赖）：
1. `QueryService` `astream_events(version="v2")` 桥接：
   - 工具调用轮次（`tool_call_chunks`）与非 `generate_answer` 节点（`query_analyze`/`sql_generate_node`）绝不泄漏到 `DELTA`；
   - 三类终态节点（`final_output_node` / `reject_node` / `clarify_node`）均准确推送 `SSEEvent.FINAL` 且携带 `route_type`；
   - 图执行抛异常或事件流异常中断未达终态时，`except`/`finally` 必推 `SSEEvent.ERROR` 防止前端挂死；
2. `DocumentService` 5 步跨库级联删除：
   - 严格按 `Milvus -> MongoDB -> PG 指标表 -> MinIO -> PG doc_registry` 顺序执行且绝不调用 `drop_collection()`；
   - 前 4 步任一步失败时保留 `doc_registry` 记录（绝不误删注册表）便于重试；
   - 空库/集合不存在场景幂等成功；
3. `ImportService`：
   - 路径穿越文件名清洗、非法扩展名与空文件拦截；
   - 后台导入 `completed` / `skipped` / `failed` 状态回写与暂存目录自动清理。
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List, Optional

from langchain_core.messages import AIMessageChunk
import pytest

from financial_rag.core.exceptions import StorageError
from financial_rag.services.document_service import DocumentService
from financial_rag.services.import_service import ImportService, sanitize_upload_filename
from financial_rag.services.query_service import QueryService, extract_stream_delta_text
from financial_rag.utils import sse_util, task_util


@pytest.fixture(autouse=True)
def _isolate_memory_task_backend():
    task_util.configure_task_backend(force_memory=True)
    task_util.reset_memory_tasks()
    yield
    task_util.reset_memory_tasks()


# =============================================================================
# 1. QueryService: astream_events(v2) -> SSE 桥接防线
# =============================================================================


class _ScriptedEventGraph:
    """按预设事件序列产出 astream_events(version='v2') 的轻量替身。"""

    def __init__(
        self,
        events: List[Dict[str, Any]],
        *,
        raise_after: Optional[int] = None,
        sync_result: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._events = events
        self._raise_after = raise_after
        self._sync_result = sync_result or {}

    async def astream_events(self, state: Dict[str, Any], *, version: str = "v2") -> AsyncIterator[Dict[str, Any]]:
        assert version == "v2"
        for idx, ev in enumerate(self._events):
            if self._raise_after is not None and idx == self._raise_after:
                raise RuntimeError("模拟检索节点底层连接超时")
            yield ev
        if self._raise_after is not None and self._raise_after >= len(self._events):
            raise RuntimeError("模拟检索节点底层连接超时")

    async def ainvoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return dict(self._sync_result)


def _drain_queue(q: asyncio.Queue) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    while not q.empty():
        items.append(q.get_nowait())
    return items


@pytest.mark.asyncio
async def test_query_service_filters_tool_calls_and_non_answer_nodes_from_delta():
    """红线验证：query_analyze JSON 与 calc_tools tool_call_chunks 绝不泄漏至 SSE DELTA。"""
    events = [
        {
            "event": "on_chain_start",
            "name": "query_analyze",
            "metadata": {"langgraph_node": "query_analyze"},
            "data": {},
        },
        # 非 generate_answer 节点的流式 token（如结构化 JSON）——必须拦截
        {
            "event": "on_chat_model_stream",
            "name": "ChatOpenAI",
            "metadata": {"langgraph_node": "query_analyze"},
            "data": {"chunk": AIMessageChunk(content='{"route_type":"hybrid"}')},
        },
        {
            "event": "on_chain_end",
            "name": "query_analyze",
            "metadata": {"langgraph_node": "query_analyze"},
            "data": {"output": {"route_type": "hybrid"}},
        },
        {
            "event": "on_chain_start",
            "name": "generate_answer",
            "metadata": {"langgraph_node": "generate_answer"},
            "data": {},
        },
        # generate_answer 工具调用轮次（含 tool_call_chunks）——必须拦截
        {
            "event": "on_chat_model_stream",
            "name": "ChatOpenAI",
            "metadata": {"langgraph_node": "generate_answer"},
            "data": {
                "chunk": AIMessageChunk(
                    content="不应泄漏的工具调用文本",
                    tool_call_chunks=[{"name": "calc_yoy_growth", "args": '{"current_value":"120"}', "id": "c1", "index": 0}],
                )
            },
        },
        {
            "event": "on_chain_start",
            "name": "calc_tools_node",
            "metadata": {"langgraph_node": "calc_tools_node"},
            "data": {},
        },
        {
            "event": "on_chain_end",
            "name": "calc_tools_node",
            "metadata": {"langgraph_node": "calc_tools_node"},
            "data": {"output": {"tool_call_count": 1}},
        },
        # generate_answer 终态纯文本增量——应当放行
        {
            "event": "on_chat_model_stream",
            "name": "ChatOpenAI",
            "metadata": {"langgraph_node": "generate_answer"},
            "data": {"chunk": AIMessageChunk(content="中国巨石营收同比增长 ")},
        },
        {
            "event": "on_chat_model_stream",
            "name": "ChatOpenAI",
            "metadata": {"langgraph_node": "generate_answer"},
            "data": {"chunk": AIMessageChunk(content="20.00%[来源1]。")},
        },
        {
            "event": "on_chain_end",
            "name": "generate_answer",
            "metadata": {"langgraph_node": "generate_answer"},
            "data": {"output": {}},
        },
        {
            "event": "on_chain_start",
            "name": "final_output_node",
            "metadata": {"langgraph_node": "final_output_node"},
            "data": {},
        },
        {
            "event": "on_chain_end",
            "name": "final_output_node",
            "metadata": {"langgraph_node": "final_output_node"},
            "data": {
                "output": {
                    "answer": "中国巨石营收同比增长 20.00%[来源1]。",
                    "citations": [{"citation_id": "来源1", "label": "中国巨石2025年报 P.12"}],
                    "is_final": True,
                }
            },
        },
    ]

    task_id = "q_test_filter"
    q = sse_util.create_sse_queue(task_id)
    try:
        service = QueryService(graph=_ScriptedEventGraph(events))
        await service.run_query_stream(task_id=task_id, query="中国巨石营收同比", session_id="s_filter")

        emitted = _drain_queue(q)
        deltas = [item["data"]["delta"] for item in emitted if item["event"] == sse_util.SSEEvent.DELTA]
        finals = [item["data"] for item in emitted if item["event"] == sse_util.SSEEvent.FINAL]
        errors = [item["data"] for item in emitted if item["event"] == sse_util.SSEEvent.ERROR]

        assert deltas == ["中国巨石营收同比增长 ", "20.00%[来源1]。"]
        assert not any("route_type" in d or "不应泄漏" in d for d in deltas)
        assert len(errors) == 0
        assert len(finals) == 1
        assert finals[0]["route_type"] == "hybrid"
        assert finals[0]["session_id"] == "s_filter"
        assert len(finals[0]["citations"]) == 1
        assert task_util.get_task_status(task_id) == task_util.TASK_STATUS_COMPLETED
    finally:
        sse_util.remove_sse_queue(task_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terminal_node,route_type,answer_text",
    [
        ("reject_node", "reject", "抱歉，我无法提供具体股票买卖推荐或涨跌预测。"),
        ("clarify_node", "clarify", "请问您想查询哪家上市公司哪一年的净利润？"),
    ],
)
async def test_query_service_terminal_reject_and_clarify_emit_final(
    terminal_node: str, route_type: str, answer_text: str
):
    """三类终态闭环验证：reject_node 与 clarify_node 均必须推送 SSEEvent.FINAL。"""
    events = [
        {
            "event": "on_chain_end",
            "name": "query_analyze",
            "metadata": {"langgraph_node": "query_analyze"},
            "data": {"output": {"route_type": route_type}},
        },
        {
            "event": "on_chain_end",
            "name": terminal_node,
            "metadata": {"langgraph_node": terminal_node},
            "data": {"output": {"answer": answer_text, "citations": [], "is_final": True}},
        },
    ]

    task_id = f"q_test_{route_type}"
    q = sse_util.create_sse_queue(task_id)
    try:
        service = QueryService(graph=_ScriptedEventGraph(events))
        await service.run_query_stream(task_id=task_id, query="测试提问", session_id="s_term")

        emitted = _drain_queue(q)
        finals = [item["data"] for item in emitted if item["event"] == sse_util.SSEEvent.FINAL]
        assert len(finals) == 1
        assert finals[0]["answer"] == answer_text
        assert finals[0]["route_type"] == route_type
        assert finals[0]["citations"] == []
    finally:
        sse_util.remove_sse_queue(task_id)


@pytest.mark.asyncio
async def test_query_service_exception_and_missing_terminal_always_emit_error():
    """异常与静默中断兜底：均必须推送 SSEEvent.ERROR，杜绝前端 SSE 永久挂死。"""
    # 场景 A：图执行中途抛异常
    task_id_err = "q_test_exc"
    q_err = sse_util.create_sse_queue(task_id_err)
    try:
        service = QueryService(
            graph=_ScriptedEventGraph(
                [
                    {
                        "event": "on_chain_start",
                        "name": "query_analyze",
                        "metadata": {"langgraph_node": "query_analyze"},
                        "data": {},
                    }
                ],
                raise_after=1,
            )
        )
        await service.run_query_stream(task_id=task_id_err, query="触发异常", session_id="s_err")
        emitted = _drain_queue(q_err)
        errors = [item["data"] for item in emitted if item["event"] == sse_util.SSEEvent.ERROR]
        assert len(errors) == 1
        assert "模拟检索节点底层连接超时" in errors[0]["error"]
        assert errors[0]["message"] == errors[0]["error"]
        assert task_util.get_task_status(task_id_err) == task_util.TASK_STATUS_FAILED
    finally:
        sse_util.remove_sse_queue(task_id_err)

    # 场景 B：事件流未抛异常但也未触发任何终态节点 -> finally 兜底推送 ERROR
    task_id_silent = "q_test_silent"
    q_silent = sse_util.create_sse_queue(task_id_silent)
    try:
        service = QueryService(graph=_ScriptedEventGraph([]))
        await service.run_query_stream(task_id=task_id_silent, query="静默结束", session_id="s_silent")
        emitted = _drain_queue(q_silent)
        errors = [item["data"] for item in emitted if item["event"] == sse_util.SSEEvent.ERROR]
        assert len(errors) == 1
        assert "未产出终态结果" in errors[0]["error"]
        assert task_util.get_task_status(task_id_silent) == task_util.TASK_STATUS_FAILED
    finally:
        sse_util.remove_sse_queue(task_id_silent)


def test_extract_stream_delta_text_blocks_additional_kwargs_tool_calls():
    chunk = AIMessageChunk(
        content="不应输出",
        additional_kwargs={"tool_calls": [{"id": "tc1", "function": {"name": "calc_ratio"}}]},
    )
    assert extract_stream_delta_text(chunk) == ""


# =============================================================================
# 2. DocumentService: 5 步跨库级联删除顺序、容错与幂等性
# =============================================================================


class _OrderRecordingPG:
    def __init__(self, call_log: List[str], *, fail_metrics: bool = False) -> None:
        self.call_log = call_log
        self.fail_metrics = fail_metrics
        self.docs: Dict[str, Dict[str, Any]] = {
            "doc_001": {
                "doc_id": "doc_001",
                "file_name": "中国巨石2025年报.pdf",
                "file_ext": ".pdf",
                "file_hash": "abc123",
                "doc_category": "financial_report",
                "entity_type": "company",
                "entity_code": "600176.SH",
                "entity_name": "中国巨石",
                "report_year": 2025,
                "covered_years": [2024, 2025],
                "status": "completed",
                "chunk_count": 42,
                "parent_count": 8,
                "created_at": datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc),
                "updated_at": datetime(2026, 3, 1, 10, 5, tzinfo=timezone.utc),
            }
        }

    def list_docs(self, doc_category=None, status=None, limit=200, offset=0):
        rows = list(self.docs.values())
        if doc_category:
            rows = [r for r in rows if r["doc_category"] == doc_category]
        if status:
            rows = [r for r in rows if r["status"] == status]
        return rows[offset : offset + limit]

    def delete_financial_metrics_by_doc_id(self, doc_id: str) -> int:
        self.call_log.append("pg_metrics")
        if self.fail_metrics:
            raise RuntimeError("PG metrics 连接异常")
        return 5

    def delete_doc_registry(self, doc_id: str) -> int:
        self.call_log.append("pg_registry")
        return 1 if self.docs.pop(doc_id, None) else 0


class _OrderRecordingMilvus:
    def __init__(self, call_log: List[str], *, has_col: bool = True) -> None:
        self.call_log = call_log
        self.has_col = has_col

    def has_collection(self, collection_name: str) -> bool:
        return self.has_col

    def delete(self, collection_name: str, filter: str):
        self.call_log.append("milvus")
        assert 'doc_id == "' in filter
        return {"delete_count": 12}

    def drop_collection(self, *args, **kwargs):
        raise AssertionError("红线违背：严禁调用 drop_collection()！")


class _OrderRecordingMinio:
    def __init__(self, call_log: List[str], *, objects_by_prefix: Dict[str, List[str]], fail_remove: bool = False):
        self.call_log = call_log
        self.objects_by_prefix = objects_by_prefix
        self.fail_remove = fail_remove
        self.removed: List[str] = []

    def bucket_exists(self, bucket: str) -> bool:
        return True

    def list_objects(self, bucket: str, prefix: str, recursive: bool = True):
        self.call_log.append(f"minio_list:{prefix}")
        return [SimpleNamespace(object_name=name) for name in self.objects_by_prefix.get(prefix, [])]

    def remove_object(self, bucket: str, object_name: str):
        if self.fail_remove:
            raise RuntimeError("MinIO 删除对象失败")
        self.removed.append(object_name)


@pytest.mark.asyncio
async def test_document_service_cascade_delete_strict_order_and_no_drop():
    """验证 5 步跨库级联删除严格顺序执行，且绝不调用 drop_collection()。"""
    call_log: List[str] = []
    pg = _OrderRecordingPG(call_log)
    milvus = _OrderRecordingMilvus(call_log)
    minio = _OrderRecordingMinio(
        call_log,
        objects_by_prefix={
            "raw/doc_001/": ["raw/doc_001/report.pdf"],
            "images/doc_001/": ["images/doc_001/chart1.png", "images/doc_001/chart2.png"],
        },
    )

    def _del_mongo(doc_id: str) -> int:
        call_log.append("mongo")
        return 8

    service = DocumentService(
        pg_repo=pg,  # type: ignore[arg-type]
        milvus_client=milvus,
        minio_client=minio,
        delete_parents_fn=_del_mongo,
        minio_bucket="finance-rag-files",
    )

    # 先验证列表查询
    listing = await service.list_documents(doc_category="financial_report")
    assert listing.total == 1
    assert listing.items[0].doc_id == "doc_001"

    # 执行 5 步级联删除
    res = await service.delete_document("doc_001")
    assert call_log == [
        "milvus",
        "mongo",
        "pg_metrics",
        "minio_list:raw/doc_001/",
        "minio_list:images/doc_001/",
        "pg_registry",
    ]
    assert res.deleted.milvus == 12
    assert res.deleted.mongo_parents == 8
    assert res.deleted.pg_metrics == 5
    assert res.deleted.minio == 3
    assert "doc_001" not in pg.docs


@pytest.mark.asyncio
async def test_document_service_retains_registry_when_earlier_step_fails():
    """容错防线：前 4 步任一步失败时，绝对保留 doc_registry 记录便于重试清理。"""
    call_log: List[str] = []
    pg = _OrderRecordingPG(call_log)
    milvus = _OrderRecordingMilvus(call_log)
    minio = _OrderRecordingMinio(
        call_log,
        objects_by_prefix={"raw/doc_001/": ["raw/doc_001/report.pdf"]},
        fail_remove=True,
    )

    service = DocumentService(
        pg_repo=pg,  # type: ignore[arg-type]
        milvus_client=milvus,
        minio_client=minio,
        delete_parents_fn=lambda _: (call_log.append("mongo") or 0),  # type: ignore[arg-type]
        minio_bucket="finance-rag-files",
    )

    with pytest.raises(StorageError, match="MinIO"):
        await service.delete_document("doc_001")

    assert "pg_registry" not in call_log
    assert "doc_001" in pg.docs  # 注册表记录完好保留


@pytest.mark.asyncio
async def test_document_service_idempotent_on_empty_stores():
    """幂等防线：各引擎无记录或 Milvus 集合尚不存在时不报错。"""
    call_log: List[str] = []
    pg = _OrderRecordingPG(call_log)
    milvus = _OrderRecordingMilvus(call_log, has_col=False)
    minio = _OrderRecordingMinio(call_log, objects_by_prefix={})

    service = DocumentService(
        pg_repo=pg,  # type: ignore[arg-type]
        milvus_client=milvus,
        minio_client=minio,
        delete_parents_fn=lambda _: 0,
        minio_bucket="finance-rag-files",
    )

    res = await service.delete_document("doc_missing")
    assert res.deleted.milvus == 0
    assert res.deleted.mongo_parents == 0
    assert res.deleted.minio == 0


# =============================================================================
# 3. ImportService: 安全文件名校验、扩展名拦截与后台状态回写
# =============================================================================


class _StubImportGraph:
    def __init__(self, result: Dict[str, Any], *, should_raise: bool = False) -> None:
        self._result = result
        self._should_raise = should_raise

    async def ainvoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if self._should_raise:
            raise RuntimeError("MinerU 解析服务不可用")
        return dict(self._result)


def test_sanitize_upload_filename_prevents_path_traversal():
    assert sanitize_upload_filename("../../etc/report.pdf") == "report.pdf"
    assert sanitize_upload_filename(r"C:\secret\..\财务指标.xlsx") == "财务指标.xlsx"
    with pytest.raises(ValueError):
        sanitize_upload_filename("   ")


@pytest.mark.asyncio
async def test_import_service_validation_and_lifecycle(tmp_path: Path):
    svc = ImportService(
        graph=_StubImportGraph({"doc_id": "doc_xyz", "status": "completed", "route_branch": "md"}),
        local_base_dir=str(tmp_path),
    )

    # 非法扩展名与空文件拦截
    with pytest.raises(ValueError, match="不支持的文件格式"):
        await svc.submit_upload("malware.exe", b"data")
    with pytest.raises(ValueError, match="文件内容为空"):
        await svc.submit_upload("empty.md", b"")

    # 正常异步上传并等待后台任务结束
    resp = await svc.submit_upload("../2025年报.md", b"# Test MD", doc_category="financial_report", overwrite=True)
    assert resp.task_id.startswith("imp_")

    await asyncio.gather(*list(svc._background_tasks))

    status = await svc.get_task_status(resp.task_id)
    assert status is not None
    assert status.status == task_util.TASK_STATUS_COMPLETED
    assert status.doc_id == "doc_xyz"
    # 暂存上传目录应已被自动清理
    assert not (tmp_path / "_uploads" / resp.task_id).exists()

    # SHA-256 重复跳过场景
    skip_svc = ImportService(
        graph=_StubImportGraph(
            {"doc_id": "doc_old", "status": "skipped", "route_branch": "skip", "skip_reason": "SHA-256 重复"}
        ),
        local_base_dir=str(tmp_path),
    )
    skip_resp = await skip_svc.submit_upload("dup.csv", b"a,b\n1,2\n")
    await asyncio.gather(*list(skip_svc._background_tasks))
    skip_status = await skip_svc.get_task_status(skip_resp.task_id)
    assert skip_status is not None
    assert skip_status.status == task_util.TASK_STATUS_SKIPPED
    assert "SHA-256" in skip_status.error_message
