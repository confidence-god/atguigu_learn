"""M4 统一 FastAPI 路由端到端集成测试 & 导入工作流骨架图验证（T-15）。

覆盖清单（对齐 docs/DESIGN.md §7.1 与用户要求）：
1. 输出并断言整个导入工作流（Import Graph）的完整 ASCII / Mermaid 骨架图；
2. 静态页面托管：GET `/`、`/chat`、`/import`；
3. 五存储健康检查：GET `/api/health`（全绿 `ok` 与单点降级 `degraded`）；
4. 文档导入端点：POST `/api/import/upload`（成功 / 非法格式 400）、GET `/api/import/tasks/{task_id}`（状态查询 / 不存在 404）；
5. 文档管理端点：GET `/api/documents`、DELETE `/api/documents/{doc_id}`；
6. 智能问答端点：POST `/api/query`（同步与流式提交）、GET `/api/query/stream/{task_id}`（完整 SSE 事件流解析）；
7. 会话历史端点：GET `/api/history/{session_id}`、DELETE `/api/history/{session_id}`。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List

from bson import ObjectId
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessageChunk
import pytest

from financial_rag.api.document_router import get_document_service
from financial_rag.api.import_router import get_import_service
from financial_rag.api.query_router import get_query_service
from financial_rag.main import create_app, get_health_checker
from financial_rag.processor.import_process import (
    IMPORT_GRAPH_NODE_NAMES,
    get_import_graph_ascii,
    get_import_graph_mermaid,
)
from financial_rag.services.document_service import DocumentService
from financial_rag.services.import_service import ImportService
from financial_rag.services.query_service import QueryService
from financial_rag.utils import task_util


@pytest.fixture(autouse=True)
def _memory_task_backend():
    task_util.configure_task_backend(force_memory=True)
    task_util.reset_memory_tasks()
    yield
    task_util.reset_memory_tasks()


# =============================================================================
# 1. 输出整个导入工作流（Import Graph）的骨架图
# =============================================================================


def test_output_import_graph_skeleton():
    """输出并断言整个导入工作流（Import Graph）的完整 ASCII 与 Mermaid 骨架图。"""
    ascii_diagram = get_import_graph_ascii()
    mermaid_diagram = get_import_graph_mermaid()

    print("\n================ Financial RAG Import Graph (ASCII) ================")
    print(ascii_diagram)
    print("\n================ Financial RAG Import Graph (Mermaid) ================")
    print(mermaid_diagram)

    for node_name in IMPORT_GRAPH_NODE_NAMES:
        assert node_name in ascii_diagram, f"ASCII 骨架图缺少导入节点: {node_name}"
        assert node_name in mermaid_diagram, f"Mermaid 骨架图缺少导入节点: {node_name}"

    assert "__start__" in mermaid_diagram
    assert "__end__" in mermaid_diagram


# =============================================================================
# 2. FastAPI 全端点 TestClient 集成验收
# =============================================================================


class _FakeImportGraphForAPI:
    async def ainvoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "doc_id": "doc_api_001",
            "status": "completed",
            "route_branch": "md",
            "file_name": state.get("file_name", ""),
        }


class _FakeQueryGraphForAPI:
    async def ainvoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "answer": "中国巨石2025年营业收入为158.56亿元[来源1]。",
            "citations": [{"citation_id": "来源1", "label": "中国巨石2025年报 P.10"}],
            "route_type": "rag_only",
            "is_final": True,
        }

    async def astream_events(self, state: Dict[str, Any], *, version: str = "v2") -> AsyncIterator[Dict[str, Any]]:
        assert version == "v2"
        scripted = [
            {
                "event": "on_chain_start",
                "name": "query_analyze",
                "metadata": {"langgraph_node": "query_analyze"},
                "data": {},
            },
            {
                "event": "on_chain_end",
                "name": "query_analyze",
                "metadata": {"langgraph_node": "query_analyze"},
                "data": {"output": {"route_type": "sql_only"}},
            },
            {
                "event": "on_chain_start",
                "name": "generate_answer",
                "metadata": {"langgraph_node": "generate_answer"},
                "data": {},
            },
            # 工具调用分片应被过滤，不出现在 SSE delta 中
            {
                "event": "on_chat_model_stream",
                "name": "ChatOpenAI",
                "metadata": {"langgraph_node": "generate_answer"},
                "data": {
                    "chunk": AIMessageChunk(
                        content="LEAK_TEST",
                        tool_call_chunks=[{"name": "calc_ratio", "args": "{}", "id": "t1", "index": 0}],
                    )
                },
            },
            {
                "event": "on_chat_model_stream",
                "name": "ChatOpenAI",
                "metadata": {"langgraph_node": "generate_answer"},
                "data": {"chunk": AIMessageChunk(content="ROE 排名第一为")},
            },
            {
                "event": "on_chat_model_stream",
                "name": "ChatOpenAI",
                "metadata": {"langgraph_node": "generate_answer"},
                "data": {"chunk": AIMessageChunk(content="贵州茅台[SQL1]。")},
            },
            {
                "event": "on_chain_end",
                "name": "final_output_node",
                "metadata": {"langgraph_node": "final_output_node"},
                "data": {
                    "output": {
                        "answer": "ROE 排名第一为贵州茅台[SQL1]。",
                        "citations": [{"citation_id": "SQL1", "label": "company_financial_metrics"}],
                        "is_final": True,
                    }
                },
            },
        ]
        for ev in scripted:
            yield ev


class _FakePGRepoForAPI:
    def __init__(self) -> None:
        self.docs: Dict[str, Dict[str, Any]] = {
            "doc_api_001": {
                "doc_id": "doc_api_001",
                "file_name": "中国巨石2025年报.pdf",
                "file_ext": ".pdf",
                "file_hash": "hash001",
                "doc_category": "financial_report",
                "entity_type": "company",
                "entity_code": "600176.SH",
                "entity_name": "中国巨石",
                "report_year": 2025,
                "covered_years": [2024, 2025],
                "status": "completed",
                "chunk_count": 20,
                "parent_count": 5,
            }
        }

    def list_docs(self, doc_category=None, status=None, limit=200, offset=0):
        rows = list(self.docs.values())
        if doc_category:
            rows = [r for r in rows if r["doc_category"] == doc_category]
        return rows

    def delete_financial_metrics_by_doc_id(self, doc_id: str) -> int:
        return 3

    def delete_doc_registry(self, doc_id: str) -> int:
        return 1 if self.docs.pop(doc_id, None) else 0


class _FakeMinioForAPI:
    def bucket_exists(self, bucket: str) -> bool:
        return True

    def list_objects(self, bucket: str, prefix: str, recursive: bool = True):
        return []

    def remove_object(self, bucket: str, object_name: str):
        return None


def _parse_sse_payload(raw_text: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip() or block.strip().startswith(":"):
            continue
        ev_name = ""
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                ev_data = line[len("data:") :].strip()
        if ev_name:
            events.append({"event": ev_name, "data": json.loads(ev_data) if ev_data else {}})
    return events


def _build_test_client(tmp_path: Path, *, healthy: bool = True) -> TestClient:
    app = create_app(init_storage_on_startup=False)

    fake_history: Dict[str, List[Dict[str, Any]]] = {
        "sess_hist_1": [
            {
                "_id": ObjectId(),
                "session_id": "sess_hist_1",
                "role": "user",
                "text": "中国巨石营收多少？",
                "rewritten_query": "中国巨石2025年营业收入是多少？",
                "entity_codes": ["600176.SH"],
                "entity_names": ["中国巨石"],
                "route_type": "rag_only",
                "citations": [],
                "ts": 1700000001.0,
            },
            {
                "_id": ObjectId(),
                "session_id": "sess_hist_1",
                "role": "assistant",
                "text": "158.56亿元[来源1]。",
                "rewritten_query": "中国巨石2025年营业收入是多少？",
                "entity_codes": ["600176.SH"],
                "entity_names": ["中国巨石"],
                "route_type": "rag_only",
                "citations": [{"citation_id": "来源1"}],
                "ts": 1700000002.0,
            },
        ]
    }

    import_svc = ImportService(graph=_FakeImportGraphForAPI(), local_base_dir=str(tmp_path))
    doc_svc = DocumentService(
        pg_repo=_FakePGRepoForAPI(),  # type: ignore[arg-type]
        minio_client=_FakeMinioForAPI(),
        delete_milvus_fn=lambda _: {"delete_count": 10},
        delete_parents_fn=lambda _: 4,
    )
    query_svc = QueryService(
        graph=_FakeQueryGraphForAPI(),
        history_getter=lambda sid, limit: fake_history.get(sid, [])[-limit:],
        history_clearer=lambda sid: len(fake_history.pop(sid, [])),
    )

    async def _health_check() -> Dict[str, str]:
        return {
            "milvus": "ok",
            "mongo": "ok",
            "postgres": "ok" if healthy else "error: timeout",
            "redis": "ok",
            "minio": "ok",
        }

    app.dependency_overrides[get_import_service] = lambda: import_svc
    app.dependency_overrides[get_document_service] = lambda: doc_svc
    app.dependency_overrides[get_query_service] = lambda: query_svc
    app.dependency_overrides[get_health_checker] = lambda: _health_check

    return TestClient(app)


def test_frontend_static_and_health_endpoints(tmp_path: Path):
    with _build_test_client(tmp_path, healthy=True) as client:
        for path in ("/", "/chat", "/import"):
            resp = client.get(path)
            assert resp.status_code == 200
            assert "text/html" in resp.headers["content-type"]

        health_ok = client.get("/api/health")
        assert health_ok.status_code == 200
        body = health_ok.json()
        assert body["status"] == "ok"
        assert set(body["dependencies"].keys()) == {"milvus", "mongo", "postgres", "redis", "minio"}

    with _build_test_client(tmp_path, healthy=False) as client_deg:
        health_deg = client_deg.get("/api/health")
        assert health_deg.status_code == 200
        assert health_deg.json()["status"] == "degraded"


def test_import_and_document_management_endpoints(tmp_path: Path):
    with _build_test_client(tmp_path) as client:
        # 1. 非法格式上传 -> 400
        bad_resp = client.post(
            "/api/import/upload",
            files={"file": ("bad.txt", b"hello", "text/plain")},
            data={"doc_category": "auto", "overwrite": "false"},
        )
        assert bad_resp.status_code == 400

        # 2. 合法 MD 上传 -> 200 & 轮询任务状态
        up_resp = client.post(
            "/api/import/upload",
            files={"file": ("demo.md", b"# 2025 Report\nRevenue 100", "text/markdown")},
            data={"doc_category": "financial_report", "overwrite": "true"},
        )
        assert up_resp.status_code == 200
        task_id = up_resp.json()["task_id"]
        assert task_id.startswith("imp_")

        task_resp = client.get(f"/api/import/tasks/{task_id}")
        assert task_resp.status_code == 200
        task_data = task_resp.json()
        assert task_data["status"] in {"processing", "completed"}

        # 不存在的任务 -> 404
        assert client.get("/api/import/tasks/imp_nonexistent").status_code == 404

        # 3. 文档列表查询 & 分类筛选
        list_resp = client.get("/api/documents", params={"doc_category": "financial_report"})
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 1
        assert list_resp.json()["items"][0]["doc_id"] == "doc_api_001"

        # 4. 文档跨库级联删除
        del_resp = client.delete("/api/documents/doc_api_001")
        assert del_resp.status_code == 200
        del_data = del_resp.json()
        assert del_data["doc_id"] == "doc_api_001"
        assert del_data["deleted"] == {
            "milvus": 10,
            "mongo_parents": 4,
            "pg_metrics": 3,
            "minio": 0,
        }
        # 删除后列表应为空
        assert client.get("/api/documents").json()["total"] == 0


def test_query_sync_stream_sse_and_history_endpoints(tmp_path: Path):
    with _build_test_client(tmp_path) as client:
        # 1. 同步问答
        sync_resp = client.post(
            "/api/query",
            json={"query": "中国巨石2025年营收多少？", "session_id": "sess_sync", "is_stream": False},
        )
        assert sync_resp.status_code == 200
        sync_data = sync_resp.json()
        assert sync_data["session_id"] == "sess_sync"
        assert "158.56亿元" in sync_data["answer"]
        assert sync_data["route_type"] == "rag_only"
        assert len(sync_data["citations"]) == 1

        # 2. 流式问答提交 + SSE 端到端消费
        submit_resp = client.post(
            "/api/query",
            json={"query": "ROE 排名前 1 的公司是谁？", "session_id": "sess_stream", "is_stream": True},
        )
        assert submit_resp.status_code == 200
        stream_task_id = submit_resp.json()["task_id"]

        with client.stream("GET", f"/api/query/stream/{stream_task_id}") as sse_resp:
            assert sse_resp.status_code == 200
            assert "text/event-stream" in sse_resp.headers["content-type"]
            raw_stream = "".join(sse_resp.iter_text())

        parsed = _parse_sse_payload(raw_stream)
        event_types = [e["event"] for e in parsed]
        assert "progress" in event_types
        assert "delta" in event_types
        assert event_types[-1] == "final"

        joined_delta = "".join(e["data"]["delta"] for e in parsed if e["event"] == "delta")
        assert joined_delta == "ROE 排名第一为贵州茅台[SQL1]。"
        assert "LEAK_TEST" not in joined_delta

        final_data = parsed[-1]["data"]
        assert final_data["route_type"] == "sql_only"
        assert final_data["session_id"] == "sess_stream"
        assert final_data["citations"][0]["citation_id"] == "SQL1"

        # 3. 会话历史查询与清空
        hist_resp = client.get("/api/history/sess_hist_1", params={"limit": 10})
        assert hist_resp.status_code == 200
        hist_body = hist_resp.json()
        assert hist_body["session_id"] == "sess_hist_1"
        assert len(hist_body["items"]) == 2
        assert hist_body["items"][0]["role"] == "user"
        assert hist_body["items"][1]["citations"] == [{"citation_id": "来源1"}]

        clr_resp = client.delete("/api/history/sess_hist_1")
        assert clr_resp.status_code == 200
        assert clr_resp.json()["deleted_count"] == 2
        assert client.get("/api/history/sess_hist_1").json()["items"] == []
