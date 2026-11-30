"""T-02 单元测试：全异步 BaseNode + Redis Hash 任务状态 + asyncio.Queue SSE。"""

import asyncio
import json
from typing import Any, Dict, List
import pytest

from financial_rag.core.exceptions import FinancialRAGError, QueryProcessError
from financial_rag.processor.base_node import BaseNode
from financial_rag.utils import sse_util, task_util


class _FakeRequest:
    """模拟 FastAPI Request 对象。"""

    def __init__(self, disconnect_after: int = 999) -> None:
        self._checks = 0
        self._disconnect_after = disconnect_after

    async def is_disconnected(self) -> bool:
        self._checks += 1
        return self._checks > self._disconnect_after


class _FakeRedis:
    """轻量内存 Redis Hash 替身，用于验证 hset/hget/hgetall/expire/delete 契约。"""

    def __init__(self, fail_on_write: bool = False) -> None:
        self.hashes: Dict[str, Dict[str, str]] = {}
        self.ttls: Dict[str, int] = {}
        self.fail_on_write = fail_on_write

    def ping(self) -> bool:
        return True

    def hset(self, key: str, mapping: Dict[str, str]) -> int:
        if self.fail_on_write:
            raise ConnectionError("redis down")
        bucket = self.hashes.setdefault(key, {})
        bucket.update(mapping)
        return len(mapping)

    def hget(self, key: str, field: str) -> Any:
        return self.hashes.get(key, {}).get(field)

    def hgetall(self, key: str) -> Dict[str, str]:
        return dict(self.hashes.get(key, {}))

    def expire(self, key: str, seconds: int) -> bool:
        self.ttls[key] = seconds
        return True

    def delete(self, key: str) -> int:
        self.ttls.pop(key, None)
        return 1 if self.hashes.pop(key, None) is not None else 0


class _DemoAsyncNode(BaseNode):
    name = "query_analyze"

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        await asyncio.sleep(0.02)
        return {"route_type": "rag_only"}


class _BoomNode(BaseNode):
    name = "sql_subgraph"

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError("boom error")


class _DomainErrorNode(BaseNode):
    name = "rag_subgraph"

    async def process(self, state: Dict[str, Any]) -> Dict[str, Any]:
        raise QueryProcessError("domain fail", node_name=self.name)


@pytest.fixture(autouse=True)
def _isolate_task_backend():
    task_util.configure_task_backend(force_memory=True)
    task_util.reset_memory_tasks()
    yield
    task_util.configure_task_backend(force_memory=True)
    task_util.reset_memory_tasks()


# =============================================================================
# 1. 全异步 BaseNode 测试
# =============================================================================


class TestAsyncBaseNode:
    @pytest.mark.asyncio
    async def test_async_node_tracks_duration_status_and_sse_progress(self) -> None:
        task_id = "task_node_001"
        task_util.update_task_status(task_id, task_util.TASK_STATUS_PROCESSING)
        q = sse_util.create_sse_queue(task_id)

        try:
            node = _DemoAsyncNode()
            out = await node({"task_id": task_id, "is_stream": True})

            assert out == {"route_type": "rag_only"}
            info = task_util.get_task_info(task_id)
            assert info["running_list"] == []
            assert info["done_list"] == ["意图合规分析与实体对齐"]
            assert "意图合规分析与实体对齐" in info["durations"]
            assert info["durations"]["意图合规分析与实体对齐"] >= 0.0

            # 开始与完成各推送 1 次 PROGRESS 事件
            ev1 = q.get_nowait()
            ev2 = q.get_nowait()
            assert ev1["event"] == sse_util.SSEEvent.PROGRESS
            assert ev1["data"]["running_list"] == ["意图合规分析与实体对齐"]
            assert ev2["event"] == sse_util.SSEEvent.PROGRESS
            assert ev2["data"]["done_list"] == ["意图合规分析与实体对齐"]
        finally:
            sse_util.remove_sse_queue(task_id)

    @pytest.mark.asyncio
    async def test_async_node_wraps_generic_exception_and_preserves_domain_error(self) -> None:
        with pytest.raises(FinancialRAGError) as exc_info:
            await _BoomNode()({"task_id": "t_err"})
        assert exc_info.value.node_name == "sql_subgraph"
        assert isinstance(exc_info.value.cause, RuntimeError)

        with pytest.raises(QueryProcessError) as domain_exc:
            await _DomainErrorNode()({"task_id": "t_domain"})
        assert domain_exc.value.node_name == "rag_subgraph"


# =============================================================================
# 2. task_util（内存降级 + Redis Hash 持久化）测试
# =============================================================================


class TestTaskUtil:
    def test_memory_mode_lifecycle_and_v1_chinese_names(self) -> None:
        tid = "task_mem_01"
        task_util.update_task_status(tid, task_util.TASK_STATUS_PROCESSING)
        task_util.add_running_task(tid, "metadata_tag_node")
        task_util.add_running_task(tid, "excel_sql_loader")
        assert task_util.get_running_task_list(tid) == [
            "文档级金融元数据抽取",
            "财务指标清洗入PostgreSQL",
        ]

        task_util.add_done_task(tid, "metadata_tag_node")
        task_util.add_node_duration(tid, "metadata_tag_node", 1.234)
        task_util.set_task_result(tid, "doc_id", "doc_123")
        task_util.set_task_error(tid, "")
        task_util.update_task_status(tid, task_util.TASK_STATUS_COMPLETED)

        info = task_util.get_task_info(tid)
        assert info["status"] == task_util.TASK_STATUS_COMPLETED
        assert info["running_list"] == ["财务指标清洗入PostgreSQL"]
        assert info["done_list"] == ["文档级金融元数据抽取"]
        assert info["durations"] == {"文档级金融元数据抽取": 1.23}
        assert task_util.get_task_result(tid, "doc_id") == "doc_123"

        task_util.clear_task(tid)
        assert task_util.get_task_status(tid) == ""

    def test_redis_hash_backend_sets_ttl_and_reads_aggregated_info(self) -> None:
        fake_redis = _FakeRedis()
        task_util.configure_task_backend(redis_client=fake_redis)

        tid = "task_redis_01"
        task_util.update_task_status(tid, task_util.TASK_STATUS_PROCESSING)
        task_util.add_running_task(tid, "clarify_node")
        task_util.add_done_task(tid, "clarify_node")
        task_util.add_node_duration(tid, "clarify_node", 0.456)
        task_util.set_task_result(tid, "answer", "请明确公司名称")
        task_util.set_task_error(tid, "none")

        redis_key = f"{task_util.TASK_KEY_PREFIX}{tid}"
        assert redis_key in fake_redis.hashes
        assert fake_redis.ttls[redis_key] == task_util.TASK_TTL_SECONDS

        info = task_util.get_task_info(tid)
        assert info["status"] == task_util.TASK_STATUS_PROCESSING
        assert info["running_list"] == []
        assert info["done_list"] == ["反问澄清回复"]
        assert info["durations"] == {"反问澄清回复": 0.46}
        assert info["error_message"] == "none"
        assert task_util.get_task_result(tid, "answer") == "请明确公司名称"

    def test_redis_runtime_failure_falls_back_to_memory(self) -> None:
        broken_redis = _FakeRedis(fail_on_write=True)
        task_util.configure_task_backend(redis_client=broken_redis)

        tid = "task_fallback_01"
        task_util.update_task_status(tid, task_util.TASK_STATUS_FAILED)
        assert task_util.get_task_status(tid) == task_util.TASK_STATUS_FAILED


# =============================================================================
# 3. 异步 asyncio.Queue SSE 测试
# =============================================================================


class TestAsyncSSEUtil:
    @pytest.mark.asyncio
    async def test_sse_stream_closes_and_cleans_up_on_final(self) -> None:
        tid = "sse_final_01"
        sse_util.create_sse_queue(tid)
        req = _FakeRequest()

        async def producer() -> None:
            await sse_util.push_sse_event_async(tid, sse_util.SSEEvent.PROGRESS, {"stage": "rag"})
            await sse_util.push_sse_event_async(tid, sse_util.SSEEvent.DELTA, {"delta": "中国巨石"})
            await sse_util.push_sse_event_async(tid, sse_util.SSEEvent.FINAL, {"answer": "中国巨石营收158亿元"})

        task = asyncio.create_task(producer())
        frames: List[str] = []
        async for frame in sse_util.sse_generator(tid, req, heartbeat_interval=1.0):
            frames.append(frame)
        await task

        assert len(frames) == 3
        assert frames[0].startswith("event: progress\n")
        assert frames[1].startswith("event: delta\n")
        assert frames[2].startswith("event: final\n")
        final_payload = json.loads(frames[2].split("data: ", 1)[1].strip())
        assert final_payload["answer"] == "中国巨石营收158亿元"
        assert sse_util.get_sse_queue(tid) is None

    @pytest.mark.asyncio
    async def test_sse_stream_closes_and_cleans_up_on_error(self) -> None:
        tid = "sse_error_01"
        sse_util.create_sse_queue(tid)
        req = _FakeRequest()

        await sse_util.push_sse_event_async(tid, sse_util.SSEEvent.ERROR, {"message": "SQL 执行异常"})
        frames = [f async for f in sse_util.sse_generator(tid, req, heartbeat_interval=1.0)]

        assert len(frames) == 1
        assert frames[0].startswith("event: error\n")
        assert sse_util.get_sse_queue(tid) is None

    @pytest.mark.asyncio
    async def test_sse_stream_missing_task_yields_error(self) -> None:
        frames = [f async for f in sse_util.sse_generator("non_existent_task", _FakeRequest())]
        assert len(frames) == 1
        assert frames[0].startswith("event: error\n")

    @pytest.mark.asyncio
    async def test_sse_stream_emits_heartbeat_then_final(self) -> None:
        tid = "sse_heartbeat_01"
        sse_util.create_sse_queue(tid)
        req = _FakeRequest()

        async def delayed_final() -> None:
            await asyncio.sleep(0.08)
            await sse_util.push_sse_event_async(tid, sse_util.SSEEvent.FINAL, {"answer": "ok"})

        producer = asyncio.create_task(delayed_final())
        frames = [f async for f in sse_util.sse_generator(tid, req, heartbeat_interval=0.03)]
        await producer

        assert sse_util.SSE_HEARTBEAT_FRAME in frames
        assert frames[-1].startswith("event: final\n")
        assert sse_util.get_sse_queue(tid) is None

    @pytest.mark.asyncio
    async def test_sse_stream_releases_queue_on_client_disconnect(self) -> None:
        tid = "sse_disconnect_01"
        sse_util.create_sse_queue(tid)
        req = _FakeRequest(disconnect_after=0)

        frames = [f async for f in sse_util.sse_generator(tid, req, heartbeat_interval=0.05)]
        assert frames == []
        assert sse_util.get_sse_queue(tid) is None

    @pytest.mark.asyncio
    async def test_push_sse_event_from_worker_thread(self) -> None:
        tid = "sse_thread_01"
        sse_util.create_sse_queue(tid)
        req = _FakeRequest()

        async def push_from_thread() -> None:
            await asyncio.sleep(0.02)
            await asyncio.to_thread(sse_util.push_sse_event, tid, sse_util.SSEEvent.FINAL, {"ok": True})

        t = asyncio.create_task(push_from_thread())
        frames = [f async for f in sse_util.sse_generator(tid, req, heartbeat_interval=1.0)]
        await t

        assert len(frames) == 1
        assert frames[0].startswith("event: final\n")
        assert sse_util.get_sse_queue(tid) is None
