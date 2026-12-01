"""任务状态追踪工具（V1 升级版：Redis Hash 持久化 + 自动内存降级）。

设计要点（对齐 docs/DESIGN.md §3.3 & TASKS T-02）：
1. 完整对齐 V1 导入工作流与查询工作流（5 态路由 + 对称子图 + 计算沙箱）全部节点中文映射；
2. 优先使用 Redis Hash 存储（Key: `finrag:task:{task_id}`，字段: status / running_list /
   done_list / durations / result / error，TTL 统一 86400 秒防内存泄漏）；
3. 当测试环境未配置 REDIS_URL 或 Redis 不可达时，自动无缝降级至线程安全内存字典，
   保障离线单测零外部依赖。
"""

from collections import defaultdict
import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

TASK_STATUS_PROCESSING = "processing"
TASK_STATUS_COMPLETED = "completed"
TASK_STATUS_FAILED = "failed"
TASK_STATUS_SKIPPED = "skipped"

TASK_KEY_PREFIX = "finrag:task:"
TASK_TTL_SECONDS = 86400

_lock = threading.Lock()

# 内存降级存储
_mem_running_list: Dict[str, List[str]] = defaultdict(list)
_mem_done_list: Dict[str, List[str]] = defaultdict(list)
_mem_duration: Dict[str, Dict[str, float]] = defaultdict(dict)
_mem_result: Dict[str, Dict[str, Any]] = defaultdict(dict)
_mem_status: Dict[str, str] = {}
_mem_error: Dict[str, str] = {}

# Redis 客户端缓存与降级控制（支持测试注入）
_redis_client: Optional[Any] = None
_redis_initialized: bool = False
_force_memory: bool = False

_NODE_NAME_TO_CN: Dict[str, str] = {
    # --- V1 金融导入工作流节点（Import Graph）---
    "upload_file": "上传文件",
    "file_router": "文件校验与路由",
    "pdf_to_md_node": "PDF转Markdown(MinerU)",
    "md_img_node": "金融图表识别与归档",
    "excel_to_faq_md": "FAQ表格转Markdown",
    "metadata_tag_node": "文档级金融元数据抽取",
    "table_summary_and_split_node": "表格摘要与父子切分",
    "bge_embedding_node": "混合向量生成",
    "import_milvus_node": "写入Milvus向量库",
    "excel_sql_loader": "财务指标清洗入PostgreSQL",
    "error_handler": "异常处理",
    "__end__": "处理完成",
    # --- V1 金融查询工作流节点（Query Graph）---
    "query_analyze": "意图合规分析与实体对齐",
    "query_analyze_node": "意图合规分析与实体对齐",
    "hybrid_dispatch": "双路混合检索分发",
    "rag_subgraph": "非结构化文档混合检索",
    "rag_subgraph_hybrid": "非结构化文档混合检索",
    "query_encode": "查询向量编码",
    "milvus_hybrid_search": "多路混合检索(Dense+Sparse+BM25)",
    "rrf_merge_node": "RRF融合排序",
    "bge_rerank_node": "交叉编码精排与阈值过滤",
    "parent_hydrate_node": "回查完整父块与原表格",
    "sql_subgraph": "结构化财务表SQL查询",
    "sql_subgraph_hybrid": "结构化财务表SQL查询",
    "sql_generate_node": "生成只读财务SQL",
    "sql_audit_and_execute_node": "SQL安全审计与只读执行",
    "context_merge_node": "双路证据汇合与溯源拼装",
    "generate_answer": "金融推理与答案生成",
    "generate_answer_node": "金融推理与答案生成",
    "calc_tools_node": "高精度金融指标计算",
    "clarify_node": "反问澄清回复",
    "reject_node": "合规/无数据拦截回复",
    "final_output_node": "合规复核与输出",
}


def configure_task_backend(
    *,
    redis_client: Optional[Any] = None,
    force_memory: bool = False,
) -> None:
    """显式配置任务状态存储后端（主要用于单元测试切换内存模式或注入 Mock Redis）。"""
    global _redis_client, _redis_initialized, _force_memory
    with _lock:
        _force_memory = force_memory
        if force_memory:
            _redis_client = None
            _redis_initialized = True
        elif redis_client is not None:
            _redis_client = redis_client
            _redis_initialized = True
        else:
            _redis_client = None
            _redis_initialized = False


def reset_memory_tasks() -> None:
    """清空内存降级存储中的全部任务数据（供单元测试隔离使用）。"""
    with _lock:
        _mem_running_list.clear()
        _mem_done_list.clear()
        _mem_duration.clear()
        _mem_result.clear()
        _mem_status.clear()
        _mem_error.clear()


def _task_key(task_id: str) -> str:
    return f"{TASK_KEY_PREFIX}{task_id}"


def _get_redis() -> Optional[Any]:
    """懒获取 Redis 客户端；不可用时自动降级返回 None。"""
    global _redis_client, _redis_initialized
    if _force_memory:
        return None
    if _redis_initialized:
        return _redis_client

    _redis_initialized = True
    if not os.getenv("REDIS_URL", "").strip():
        logger.debug("未配置 REDIS_URL，任务状态存储自动降级为内存模式")
        _redis_client = None
        return None

    try:
        from financial_rag.utils.client.storage_clients import StorageClients

        client = StorageClients.get_redis_client()
        client.ping()
        _redis_client = client
        logger.info("任务状态追踪已接入 Redis Hash 后端 (TTL=%ds)", TASK_TTL_SECONDS)
    except Exception as e:
        logger.warning("Redis 不可用，任务状态追踪自动降级为内存模式: %s", e)
        _redis_client = None
    return _redis_client


def _fallback_to_memory(exc: Exception) -> None:
    """运行期 Redis 异常时降级到内存，避免影响主流程。"""
    global _redis_client, _redis_initialized
    logger.warning("Redis 读写异常，已降级到内存存储: %s", exc)
    _redis_client = None
    _redis_initialized = True


def _load_json_field(client: Any, task_id: str, field: str, default: Any) -> Any:
    raw = client.hget(_task_key(task_id), field)
    if not raw:
        return default
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        return json.loads(raw)
    except Exception:
        return default


def _save_hash_fields(client: Any, task_id: str, mapping: Dict[str, str]) -> None:
    key = _task_key(task_id)
    client.hset(key, mapping=mapping)
    client.expire(key, TASK_TTL_SECONDS)


def _to_cn(node_name: str) -> str:
    return _NODE_NAME_TO_CN.get(node_name, node_name)


def add_running_task(task_id: str, node_name: str) -> None:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                running: List[str] = _load_json_field(client, task_id, "running_list", [])
                if node_name not in running:
                    running.append(node_name)
                _save_hash_fields(client, task_id, {"running_list": json.dumps(running, ensure_ascii=False)})
                return
            except Exception as e:
                _fallback_to_memory(e)

        running = _mem_running_list[task_id]
        if node_name not in running:
            running.append(node_name)


def add_done_task(task_id: str, node_name: str) -> None:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                running: List[str] = _load_json_field(client, task_id, "running_list", [])
                if node_name in running:
                    running.remove(node_name)
                done: List[str] = _load_json_field(client, task_id, "done_list", [])
                if node_name not in done:
                    done.append(node_name)
                _save_hash_fields(
                    client,
                    task_id,
                    {
                        "running_list": json.dumps(running, ensure_ascii=False),
                        "done_list": json.dumps(done, ensure_ascii=False),
                    },
                )
                return
            except Exception as e:
                _fallback_to_memory(e)

        if node_name in _mem_running_list[task_id]:
            _mem_running_list[task_id].remove(node_name)
        done = _mem_done_list[task_id]
        if node_name not in done:
            done.append(node_name)


def get_running_task_list(task_id: str) -> List[str]:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                running: List[str] = _load_json_field(client, task_id, "running_list", [])
                return [_to_cn(n) for n in running]
            except Exception as e:
                _fallback_to_memory(e)
        return [_to_cn(n) for n in _mem_running_list.get(task_id, [])]


def get_done_task_list(task_id: str) -> List[str]:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                done: List[str] = _load_json_field(client, task_id, "done_list", [])
                return [_to_cn(n) for n in done]
            except Exception as e:
                _fallback_to_memory(e)
        return [_to_cn(n) for n in _mem_done_list.get(task_id, [])]


def get_task_status(task_id: str) -> str:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                val = client.hget(_task_key(task_id), "status")
                if isinstance(val, bytes):
                    val = val.decode("utf-8")
                return str(val or "")
            except Exception as e:
                _fallback_to_memory(e)
        return _mem_status.get(task_id, "")


def update_task_status(task_id: str, status_name: str) -> None:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                _save_hash_fields(client, task_id, {"status": status_name})
                return
            except Exception as e:
                _fallback_to_memory(e)
        _mem_status[task_id] = status_name


def set_task_error(task_id: str, error_message: str) -> None:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                _save_hash_fields(client, task_id, {"error": error_message})
                return
            except Exception as e:
                _fallback_to_memory(e)
        _mem_error[task_id] = error_message


def get_task_error(task_id: str) -> str:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                val = client.hget(_task_key(task_id), "error")
                if isinstance(val, bytes):
                    val = val.decode("utf-8")
                return str(val or "")
            except Exception as e:
                _fallback_to_memory(e)
        return _mem_error.get(task_id, "")


def set_task_result(task_id: str, key: str, value: Any) -> None:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                result: Dict[str, Any] = _load_json_field(client, task_id, "result", {})
                result[key] = value
                _save_hash_fields(client, task_id, {"result": json.dumps(result, ensure_ascii=False, default=str)})
                return
            except Exception as e:
                _fallback_to_memory(e)
        _mem_result[task_id][key] = value


def get_task_result(task_id: str, key: str, default: Any = "") -> Any:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                result: Dict[str, Any] = _load_json_field(client, task_id, "result", {})
                return result.get(key, default)
            except Exception as e:
                _fallback_to_memory(e)
        return _mem_result.get(task_id, {}).get(key, default)


def add_node_duration(task_id: str, node_name: str, duration: float) -> None:
    with _lock:
        cn_name = _to_cn(node_name)
        rounded = round(float(duration), 2)
        client = _get_redis()
        if client is not None:
            try:
                durations: Dict[str, float] = _load_json_field(client, task_id, "durations", {})
                durations[cn_name] = rounded
                _save_hash_fields(client, task_id, {"durations": json.dumps(durations, ensure_ascii=False)})
                return
            except Exception as e:
                _fallback_to_memory(e)
        _mem_duration[task_id][cn_name] = rounded


def get_node_durations(task_id: str) -> Dict[str, float]:
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                durations: Dict[str, float] = _load_json_field(client, task_id, "durations", {})
                return dict(durations)
            except Exception as e:
                _fallback_to_memory(e)
        return dict(_mem_duration.get(task_id, {}))


def get_task_info(task_id: str) -> Dict[str, Any]:
    """获取任务聚合视图（单次读取 Redis Hash 减少网络往返）。"""
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                raw_map = client.hgetall(_task_key(task_id)) or {}
                decoded = {
                    (k.decode("utf-8") if isinstance(k, bytes) else k): (
                        v.decode("utf-8") if isinstance(v, bytes) else v
                    )
                    for k, v in raw_map.items()
                }
                running = json.loads(decoded.get("running_list") or "[]")
                done = json.loads(decoded.get("done_list") or "[]")
                durations = json.loads(decoded.get("durations") or "{}")
                return {
                    "status": decoded.get("status", ""),
                    "running_list": [_to_cn(n) for n in running],
                    "done_list": [_to_cn(n) for n in done],
                    "durations": durations,
                    "error_message": decoded.get("error", ""),
                }
            except Exception as e:
                _fallback_to_memory(e)

        return {
            "status": _mem_status.get(task_id, ""),
            "running_list": [_to_cn(n) for n in _mem_running_list.get(task_id, [])],
            "done_list": [_to_cn(n) for n in _mem_done_list.get(task_id, [])],
            "durations": dict(_mem_duration.get(task_id, {})),
            "error_message": _mem_error.get(task_id, ""),
        }


def clear_task(task_id: str) -> None:
    """删除指定任务状态。"""
    with _lock:
        client = _get_redis()
        if client is not None:
            try:
                client.delete(_task_key(task_id))
            except Exception as e:
                _fallback_to_memory(e)
        _mem_running_list.pop(task_id, None)
        _mem_done_list.pop(task_id, None)
        _mem_duration.pop(task_id, None)
        _mem_result.pop(task_id, None)
        _mem_status.pop(task_id, None)
        _mem_error.pop(task_id, None)
