"""任务状态追踪工具（迁移自 knowledge/utils/task_util.py）。

升级项：
1. 更新节点中文名映射以对齐金融 RAG 修正版导入/查询骨架图；
2. 增加线程锁保护并行节点（rag_subgraph / sql_subgraph）同时更新状态时的线程安全；
3. 预留后续平滑切换 Redis 存储的统一接口。
"""

from collections import defaultdict
import threading
from typing import Any, Dict, List

TASK_STATUS_PROCESSING = "processing"
TASK_STATUS_COMPLETED = "completed"
TASK_STATUS_FAILED = "failed"

_lock = threading.Lock()
_tasks_running_list: Dict[str, List[str]] = defaultdict(list)
_tasks_done_list: Dict[str, List[str]] = defaultdict(list)
_tasks_duration: Dict[str, Dict[str, float]] = defaultdict(dict)
_tasks_result: Dict[str, Dict[str, Any]] = defaultdict(dict)
_tasks_status: Dict[str, str] = {}

_NODE_NAME_TO_CN: Dict[str, str] = {
    # --- 金融导入流程节点 ---
    "upload_file": "上传文件",
    "file_router": "文件校验与路由",
    "pdf_to_md_node": "PDF转Markdown(MinerU)",
    "doc_clean_stitch_node": "文档清洗与跨页表格拼接",
    "doc_meta_extract_node": "文档级金融元数据抽取",
    "md_img_node": "金融图表识别与归档",
    "table_extract_summary_node": "财务表格分离与摘要",
    "parent_child_split_node": "父子切分与原表入库",
    "bge_embedding_node": "混合向量生成",
    "import_milvus_node": "写入Milvus向量库",
    "excel_clean_parse_node": "Excel/CSV表头与数值清洗",
    "pg_sql_loader_node": "财务表导入PostgreSQL",
    "schema_catalog_node": "注册表结构元数据目录",
    "error_handler": "异常处理",
    "__end__": "处理完成",
    # --- 金融查询流程节点 ---
    "query_analyze_node": "意图合规分析与实体对齐",
    "query_encode": "查询向量编码",
    "milvus_hybrid_search": "多路混合检索(Dense+Sparse+BM25)",
    "rrf_merge_node": "RRF融合排序",
    "bge_rerank_node": "交叉编码精排与阈值过滤",
    "parent_hydrate_node": "回查完整父块与原表格",
    "schema_retrieve": "检索关联财务表结构",
    "sql_gen_audit_exec": "生成安全SQL并查询",
    "context_merge_node": "双路证据汇合与溯源拼装",
    "generate_answer_node": "金融推理与工具决策",
    "calc_tools_node": "高精度金融指标计算",
    "reject_node": "合规/无数据拦截回复",
    "final_output_node": "合规复核与输出",
}


def _to_cn(node_name: str) -> str:
    return _NODE_NAME_TO_CN.get(node_name, node_name)


def add_running_task(task_id: str, node_name: str) -> None:
    with _lock:
        running = _tasks_running_list[task_id]
        if node_name not in running:
            running.append(node_name)


def add_done_task(task_id: str, node_name: str) -> None:
    with _lock:
        if node_name in _tasks_running_list[task_id]:
            _tasks_running_list[task_id].remove(node_name)
        done = _tasks_done_list[task_id]
        if node_name not in done:
            done.append(node_name)


def get_running_task_list(task_id: str) -> List[str]:
    with _lock:
        return [_to_cn(n) for n in _tasks_running_list.get(task_id, [])]


def get_done_task_list(task_id: str) -> List[str]:
    with _lock:
        return [_to_cn(n) for n in _tasks_done_list.get(task_id, [])]


def get_task_status(task_id: str) -> str:
    with _lock:
        return _tasks_status.get(task_id, "")


def update_task_status(task_id: str, status_name: str) -> None:
    with _lock:
        _tasks_status[task_id] = status_name


def set_task_result(task_id: str, key: str, value: Any) -> None:
    with _lock:
        _tasks_result[task_id][key] = value


def get_task_result(task_id: str, key: str, default: Any = "") -> Any:
    with _lock:
        return _tasks_result.get(task_id, {}).get(key, default)


def add_node_duration(task_id: str, node_name: str, duration: float) -> None:
    with _lock:
        cn_name = _to_cn(node_name)
        _tasks_duration[task_id][cn_name] = round(duration, 2)


def get_node_durations(task_id: str) -> Dict[str, float]:
    with _lock:
        return dict(_tasks_duration.get(task_id, {}))


def get_task_info(task_id: str) -> Dict[str, Any]:
    return {
        "status": get_task_status(task_id),
        "running_list": get_running_task_list(task_id),
        "done_list": get_done_task_list(task_id),
        "durations": get_node_durations(task_id),
    }
