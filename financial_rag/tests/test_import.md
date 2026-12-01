Ran list sample files in finance_doc

测试单个文件的后端完整导入流程，按下面 **4 步** 走最稳妥（推荐先用 `finance_doc/` 中体量最小的 `附件1：证券期货投资者适当性管理办法.pdf`（135 KB）或 `中国巨石：中国巨石2026年第三季度报告.pdf`（196 KB）做首次联调）：

---

### 第 1 步：确认环境与中间件就绪
1. 确认 `financial_rag/.env` 已配置真实 `DASHSCOPE_API_KEY`、本地 `BGE_M3_PATH` 以及虚拟机 5 大存储连接信息（Milvus / MongoDB / MinIO / PostgreSQL / Redis）。
2. 如果要测 **PDF**，确认以下二选一可用：
   - 启动 MinerU HTTP 服务：`mineru-api --host 127.0.0.1 --port 8080`（与 `.env` 中 `MINERU_BASE_URL` 对齐）；
   - 或确保当前 conda 环境中 `mineru` CLI 命令可直接运行（HTTP 不可达时节点会自动回退 CLI）。
3. 先跑连通性检查，确认 5 大存储全通：
   ```powershell
   $env:PYTHONPATH="e:\atguigu_project\shopkeeper_brain"
   D:\anaconda3\envs\knowledge\python.exe -m pytest financial_rag/tests/test_connections.py -v
   ```

---

### 第 2 步：运行单文件全流程导入（带逐节点日志与中间件落库）
可以在 `e:\atguigu_project\shopkeeper_brain` 目录下执行一段短脚本（或让我帮你写进一个固定冒烟脚本），推荐首次测试加 `CLEANUP_TEMP_DIR=false`，方便查看 `temp_data/{doc_id}/` 下每一步的 Claim-Check 中间产物：

```python
import asyncio, json, os
from financial_rag.processor.base_node import setup_logging
from financial_rag.processor.import_process import (
    create_initial_import_state,
    estimate_state_json_bytes,
    import_graph,
)
from financial_rag.utils.task_util import get_task_info

os.environ["CLEANUP_TEMP_DIR"] = "false"  # 首次联调保留 temp_data/{doc_id} 便于排查

async def main():
    setup_logging()
    state = create_initial_import_state(
        raw_file_path=r"e:\atguigu_project\shopkeeper_brain\finance_doc\中国巨石：中国巨石2026年第三季度报告.pdf",
        task_id="smoke_test_001",
        requested_category="auto",   # 可选: financial_report / fund_doc / policy / faq / risk_disclosure
        overwrite=False,             # 重复测试同一文件时改为 True
    )

    # 逐节点流式打印执行轨迹
    final_state = dict(state)
    async for event in import_graph.astream(state):
        for node_name, delta in event.items():
            print(f"\n>>> 节点完成: {node_name} | 增量字段: {json.dumps(delta, ensure_ascii=False)}")
            final_state.update(delta)

    print("\n=== 最终 State ===")
    print(json.dumps(final_state, ensure_ascii=False, indent=2))
    print(f"State 体积: {estimate_state_json_bytes(final_state)} bytes (应 < 4096)")
    print("Redis/任务进度视图:", json.dumps(get_task_info("smoke_test_001"), ensure_ascii=False, indent=2))

asyncio.run(main())
```

---

### 第 3 步：逐库核对落盘结果（5 引擎验收点）
拿到输出的 `doc_id` 后，重点核对以下 5 项：

| 存储 / 工件 | 核对内容 |
| :--- | :--- |
| **本地中间产物** (`temp_data/{doc_id}/`) | 检查 MinerU 转出的 `.md`、VLM 注入后的 `*_enriched.md`、`chunks.jsonl`、`vectors.jsonl` 是否完整 |
| **PostgreSQL** (`fin_meta.doc_registry`) | 查询 `SELECT doc_id, file_name, doc_category, entity_name, report_year, covered_years, status, chunk_count, parent_count FROM fin_meta.doc_registry WHERE doc_id = '...';`（确认 `status = 'completed'`） |
| **MongoDB** (`fin_rag.parent_docs`) | 查询 `db.parent_docs.find({doc_id: "..."}, {parent_id: 1, block_type: 1, section_title: 1, page_num: 1})`，抽查 `block_type == "full_table"` 的表格是否完整未切断 |
| **Milvus** (`fin_chunks_v1`) | 查询 `doc_id == "..."` 的记录数是否等于 `chunk_count`，且同时包含 `text` 与 `table_summary` 切片、`parent_id` 与 MongoDB 对齐 |
| **MinIO** (`finance-rag-files`) | 确认 `raw/{doc_id}/原文件` 及（若有图表）`images/{doc_id}/*` 已归档 |

> 如果是测 **Excel/CSV 财务指标表**，则核对 PostgreSQL `fin_data.company_financial_metrics`（确认 `revenue`/`net_profit` 已统一换算为亿元、`report_period` 为 `YYYY-MM-DD`），以及 `fin_meta.company_master` 和 `fin_meta.table_catalog` 是否同步更新。

---

### 第 4 步：补测幂等防线（强烈建议顺手验证）
1. **重复拦截**：保持 `overwrite=False` 对同一个文件再跑一次，预期 `file_router` 直接返回 `route_branch="skip"`、`status="skipped"`；
2. **覆盖重导**：把 `overwrite=True` 再跑一次，预期复用原 `doc_id`，Milvus / MongoDB 切片数不翻倍，且其他文档数据不受影响。

---

如果你希望直接实跑验证，我可以帮你把上面这套流程做成一个命令行测试脚本（例如 `financial_rag/tests/smoke_import.py`，支持 `--file` / `--category` / `--overwrite` 并自动做完 5 库核对输出报告），需要我写吗？（按规则会先告诉你文件路径再写。）