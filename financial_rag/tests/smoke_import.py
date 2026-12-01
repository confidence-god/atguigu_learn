#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Financial RAG 单文件全流程真库导入联调脚本（M2 端到端冒烟工具）。

使用示例：
1) 不传参数（自动生成样例财务 CSV，实测写入 PostgreSQL 固定表 + 3 张元数据表）：
   python financial_rag/tests/smoke_import.py --overwrite

2) 导入指定 Markdown 文件（实测 LLM 元数据抽取 + 表格保护 + MongoDB + BGE-M3 + Milvus）：
   python financial_rag/tests/smoke_import.py --file financial_rag/tests/test_import.md --overwrite --keep-temp

3) 导入指定 PDF（实测 MinerU + VLM 图表摘要 + 全链路落库）：
   python financial_rag/tests/smoke_import.py --file "finance_doc/中国巨石：中国巨石2026年第三季度报告.pdf" --keep-temp
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import uuid

from dotenv import load_dotenv
from sqlalchemy import text

# 支持从任意工作目录直接运行本脚本
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH if ENV_PATH.exists() else None)

from financial_rag.core.paths import get_local_base_dir  # noqa: E402
from financial_rag.processor.base_node import setup_logging  # noqa: E402
from financial_rag.processor.import_process import (  # noqa: E402
    create_initial_import_state,
    estimate_state_json_bytes,
    import_graph,
)
from financial_rag.storage.milvus_schema import get_fin_chunks_collection_name  # noqa: E402
from financial_rag.utils.client.storage_clients import StorageClients  # noqa: E402
from financial_rag.utils.task_util import get_task_info  # noqa: E402


def _create_default_sample_csv() -> Path:
    """生成一份自带万元/元混合单位与中文报告期的样例 CSV，用于验证 PG 归一化落库。"""
    sample_dir = Path(get_local_base_dir()) / "_smoke_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    csv_path = sample_dir / "smoke_financial_metrics.csv"
    csv_content = (
        "股票代码,股票简称,报告期,营业总收入(万元),营收同比,归母净利润(元),净利同比,ROE,市盈率,所属行业\n"
        "600176.SH,中国巨石,2025年报,\"1,585,600\",+4.32%,\"2,445,000,000\",+15.88%,11.50%,18.2,建筑材料\n"
        "600519.SH,贵州茅台,2025年报,\"17,414,400\",+15.66%,\"86,228,000,000\",+15.38%,36.10%,21.5,食品饮料\n"
        "000001.SZ,平安银行,2026三季报,\"11,158,200\",-2.10%,\"39,729,000,000\",+0.24%,10.42%,5.8,银行\n"
    )
    csv_path.write_text(csv_content, encoding="utf-8-sig")
    return csv_path


def _verify_stored_data(final_state: dict) -> None:
    """用真实存储客户端回查落库结果并打印核对报告。"""
    doc_id = final_state.get("doc_id", "")
    route_branch = final_state.get("route_branch", "")
    if not doc_id:
        return

    print("\n" + "=" * 72)
    print(f"真实存储落库回查报告 (doc_id={doc_id}, branch={route_branch})")
    print("=" * 72)

    # 1. PostgreSQL 只读引擎回查 doc_registry（同时验证只读隔离权限）
    ro_engine = StorageClients.get_pg_readonly_engine()
    with ro_engine.connect() as conn:
        reg_row = conn.execute(
            text(
                "SELECT doc_id, file_name, doc_category, entity_name, report_year, "
                "covered_years, status, chunk_count, parent_count "
                "FROM fin_meta.doc_registry WHERE doc_id = :doc_id"
            ),
            {"doc_id": doc_id},
        ).mappings().first()
        print("\n[PostgreSQL] fin_meta.doc_registry:")
        print(" ", dict(reg_row) if reg_row else "未找到记录")

        if route_branch == "excel":
            metric_rows = conn.execute(
                text(
                    "SELECT stock_code, company_name, report_period, revenue, revenue_yoy, "
                    "net_profit, roe, pe_ratio, source_unit "
                    "FROM fin_data.company_financial_metrics "
                    "WHERE doc_id = :doc_id ORDER BY revenue DESC NULLS LAST LIMIT 10"
                ),
                {"doc_id": doc_id},
            ).mappings().all()
            print(f"\n[PostgreSQL] fin_data.company_financial_metrics (本次入库 {len(metric_rows)} 行预览，金额已统一亿元):")
            for r in metric_rows:
                print(" ", {k: (str(v) if v is not None else None) for k, v in dict(r).items()})

            cat_row = conn.execute(
                text(
                    "SELECT table_name, currency_unit, covered_years, row_count "
                    "FROM fin_meta.table_catalog "
                    "WHERE table_name = 'fin_data.company_financial_metrics'"
                )
            ).mappings().first()
            print("\n[PostgreSQL] fin_meta.table_catalog:")
            print(" ", dict(cat_row) if cat_row else "未注册")

            comp_cnt = conn.execute(text("SELECT COUNT(*) FROM fin_meta.company_master")).scalar()
            print(f"\n[PostgreSQL] fin_meta.company_master 当前公司总数: {comp_cnt}")

    # 2. 非结构化 / FAQ 支路回查 MongoDB 与 Milvus
    if route_branch in ("pdf", "md", "faq_table"):
        mongo_db = StorageClients.get_mongo_db()
        parents = list(
            mongo_db["parent_docs"].find(
                {"doc_id": doc_id},
                {"_id": 0, "parent_id": 1, "block_type": 1, "section_title": 1, "page_num": 1},
            )
        )
        print(f"\n[MongoDB] parent_docs 共 {len(parents)} 条，前 5 条预览:")
        for p in parents[:5]:
            print(" ", p)

        milvus = StorageClients.get_milvus_client()
        col_name = get_fin_chunks_collection_name()
        chunks = milvus.query(
            collection_name=col_name,
            filter=f'doc_id == "{doc_id}"',
            output_fields=["chunk_id", "parent_id", "chunk_type", "section_title", "page_num"],
            limit=10,
        )
        print(f"\n[Milvus] {col_name} 查得切片（展示前 {len(chunks)} 条）:")
        for c in chunks[:5]:
            print(" ", c)


async def run_smoke_import(args: argparse.Namespace) -> int:
    setup_logging()
    if args.keep_temp:
        os.environ["CLEANUP_TEMP_DIR"] = "false"

    file_path = Path(args.file).resolve() if args.file else _create_default_sample_csv()
    if not file_path.exists():
        print(f"✗ 文件不存在: {file_path}")
        return 1

    task_id = f"smoke_{uuid.uuid4().hex[:8]}"
    print("=" * 72)
    print(f"开始单文件全流程导入联调")
    print(f"  文件: {file_path}")
    print(f"  分类: {args.category} | 覆盖重导: {args.overwrite} | task_id: {task_id}")
    print("=" * 72)

    state = create_initial_import_state(
        raw_file_path=str(file_path),
        task_id=task_id,
        requested_category=args.category,
        overwrite=args.overwrite,
    )

    final_state = dict(state)
    async for event in import_graph.astream(state):
        for node_name, delta in event.items():
            print(f"\n>>> 节点完成: [{node_name}]")
            print("    增量更新:", json.dumps(delta, ensure_ascii=False, default=str))
            final_state.update(delta)

    state_bytes = estimate_state_json_bytes(final_state)
    print("\n" + "=" * 72)
    print("导入工作流执行汇总")
    print("=" * 72)
    print(json.dumps(final_state, ensure_ascii=False, indent=2, default=str))
    print(f"\nClaim-Check State 体积: {state_bytes} bytes (红线 < 4096)")
    print("任务追踪视图:", json.dumps(get_task_info(task_id), ensure_ascii=False, indent=2))

    if final_state.get("status") in ("completed", "skipped"):
        _verify_stored_data(final_state)
        return 0
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Financial RAG 单文件全流程导入真库联调脚本")
    parser.add_argument(
        "--file",
        type=str,
        default="",
        help="待导入的本地文件路径（.pdf/.md/.xlsx/.xls/.csv）；省略时自动生成样例财务 CSV 测试 PostgreSQL 入库",
    )
    parser.add_argument(
        "--category",
        type=str,
        default="auto",
        choices=["auto", "financial_report", "fund_doc", "policy", "faq", "risk_disclosure"],
        help="文档分类标签（默认 auto）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若文件 SHA-256 已存在，是否覆盖重导",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="保留 temp_data/{doc_id} 中间产物以便检查",
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(run_smoke_import(args)))


if __name__ == "__main__":
    main()
