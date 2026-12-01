"""基于 Ragas 的 Financial RAG 自动化评估测试程序。

运行方式（建议在已安装 ragas 的 Python 环境中执行，例如 knowledge 环境）：
    python eval/eval.py
    python eval/eval.py --input eval/qa_1.csv --output eval/eval_result.csv --limit 2

输出文件默认保存至 `eval/eval_result.csv`（UTF-8-SIG 编码），包含以下标准 9 列：
    1. question
    2. contexts
    3. answer
    4. ground_truth
    5. Faithfulness
    6. Answer Relevancy
    7. Context Precision
    8. Context Recall
    9. Answer Correctness
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple
import uuid
import warnings

# ── 确保无论从哪个工作目录执行，均可正确导入 `financial_rag` 包并加载 `.env` ──
EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
WORKSPACE_PARENT = PROJECT_ROOT.parent
if str(WORKSPACE_PARENT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_PARENT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from langchain_core.embeddings import Embeddings
import pandas as pd
from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics._answer_correctness import AnswerCorrectness
from ragas.metrics._answer_relevance import AnswerRelevancy
from ragas.metrics._context_precision import ContextPrecision
from ragas.metrics._context_recall import ContextRecall
from ragas.metrics._faithfulness import Faithfulness

# 屏蔽 Ragas 0.4 中关于经典指标导入路径的弃用提示，保持控制台输出整洁
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ragas")

# 标准输出 CSV 的 9 列定义（已修正拼写与逗号错误）
OUTPUT_COLUMNS: List[str] = [
    "question",
    "contexts",
    "answer",
    "ground_truth",
    "Faithfulness",
    "Answer Relevancy",
    "Context Precision",
    "Context Recall",
    "Answer Correctness",
]

# Ragas 内部指标键名 -> 最终导出 CSV 列名的映射表
METRIC_COLUMN_MAP: Dict[str, str] = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "answer_correctness": "Answer Correctness",
}

DEFAULT_INPUT_CSV = EVAL_DIR / "qa_2.csv"
DEFAULT_OUTPUT_CSV = EVAL_DIR / "eval_result.csv"

logger = logging.getLogger("financial_rag.eval")


def configure_logging(verbose: bool = False) -> None:
    """初始化评估程序的日志格式与输出级别。

    Args:
        verbose: 为 True 时输出 DEBUG 级别详细日志，否则输出 INFO 级别日志。
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


class BgeM3LangChainEmbeddings(Embeddings):
    """将项目本地 BGE-M3 嵌入模型封装为 LangChain Embeddings 接口，供 Ragas 复用。"""

    def __init__(self, bge_model: Any) -> None:
        """初始化 BGE-M3 适配器实例及线程安全锁。

        Args:
            bge_model: 由 `AIClients.get_bge_m3_client()` 返回的 `BGEM3EmbeddingFunction` 实例。
        """
        self._model = bge_model
        # Ragas 内部采用多线程/协程并发评估，使用互斥锁保护本地模型前向推理安全
        self._lock = threading.Lock()

    def _encode_dense(self, texts: List[str], *, is_query: bool) -> List[List[float]]:
        """调用 BGE-M3 生成稠密向量，并对空文本进行安全兜底。

        Args:
            texts: 待编码的文本列表。
            is_query: True 表示查询文本，False 表示文档文本。

        Returns:
            每条文本对应的浮点稠密向量列表。
        """
        if not texts:
            return []

        # 防止极端情况下 Ragas 传入空字符串导致底层模型抛错
        sanitized = [str(t).strip() if str(t or "").strip() else " " for t in texts]
        with self._lock:
            result = (
                self._model.encode_queries(sanitized)
                if is_query
                else self._model.encode_documents(sanitized)
            )
        dense_vectors = result["dense"]
        return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in dense_vectors]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """同步批量编码文档列表，返回稠密向量集合。

        Args:
            texts: 待编码的文档文本列表。

        Returns:
            二维浮点向量列表。
        """
        return self._encode_dense(texts, is_query=False)

    def embed_query(self, text: str) -> List[float]:
        """同步编码单条查询文本，返回单条稠密向量。

        Args:
            text: 待编码的单条查询文本。

        Returns:
            一维浮点向量。
        """
        return self._encode_dense([text], is_query=True)[0]

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        """异步批量编码文档列表（通过 `asyncio.to_thread` 避免阻塞事件循环）。

        Args:
            texts: 待编码的文档文本列表。

        Returns:
            二维浮点向量列表。
        """
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> List[float]:
        """异步编码单条查询文本（通过 `asyncio.to_thread` 避免阻塞事件循环）。

        Args:
            text: 待编码的单条查询文本。

        Returns:
            一维浮点向量。
        """
        return await asyncio.to_thread(self.embed_query, text)


def format_evidence_block_with_metadata(block: Dict[str, Any]) -> str:
    """将单个证据块的元数据头与正文拼接，确保 Ragas 裁判与模型看到的上下文信息一致。

    Args:
        block: `evidence_blocks` 或 `rag_parent_blocks` 中的单条证据字典。

    Returns:
        包含来源文件、主体、期间、页码、章节等元数据头的完整上下文文本；若正文为空则返回空字符串。
    """
    content = str(
        block.get("content")
        or block.get("parent_content")
        or block.get("text")
        or ""
    ).strip()
    if not content:
        return ""

    meta_parts: List[str] = []
    citation_id = str(block.get("citation_id") or "").strip()
    if citation_id:
        meta_parts.append(f"编号: {citation_id}")

    table_name = str(block.get("table_name") or "").strip()
    if table_name:
        meta_parts.append(f"数据表: {table_name}")

    source_file = str(block.get("source_file") or "").strip()
    if source_file:
        meta_parts.append(f"来源文件: {source_file}")

    entity_name = str(block.get("entity_name") or "").strip()
    if entity_name:
        meta_parts.append(f"主体: {entity_name}")

    period_label = str(block.get("period_label") or block.get("report_year") or "").strip()
    if period_label and period_label != "0":
        meta_parts.append(f"期间: {period_label}")

    page_num = block.get("page_num")
    if page_num not in (None, "", 0, "0"):
        meta_parts.append(f"页码: {page_num}")

    section_title = str(block.get("section_title") or "").strip()
    if section_title:
        meta_parts.append(f"章节: {section_title}")

    if not meta_parts:
        return content
    return f"[{' | '.join(meta_parts)}]\n{content}"


def extract_contexts_from_state(final_state: Dict[str, Any]) -> List[str]:
    """从 `query_graph` 返回的终态字典中提取完整检索上下文列表。

    优先读取 `context_merge_node` 拼装好的原子证据块 `evidence_blocks`
    （保留文件名、页码、章节等元数据头以及完整 RAG 父块/原表、图表摘要与 SQL 结果表）；
    若为空则回退读取 `rag_parent_blocks`。

    Args:
        final_state: `query_graph.ainvoke()` 执行完成后的终态字典。

    Returns:
        非空上下文字符串列表。
    """
    contexts: List[str] = []

    # 1. 优先提取已通过预算拼装并送入生成节点的原子证据块（附带元数据头）
    evidence_blocks = final_state.get("evidence_blocks") or []
    for block in evidence_blocks:
        if not isinstance(block, dict):
            continue
        formatted = format_evidence_block_with_metadata(block)
        if formatted:
            contexts.append(formatted)

    # 2. 若未进入拼装阶段或证据块为空，回退提取 RAG 原始父块内容
    if not contexts:
        rag_blocks = final_state.get("rag_parent_blocks") or []
        for block in rag_blocks:
            if not isinstance(block, dict):
                continue
            formatted = format_evidence_block_with_metadata(block)
            if formatted:
                contexts.append(formatted)

    return contexts


def step_1_load_dataset(
    csv_path: Path,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """步骤 1：加载并校验评估测试集 CSV（需包含 `question` 和 `ground_truth` 列）。

    Args:
        csv_path: 测试集 CSV 文件路径（默认 `eval/qa_1.csv`）。
        limit: 可选截取条数，便于开发期先跑少量样本冒烟验证；None 表示全量加载。

    Returns:
        包含 `question` 与 `ground_truth` 键的测试样本字典列表。

    Raises:
        FileNotFoundError: 当测试集文件不存在时抛出。
        ValueError: 当缺少必需列或有效测试样本为空时抛出。
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"评估测试集文件不存在: {csv_path}")

    # 兼容 UTF-8 与带 BOM 的 UTF-8-SIG 编码
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [str(col).strip() for col in df.columns]

    required_cols = {"question", "ground_truth"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"测试集缺少必需列 {sorted(missing_cols)}，当前列为: {list(df.columns)}")

    records: List[Dict[str, str]] = []
    for idx, row in df.iterrows():
        question = str(row["question"] if pd.notna(row["question"]) else "").strip()
        ground_truth = str(row["ground_truth"] if pd.notna(row["ground_truth"]) else "").strip()
        if not question:
            logger.warning("第 %d 行问题为空，已自动跳过", int(idx) + 1)
            continue
        records.append({"question": question, "ground_truth": ground_truth})

    if limit is not None and limit > 0:
        records = records[:limit]

    if not records:
        raise ValueError(f"测试集 {csv_path} 中未读取到有效评估样本")

    logger.info("步骤 1 完成：已加载 %d 条评估测试样本 (%s)", len(records), csv_path)
    return records


async def step_2_run_rag_queries(
    test_records: List[Dict[str, str]],
) -> List[Dict[str, Any]]:
    """步骤 2：逐条异步调用项目 `query_graph` 检索与问答工作流，采集答案与上下文。

    每条测试问题分配独立的临时 `session_id` 与 `task_id`，防止不同测试用例之间发生
    多轮对话历史串扰，保证评估客观可复现。

    Args:
        test_records: 步骤 1 返回的测试样本列表。

    Returns:
        包含 `question`、`contexts`、`answer`、`ground_truth` 四项数据的列表。
    """
    # 延迟导入项目主图，确保 sys.path 与 .env 已初始化完成
    from financial_rag.processor.query_process import (
        create_initial_query_state,
        query_graph,
    )

    rag_outputs: List[Dict[str, Any]] = []
    total = len(test_records)

    for index, record in enumerate(test_records, start=1):
        question = record["question"]
        ground_truth = record["ground_truth"]
        session_id = f"eval_sess_{uuid.uuid4().hex[:10]}"
        task_id = f"eval_task_{uuid.uuid4().hex[:10]}"

        logger.info("步骤 2 进度 [%d/%d]：开始执行问答 -> %s", index, total, question[:60])
        initial_state = create_initial_query_state(
            original_query=question,
            session_id=session_id,
            task_id=task_id,
            is_stream=False,
        )

        try:
            final_state = await query_graph.ainvoke(initial_state)
            answer = str(final_state.get("answer") or "").strip()
            contexts = extract_contexts_from_state(final_state)
            route_type = str(final_state.get("route_type") or "")
            logger.info(
                "步骤 2 进度 [%d/%d]：问答完成 | route=%s | contexts=%d 块 | answer_len=%d",
                index,
                total,
                route_type or "unknown",
                len(contexts),
                len(answer),
            )
        except Exception as exc:
            logger.exception("步骤 2 进度 [%d/%d]：问答执行异常: %s", index, total, exc)
            answer = f"[问答执行异常] {exc}"
            contexts = []

        rag_outputs.append(
            {
                "question": question,
                "contexts": contexts,
                "answer": answer,
                "ground_truth": ground_truth,
            }
        )

    logger.info("步骤 2 完成：共采集 %d 条 RAG 问答与上下文结果", len(rag_outputs))
    return rag_outputs


def step_3_init_ragas_evaluator() -> Tuple[LangchainLLMWrapper, LangchainEmbeddingsWrapper, List[Any]]:
    """步骤 3：初始化 Ragas 裁判 LLM、本地 BGE-M3 Embedding 包装器及 5 项核心评估指标。

    指标清单：
        1. Faithfulness（忠实度）
        2. Answer Relevancy（答案相关性，设 `strictness=1` 以兼容 DashScope 仅支持 `n=1`）
        3. Context Precision（上下文精确度）
        4. Context Recall（上下文召回率）
        5. Answer Correctness（答案正确性）

    Returns:
        三元组 `(evaluator_llm, evaluator_embeddings, metrics)`。
    """
    from financial_rag.utils.client.ai_clients import AIClients

    # 1. 复用项目统一的 DashScope ChatOpenAI 客户端作为 Ragas 裁判大模型
    base_llm = AIClients.get_llm_openai(response_format=False)
    evaluator_llm = LangchainLLMWrapper(base_llm)

    # 2. 复用项目本地 BGE-M3 模型作为 Ragas 语义向量模型，免额外云端 Embedding Key
    bge_m3_client = AIClients.get_bge_m3_client()
    evaluator_embeddings = LangchainEmbeddingsWrapper(BgeM3LangChainEmbeddings(bge_m3_client))

    # 3. 实例化 5 项标准评估指标
    metrics: List[Any] = [
        Faithfulness(),
        AnswerRelevancy(strictness=1),
        ContextPrecision(),
        ContextRecall(),
        AnswerCorrectness(),
    ]

    logger.info(
        "步骤 3 完成：已初始化 Ragas 裁判 LLM、本地 BGE-M3 Embedding 与 %d 项评估指标 (%s)",
        len(metrics),
        [m.name for m in metrics],
    )
    return evaluator_llm, evaluator_embeddings, metrics


def step_4_evaluate_with_ragas(
    rag_outputs: List[Dict[str, Any]],
    evaluator_llm: LangchainLLMWrapper,
    evaluator_embeddings: LangchainEmbeddingsWrapper,
    metrics: List[Any],
    *,
    timeout: int = 180,
    max_retries: int = 3,
    max_workers: int = 2,
) -> pd.DataFrame:
    """步骤 4：构建 Ragas `EvaluationDataset` 并执行 5 项指标评估打分。

    Args:
        rag_outputs: 步骤 2 采集的问答与上下文结果列表。
        evaluator_llm: Ragas 包装后的裁判大模型。
        evaluator_embeddings: Ragas 包装后的向量模型。
        metrics: 5 项 Ragas 指标实例列表。
        timeout: 单次 LLM 裁判调用超时时间（秒）。
        max_retries: 单次评估失败后的最大重试次数。
        max_workers: Ragas 并发评估线程/协程上限（适度调小可防止接口限流）。

    Returns:
        Ragas 返回的原始评估结果 DataFrame。
    """
    samples: List[SingleTurnSample] = []
    for item in rag_outputs:
        # 若检索为空，传入空列表供 Ragas 如实评估检索缺失情况
        retrieved_contexts = list(item.get("contexts") or [])
        samples.append(
            SingleTurnSample(
                user_input=str(item["question"]),
                retrieved_contexts=retrieved_contexts,
                response=str(item["answer"]),
                reference=str(item["ground_truth"]),
            )
        )

    eval_dataset = EvaluationDataset(samples=samples)
    run_config = RunConfig(
        timeout=int(timeout),
        max_retries=int(max_retries),
        max_workers=int(max_workers),
    )

    logger.info(
        "步骤 4 开始：正在使用 Ragas 评估 %d 条样本（max_workers=%d, timeout=%ds）...",
        len(samples),
        max_workers,
        timeout,
    )
    eval_result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=run_config,
        raise_exceptions=False,
        show_progress=True,
    )

    raw_df = eval_result.to_pandas()
    logger.info("步骤 4 完成：Ragas 评估结束，原始结果列为 %s", list(raw_df.columns))
    return raw_df


def step_5_save_eval_results(
    rag_outputs: List[Dict[str, Any]],
    ragas_df: pd.DataFrame,
    output_csv: Path,
) -> pd.DataFrame:
    """步骤 5：按标准 9 列整理评估结果并导出至 `eval/` 目录，同时打印指标汇总均值。

    Args:
        rag_outputs: 步骤 2 采集的原始问答与上下文列表（确保与 Ragas 样本行序严格对齐）。
        ragas_df: 步骤 4 产出的 Ragas 评估结果 DataFrame。
        output_csv: 输出 CSV 文件路径（默认 `eval/eval_result.csv`）。

    Returns:
        按标准 9 列整理后的最终结果 DataFrame。
    """
    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(rag_outputs):
        score_row = ragas_df.iloc[idx] if idx < len(ragas_df) else {}
        formatted_row: Dict[str, Any] = {
            "question": item["question"],
            # 以 JSON 数组字符串形式落盘，避免上下文中含逗号/换行导致 CSV 串列
            "contexts": json.dumps(item["contexts"], ensure_ascii=False),
            "answer": item["answer"],
            "ground_truth": item["ground_truth"],
        }

        for ragas_col, output_col in METRIC_COLUMN_MAP.items():
            val = score_row.get(ragas_col) if hasattr(score_row, "get") else None
            if pd.notna(val):
                formatted_row[output_col] = round(float(val), 4)
            else:
                formatted_row[output_col] = None

        rows.append(formatted_row)

    result_df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    # 使用 UTF-8-SIG 编码，兼容 Windows Excel 直接双击打开显示中文
    result_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    logger.info("步骤 5 完成：评估结果已写入 %s（共 %d 行，%d 列）", output_csv, len(result_df), len(result_df.columns))

    # 在控制台打印 5 项核心指标汇总平均分，便于直观验收
    print("\n" + "=" * 60)
    print("Ragas 评估指标汇总（平均分）")
    print("=" * 60)
    for col in METRIC_COLUMN_MAP.values():
        series = pd.to_numeric(result_df[col], errors="coerce")
        mean_score = series.mean()
        valid_cnt = int(series.notna().sum())
        if pd.notna(mean_score):
            print(f"  {col:<22}: {mean_score:.4f}  (有效样本 {valid_cnt}/{len(result_df)})")
        else:
            print(f"  {col:<22}: N/A     (有效样本 0/{len(result_df)})")
    print("=" * 60)
    print(f"详细逐条结果已保存至: {output_csv}\n")

    return result_df


def parse_cli_args() -> argparse.Namespace:
    """解析命令行运行参数，支持自定义测试集路径、输出路径及并发配置。

    Returns:
        解析后的 `argparse.Namespace` 参数对象。
    """
    parser = argparse.ArgumentParser(description="基于 Ragas 的 Financial RAG 自动化评估程序")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help=f"评估测试集 CSV 路径（默认: {DEFAULT_INPUT_CSV}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"评估结果输出 CSV 路径（默认: {DEFAULT_OUTPUT_CSV}）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="仅评估前 N 条样本，用于快速冒烟测试（默认全量评估）",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=2,
        help="Ragas 并发评估数，调小可避免大模型 API 触发限流（默认: 2）",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="单次 Ragas 评估调用超时时间（秒，默认: 180）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="开启 DEBUG 级别详细日志输出",
    )
    return parser.parse_args()


def main() -> None:
    """评估主入口：串联 step_1 至 step_5 完成端到端 Ragas 评估并导出 9 列结果表。"""
    args = parse_cli_args()
    configure_logging(verbose=args.verbose)

    # 步骤 1：读取评估测试集
    test_records = step_1_load_dataset(csv_path=args.input, limit=args.limit)

    # 步骤 2：异步调用金融 RAG 查询主图获取答案与检索上下文
    rag_outputs = asyncio.run(step_2_run_rag_queries(test_records))

    # 步骤 3：初始化 Ragas 裁判模型、BGE-M3 Embedding 及 5 项指标
    evaluator_llm, evaluator_embeddings, metrics = step_3_init_ragas_evaluator()

    # 步骤 4：执行 Ragas 评估打分
    ragas_df = step_4_evaluate_with_ragas(
        rag_outputs=rag_outputs,
        evaluator_llm=evaluator_llm,
        evaluator_embeddings=evaluator_embeddings,
        metrics=metrics,
        timeout=args.timeout,
        max_workers=args.max_workers,
    )

    # 步骤 5：整理标准 9 列并导出至 eval/ 目录
    step_5_save_eval_results(
        rag_outputs=rag_outputs,
        ragas_df=ragas_df,
        output_csv=args.output,
    )


if __name__ == "__main__":
    main()
