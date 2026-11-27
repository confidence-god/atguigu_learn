"""基于 Ragas 的 RAG 评估测试程序。

本程序读取 eval/qa.csv 测试集，调用项目 RAG 主流程生成回答并提取
state["reranked_docs"] 中的上下文，随后使用项目的 LLM 与 BGE-M3 嵌入客户端
通过 Ragas 计算五个核心指标，并将规范的九列评估结果写入 eval/eval_result.csv。
"""

import json
import logging
import sys
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig

# Ragas v0.4+ 中 ragas.metrics.collections 尚未兼容传统 evaluate() 与 LangchainLLMWrapper，
# 此处保留 ragas.metrics 导入并屏蔽其 DeprecationWarning，确保与项目 AIClients 稳定兼容。
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from ragas.metrics import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

# 确保项目根目录在 sys.path 中，支持从任意工作目录直接运行 eval/eval.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge.processor.query_process.main_graph import query_app
from knowledge.processor.query_process.state import create_default_state
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors

# 加载环境变量配置
load_dotenv()

# 配置日志格式
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("ragas_eval")

# 评估目录与默认输入/输出路径
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_QA_CSV_PATH = EVAL_DIR / "qa.csv"
DEFAULT_RESULT_CSV_PATH = EVAL_DIR / "eval_result.csv"

# 规范化的九列输出表头（修正原列名拼写及逗号分隔问题）
OUTPUT_COLUMNS = [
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


class BGEM3LangchainEmbeddings(Embeddings):
    """将项目 BGE-M3 客户端与 embedding_util 适配为 LangChain Embeddings 接口。"""

    def __init__(self, bge_m3_model: Any) -> None:
        """初始化 BGE-M3 嵌入适配器。

        Args:
            bge_m3_model: 由 AIClients.get_bge_m3_client() 获取的 BGE-M3 客户端实例。
        """
        self._model = bge_m3_model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量将文档文本编码为稠密向量列表。

        Args:
            texts: 待编码的文档文本列表。

        Returns:
            每条文档对应的稠密向量（float 列表）。
        """
        if not texts:
            return []
        # 防止空字符串触发 generate_bge_m3_hybrid_vectors 的参数校验异常
        sanitized_texts = [
            text.strip() if isinstance(text, str) and text.strip() else "."
            for text in texts
        ]
        result = generate_bge_m3_hybrid_vectors(
            model=self._model,
            embedding_documents=sanitized_texts,
            is_query=False,
        )
        return result["dense"]

    def embed_query(self, text: str) -> List[float]:
        """将单条查询文本编码为稠密向量。

        Args:
            text: 待编码的查询文本。

        Returns:
            查询文本对应的稠密向量（float 列表）。
        """
        sanitized_text = text.strip() if isinstance(text, str) and text.strip() else "."
        result = generate_bge_m3_hybrid_vectors(
            model=self._model,
            embedding_documents=[sanitized_text],
            is_query=True,
        )
        return result["dense"][0]


def _extract_contexts_from_state(state: Dict[str, Any]) -> List[str]:
    """从 RAG 最终状态的 reranked_docs 字段中提取上下文文本列表。

    Args:
        state: query_app.invoke() 返回的最终状态字典。

    Returns:
        非空上下文字符串列表。
    """
    reranked_docs = state.get("reranked_docs") or []
    contexts: List[str] = []

    for doc in reranked_docs:
        if isinstance(doc, dict):
            # RerankNode 输出的文档正文位于 content 字段，兼容 context 字段
            text = str(doc.get("content") or doc.get("context") or "").strip()
        elif isinstance(doc, str):
            text = doc.strip()
        else:
            text = ""

        if text:
            contexts.append(text)

    return contexts


def _extract_metric_series(
    scores_df: pd.DataFrame,
    candidate_columns: List[str],
    row_count: int,
) -> List[Any]:
    """按候选列名列表从 Ragas 评估结果表中提取对应的指标列。

    Args:
        scores_df: Ragas 评估结果转换得到的 DataFrame。
        candidate_columns: 可能出现的指标列名列表（兼容不同 Ragas 版本的命名）。
        row_count: 测试样本总数，用于找不到列时进行 None 兜底。

    Returns:
        与样本顺序一一对应的指标分值列表。
    """
    for col in candidate_columns:
        if col in scores_df.columns:
            return scores_df[col].tolist()
    logger.warning("评估结果中未找到列 %s，将以空值填充。", candidate_columns)
    return [None] * row_count


def step_1_load_qa_dataset(csv_path: Path = DEFAULT_QA_CSV_PATH) -> pd.DataFrame:
    """步骤 1：加载并校验评估测试集 CSV 文件。

    Args:
        csv_path: 评估测试集路径，默认为 eval/qa.csv。

    Returns:
        包含 question 与 ground_truth 列的 DataFrame。

    Raises:
        FileNotFoundError: 测试集文件不存在时抛出。
        ValueError: 测试集缺少必需列或为空时抛出。
    """
    logger.info("【Step 1】正在加载评估测试集: %s", csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"评估测试集不存在: {csv_path}")

    qa_df = pd.read_csv(csv_path, encoding="utf-8-sig")
    required_cols = {"question", "ground_truth"}
    missing_cols = required_cols - set(qa_df.columns)
    if missing_cols:
        raise ValueError(f"测试集缺少必需列: {sorted(missing_cols)}")

    qa_df = qa_df.dropna(subset=["question", "ground_truth"]).reset_index(drop=True)
    if qa_df.empty:
        raise ValueError("测试集清洗后为空，请检查 qa.csv 内容。")

    logger.info("【Step 1】测试集加载完成，共 %d 条问答样本。", len(qa_df))
    return qa_df


def step_2_run_rag_pipeline(qa_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """步骤 2：逐条调用 RAG 主流程获取模型回答与 reranked_docs 上下文。

    Args:
        qa_df: 步骤 1 加载的测试集 DataFrame。

    Returns:
        包含 question、contexts、answer、ground_truth 的字典列表。
    """
    logger.info("【Step 2】开始批量执行 RAG 主流程查询...")
    rag_records: List[Dict[str, Any]] = []
    total = len(qa_df)

    for idx, row in qa_df.iterrows():
        question = str(row["question"]).strip()
        ground_truth = str(row["ground_truth"]).strip()

        # 为每条测试样本分配独立 session_id 与 task_id，避免历史对话互相干扰
        unique_suffix = uuid.uuid4().hex[:8]
        input_state = create_default_state(
            original_query=question,
            session_id=f"eval_session_{idx + 1}_{unique_suffix}",
            task_id=f"eval_task_{idx + 1}_{unique_suffix}",
            is_stream=False,
        )

        logger.info("【Step 2】正在推理第 %d/%d 条问题: %s", idx + 1, total, question)
        try:
            final_state = query_app.invoke(input_state)
            answer = str(final_state.get("answer") or "").strip()
            contexts = _extract_contexts_from_state(final_state)
        except Exception as exc:
            logger.exception("【Step 2】第 %d 条问题执行 RAG 失败: %s", idx + 1, exc)
            answer = ""
            contexts = []

        rag_records.append(
            {
                "question": question,
                "contexts": contexts,
                "answer": answer,
                "ground_truth": ground_truth,
            }
        )
        logger.info(
            "【Step 2】第 %d/%d 条完成，提取上下文 %d 条，回答长度 %d 字符。",
            idx + 1,
            total,
            len(contexts),
            len(answer),
        )

    logger.info("【Step 2】RAG 主流程批量执行完成。")
    return rag_records


def step_3_init_eval_models() -> Tuple[LangchainLLMWrapper, LangchainEmbeddingsWrapper]:
    """步骤 3：初始化 Ragas 评估所需的 LLM 与 Embedding 客户端包装器。

    使用项目内置的 AIClients 与 embedding_util 创建评估模型，
    避免额外维护独立的模型连接配置。

    Returns:
        (ragas_llm, ragas_embeddings) 二元组。
    """
    logger.info("【Step 3】正在初始化 Ragas 评估用 LLM 与 BGE-M3 Embedding 客户端...")
    # Ragas 内部提示词不保证包含 json 关键字，因此关闭强制 json_object 格式约束
    llm_client = AIClients.get_llm_openai(response_format=False)
    bge_m3_client = AIClients.get_bge_m3_client()

    ragas_llm = LangchainLLMWrapper(llm_client)
    ragas_embeddings = LangchainEmbeddingsWrapper(
        BGEM3LangchainEmbeddings(bge_m3_client)
    )

    logger.info("【Step 3】评估模型客户端初始化完成。")
    return ragas_llm, ragas_embeddings


def step_4_build_ragas_dataset(rag_records: List[Dict[str, Any]]) -> EvaluationDataset:
    """步骤 4：将 RAG 推理结果构建为 Ragas EvaluationDataset 对象。

    Args:
        rag_records: 步骤 2 产出的推理结果列表。

    Returns:
        可供 ragas.evaluate() 使用的 EvaluationDataset 实例。
    """
    logger.info("【Step 4】正在构建 Ragas 评估数据集...")
    samples = [
        SingleTurnSample(
            user_input=record["question"],
            retrieved_contexts=record["contexts"],
            response=record["answer"],
            reference=record["ground_truth"],
        )
        for record in rag_records
    ]
    eval_dataset = EvaluationDataset(samples=samples)
    logger.info("【Step 4】Ragas 评估数据集构建完成，样本数: %d。", len(samples))
    return eval_dataset


def step_5_run_ragas_evaluation(
    eval_dataset: EvaluationDataset,
    ragas_llm: LangchainLLMWrapper,
    ragas_embeddings: LangchainEmbeddingsWrapper,
) -> pd.DataFrame:
    """步骤 5：执行 Ragas 五项核心指标评估并返回原始评分表。

    评估指标：
        1. Faithfulness（忠实度）
        2. Answer Relevancy（答案相关性）
        3. Context Precision（上下文精确率）
        4. Context Recall（上下文召回率）
        5. Answer Correctness（答案正确性）

    Args:
        eval_dataset: 步骤 4 构建的 Ragas 评估数据集。
        ragas_llm: Ragas 封装的 LLM 客户端。
        ragas_embeddings: Ragas 封装的 Embedding 客户端。

    Returns:
        包含逐条样本各项指标评分的 DataFrame。
    """
    logger.info("【Step 5】开始执行 Ragas 五项核心指标评估...")
    metrics = [
        Faithfulness(),
        AnswerRelevancy(),
        ContextPrecision(),
        ContextRecall(),
        AnswerCorrectness(),
    ]

    # 控制并发与超时，降低远程 LLM 接口限流或超时风险
    run_config = RunConfig(
        timeout=180,
        max_retries=3,
        max_wait=30,
        max_workers=2,
    )

    eval_result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=run_config,
        raise_exceptions=False,
    )

    scores_df = eval_result.to_pandas()
    logger.info("【Step 5】Ragas 评估完成，结果列: %s", list(scores_df.columns))
    return scores_df


def step_6_save_evaluation_results(
    rag_records: List[Dict[str, Any]],
    scores_df: pd.DataFrame,
    output_path: Path = DEFAULT_RESULT_CSV_PATH,
) -> pd.DataFrame:
    """步骤 6：整理评估结果为规范的九列格式并持久化至 eval 目录。

    Args:
        rag_records: 步骤 2 产出的原始问答与上下文记录。
        scores_df: 步骤 5 产出的 Ragas 指标评分 DataFrame。
        output_path: 评估结果 CSV 输出路径，默认为 eval/eval_result.csv。

    Returns:
        整理后的九列结果 DataFrame。
    """
    logger.info("【Step 6】正在整理评估结果并写入: %s", output_path)
    row_count = len(rag_records)

    result_df = pd.DataFrame(
        {
            "question": [r["question"] for r in rag_records],
            "contexts": [json.dumps(r["contexts"], ensure_ascii=False) for r in rag_records],
            "answer": [r["answer"] for r in rag_records],
            "ground_truth": [r["ground_truth"] for r in rag_records],
            "Faithfulness": _extract_metric_series(
                scores_df, ["faithfulness"], row_count
            ),
            "Answer Relevancy": _extract_metric_series(
                scores_df, ["answer_relevancy", "response_relevancy"], row_count
            ),
            "Context Precision": _extract_metric_series(
                scores_df,
                ["context_precision", "llm_context_precision_with_reference"],
                row_count,
            ),
            "Context Recall": _extract_metric_series(
                scores_df, ["context_recall", "llm_context_recall"], row_count
            ),
            "Answer Correctness": _extract_metric_series(
                scores_df, ["answer_correctness"], row_count
            ),
        },
        columns=OUTPUT_COLUMNS,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("【Step 6】评估结果已成功保存至: %s", output_path)

    # 输出五项核心指标的平均分汇总
    metric_cols = OUTPUT_COLUMNS[4:]
    logger.info("=" * 50)
    logger.info("Ragas 评估平均分汇总:")
    for col in metric_cols:
        mean_val = pd.to_numeric(result_df[col], errors="coerce").mean()
        score_str = f"{mean_val:.4f}" if pd.notna(mean_val) else "N/A"
        logger.info("  %-20s: %s", col, score_str)
    logger.info("=" * 50)

    return result_df


def run_evaluation(
    qa_csv_path: Path = DEFAULT_QA_CSV_PATH,
    output_csv_path: Path = DEFAULT_RESULT_CSV_PATH,
) -> pd.DataFrame:
    """串联执行完整的六步 Ragas 评估流程。

    Args:
        qa_csv_path: 输入测试集 CSV 路径。
        output_csv_path: 输出评估结果 CSV 路径。

    Returns:
        最终生成的九列评估结果 DataFrame。
    """
    qa_df = step_1_load_qa_dataset(qa_csv_path)
    rag_records = step_2_run_rag_pipeline(qa_df)
    ragas_llm, ragas_embeddings = step_3_init_eval_models()
    eval_dataset = step_4_build_ragas_dataset(rag_records)
    scores_df = step_5_run_ragas_evaluation(eval_dataset, ragas_llm, ragas_embeddings)
    return step_6_save_evaluation_results(rag_records, scores_df, output_csv_path)


if __name__ == "__main__":
    run_evaluation()
