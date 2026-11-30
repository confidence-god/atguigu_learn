"""BGE-M3 混合向量（稠密 + 稀疏）生成工具（迁移自 knowledge/utils/embedding_util.py）。"""

from typing import Dict, List
from pymilvus.model.hybrid import BGEM3EmbeddingFunction


def generate_bge_m3_hybrid_vectors(
    model: BGEM3EmbeddingFunction,
    embedding_documents: List[str],
    is_query: bool = True,
) -> Dict[str, List]:
    """为文本列表生成 BGE-M3 混合向量嵌入（稠密向量 + 稀疏词权字典）。

    Args:
        model: BGE-M3 嵌入模型实例。
        embedding_documents: 待编码的文本列表。
        is_query: True 调用 encode_queries（检索问题），False 调用 encode_documents（文档入库）。

    Returns:
        {"dense": List[List[float]], "sparse": List[Dict[int, float]]}
    """
    if not embedding_documents:
        raise ValueError("embedding_documents 不能为空")

    if not all(isinstance(doc, str) and doc.strip() for doc in embedding_documents):
        raise ValueError("embedding_documents 中存在无效元素（空字符串或非字符串类型）")

    try:
        if is_query:
            embedding_result = model.encode_queries(embedding_documents)
        else:
            embedding_result = model.encode_documents(embedding_documents)
    except Exception as e:
        raise RuntimeError(f"BGE-M3 嵌入生成失败: {e}") from e

    if "dense" not in embedding_result or "sparse" not in embedding_result:
        raise RuntimeError(f"嵌入结果缺少必要字段，实际返回: {list(embedding_result.keys())}")

    try:
        processed_sparse = []
        csr_array = embedding_result["sparse"]
        for index in range(len(embedding_documents)):
            start = csr_array.indptr[index]
            end = csr_array.indptr[index + 1]
            token_ids = csr_array.indices[start:end].tolist()
            weights = csr_array.data[start:end].tolist()
            processed_sparse.append(dict(zip(token_ids, weights)))
    except (IndexError, AttributeError) as e:
        raise RuntimeError(f"稀疏向量解析失败（CSR 矩阵结构异常）: {e}") from e

    return {
        "dense": [den.tolist() for den in embedding_result["dense"]],
        "sparse": processed_sparse,
    }
