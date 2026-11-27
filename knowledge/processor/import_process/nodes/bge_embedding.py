import json
from pathlib import Path

from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.config import get_config
from knowledge.processor.import_process.exceptions import ValidationError
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.utils.client.ai_clients import AIClients


class BgeEmbeddingChunksNode(BaseNode):
    """向量化节点"""

    name = "bge_embedding_node"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """向量化节点"""
        validated_chunks, config = self._validate_get_inputs(state)

        embedding_batch_size = getattr(config, "embedding_batch_size", 16)

        total_length = len(validated_chunks)
        final_chunks = []

        for i in range(0, total_length, embedding_batch_size):
            batch_chunks = validated_chunks[i:i + embedding_batch_size]
            batch_chunks = self._process_batch(batch_chunks, i, total_length)
            final_chunks.extend(batch_chunks)

        state['chunks'] = final_chunks

        return state

    def _validate_get_inputs(self, state: ImportGraphState):
        """验证输入参数"""
        config = get_config()

        self.log_step("step1", "参数校验")

        chunks = state.get('chunks')

        if not chunks or not isinstance(chunks, list):
            raise ValidationError(f"chunks为空或者无效", self.name)

        self.logger.info(f"嵌入的块数：{len(chunks)}")
        return chunks, config

    def _process_batch(self, batch_chunks, i, total_length):
        """处理批量块"""
        enbedding_contents = []
        for chunk in batch_chunks:
            content = chunk['content']
            item_name = chunk['item_name']
            embedding_content = f"{item_name}\n{content}"
            enbedding_contents.append(embedding_content)

        try:
            bge_m3_client = AIClients.get_bge_m3_client()
            embedding_result = bge_m3_client.encode_documents(enbedding_contents)
            if not embedding_result:
                return batch_chunks
            for index, chunk in enumerate(batch_chunks):
                dense_vector = embedding_result["dense"][index].tolist()
                start = embedding_result["sparse"].indptr[index]
                end = embedding_result["sparse"].indptr[index + 1]
                token_ids = embedding_result["sparse"].indices[start:end].tolist()
                weight = embedding_result["sparse"].data[start:end].tolist()
                sparse_vector = dict(zip(token_ids, weight))

                chunk['dense_vector'] = dense_vector
                chunk['sparse_vector'] = sparse_vector
            return batch_chunks
        except:
            return batch_chunks
# ================================================================== #
#                        测试代码                                     #
# ================================================================== #

# if __name__ == '__main__':
#     setup_logging()

#     base_temp_dir = Path(r"E:\atguigu_project\output\9bab4fa0-5823-402e-99c8-63f93636a875\hak180产品安全手册\auto")

#     input_path = base_temp_dir / "chunks_item_name.json"
#     output_path = base_temp_dir / "chunks_vector.json"

#     # 1. 读取上游状态
#     if not input_path.exists():
#         print(f"找不到输入文件: {input_path}")

#     with open(input_path, "r", encoding="utf-8") as f:
#         content = json.load(f)

#     # 2. 构建模拟的图状态
#     state = {
#         "chunks": content,
#         "item_name": "hak180产品安全手册"
#     }

#     # 3. 触发节点执行
#     node_bge_embedding = BgeEmbeddingChunksNode()
#     proceed_result = node_bge_embedding(state)

#     # 4. 结果落盘
#     with open(output_path, "w", encoding="utf-8") as f:
#         json.dump(proceed_result, f, ensure_ascii=False, indent=4)

#     print(f"向量生成测试完成！结果已成功备份至:\n{output_path}")