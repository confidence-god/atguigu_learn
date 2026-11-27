from re import search

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.nodes import rrf
from knowledge.processor.query_process.state import QueryGraphState


class RrfNode(BaseNode):
    name = "rrf"
    """
    RRF融合节点
    本节点的作用是将向量检索和Hyde检索进行倒数排序融合
    主要的计算方法是通过
    (平滑参数+排名)/weight自己定义的值
    最后将各个不同检索方式相加的值进行排序
    融合之后进行排序截断 最终将结果进行返回
    注意:本质上不需要使用之前的score 因为都是按照score进行传入的
    """

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 1.获取各路检索的结果

        vector_search_chunks = state.get('embedding_chunks') or []
        hyde_search_chunks = state.get('hyde_embedding_chunks') or []

        # 2.格式规整化
        # 3.设置权重
        search_source = {
            "vector_search_result":(self._normalized_input(vector_search_chunks),1.0),
            "hyde_search_result":(self._normalized_input(hyde_search_chunks),1.0),
        }

        # 4.RRF计算
        rrf_inputs = list(search_source.values())

        rrf_mearge_results = self._rrf_mearge(rrf_inputs)
        # 5.排序截断
        rrf_chunks = [doc for doc, _ in rrf_mearge_results]
        self.logger.info(f"RRF 融合完成,返回{len(rrf_chunks)}条结果")
        # 6.更新状态并返回 并且对分数进行记录方便后续调试

        if rrf_mearge_results:
            scores =[s for _,s in rrf_mearge_results]
            self.logger.info(f"分数范围: [{min(scores):.6f},{max(scores):.6f}]")

        state['rrf_chunks'] = rrf_chunks
        return state

    def _normalized_input(self,rrf_input)-> dict:
        """
        本节点的作用是对格式进行更新
        """
        diff_path_result = []

        if not rrf_input:
            return []

        for doc in rrf_input:
            if not isinstance(doc,dict):
                continue

            entity = doc.get("entity")
            if not entity:
                continue
            diff_path_result.append(entity)
        return diff_path_result

    def _rrf_mearge(self,rrf_inputs):
        """
        本节点的作用是使用倒叙排名融合进行排序
        核心思想是按照分数进行排序 然后通过公式相加后取出最大值
        (上个节点已经对分数进行排序了 所以这个节点不需要再次排序了)
        不错的一个思想 关于字典中添加累加计算方法
        chunk_scores['chunk_id'] = chunk_scores.get('chunk_id',0) + weight/k+rank
        """
        rrf_k = self.config.rrf_k
        top_k = self.config.rrf_max_results
        chunk_scores = {}
        chunk_data = {}
        for rrf_input,weight in rrf_inputs:
            for i,doc in enumerate(rrf_input,1):
                chunk_id = doc.get('chunk_id')
                if not chunk_id:
                    continue

                chunk_scores[chunk_id] = chunk_scores.get(chunk_id,0.0) + weight /(rrf_k+i)

                chunk_data.setdefault(chunk_id,doc)
        sorted_results = sorted(
            [(chunk_data[chunk_id],score) for chunk_id,score in chunk_scores.items()],
            key=lambda x:x[1],reverse=True
        )
        return sorted_results[:top_k] if top_k else sorted_results

if __name__ == "__main__":
    print("=" * 60)
    print("开始测试: RRF 融合节点")
    print("=" * 60)

    # 模拟两路检索结果
    # chunk_1 命中 2 路（预期最高分）
    # chunk_2 命中 2 路
    # chunk_3, chunk_4 各命中 1 路
    mock_state = {
        "embedding_chunks": [
            {"entity": {"chunk_id": "chunk_1", "content": "向量搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_2", "content": "向量搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_3", "content": "向量搜索结果#3"}},
        ],
        "hyde_embedding_chunks": [
            {"entity": {"chunk_id": "chunk_2", "content": "HyDE搜索结果#1"}},
            {"entity": {"chunk_id": "chunk_1", "content": "HyDE搜索结果#2"}},
            {"entity": {"chunk_id": "chunk_4", "content": "HyDE搜索结果#3"}},
        ],
    }

    print("【输入状态】:")
    print(f"  embedding_chunks: {len(mock_state['embedding_chunks'])} 条")
    print(f"  hyde_embedding_chunks: {len(mock_state['hyde_embedding_chunks'])} 条")
    print("-" * 60)

    rrf_node = RrfNode()
    result = rrf_node.process(mock_state)

    print("\n【融合结果】:")
    for i, chunk in enumerate(result["rrf_chunks"], 1):
        print(f"[{i}] {chunk.get('chunk_id')} - {chunk.get('content')}")

    print("-" * 60)
    print("测试完成")