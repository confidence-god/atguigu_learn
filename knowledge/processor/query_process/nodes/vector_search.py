import json
from typing import Dict
from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.exceptions import StateFieldError
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils import embedding_util
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query, item_names_filter


class VectorSearchNode(BaseNode):
    name = "search_embedding"

    def process(self, state: QueryGraphState) -> Dict:
        """
        本节点的作用是将输入的商品问题进行向量匹配
        问题 匹配 文档切片
        将问题进行转化 并且混合检索是要建立条件
        注意:只有当item_names等于itemname时才能进行比较
        """
        # 1.参数的校验
        validated_query, validate_item_names = self._validate_state(state)

        # 2.模型客户端的导入  bgem3
        try:
            embedding_model = AIClients.get_bge_m3_client()
        except Exception as e:
            self.logger.warning(f'客户端无法进行获取{e}')

        # 3.对于mlivus客户端构建
        try:
            milvus_client = StorageClients.get_milvus_client()
        except Exception as e:
            self.logger.warning(f'客户端无法进行获取{e}')

        # 4.对于检索问题进行构建
        try:
            embedding_query = embedding_util.generate_bge_m3_hybrid_vectors(embedding_model,[validated_query])
        except Exception as e:
            self.logger.warning(f'问题转向量化嵌入失败{e}')

        # 5.调用milvus utils 进行检索
        # 构建过滤表达式其中的表达式参数
        # 调用已有函数将当前的的匹配检索条件进行确立
        """
        expr 是模板："item_name in {item_names}"（只定义逻辑结构，用 {item_names} 占坑）。
        expr_params 是参数值：{"item_names": ["苹果", "香蕉"]}（键名必须和模板里的占位符名称一致）。
        """
        filter_expr,filter_expr_param = item_names_filter(validate_item_names)
        # 5.2 构建检索条件
        try:
            hybrid_research_request = create_hybrid_search_requests(
                dense_vector=embedding_query['dense'][0],
                sparse_vector=embedding_query['sparse'][0],
                expr = filter_expr,
                expr_params=filter_expr_param
            )
            hybrid_search_reps = execute_hybrid_search_query(
                milvus_client=milvus_client,
                collection_name=self.config.chunks_collection,
                search_requests = hybrid_research_request,
                output_fields=['chunk_id','content','item_name','title']
            )
            if not hybrid_search_reps or not hybrid_search_reps[0]:
                self.logger.info("没有找到匹配的结果")
                return state
            # 可以返回state 自动进行更新state 因为是langgarph的节点 增量返回
            return {
                "embedding_chunks":hybrid_search_reps[0]
            }
        except Exception as e:
            self.logger.error(f"混合检索失败 原因:{str(e)}")
            return state

    def _validate_state(self,state):
        rewritten_query = state.get('rewritten_query')
        item_names = state.get('item_names')

        if not rewritten_query or not isinstance(rewritten_query,str):
            raise StateFieldError(node_name=self.name,field_name='rewritten_query',
                                  expected_type=str)
        if not item_names or not isinstance(item_names,list):
            raise StateFieldError(node_name=self.name,field_name='item_names',
                                  expected_type=list)
        return rewritten_query,item_names

if __name__ == '__main__':
    state = {
        "rewritten_query": "hak180具体是做什么的?",
        "item_names": ["HAK 180 烫金机"]
    }

    vector_search = VectorSearchNode()
    result = vector_search.process(state)

    for r in result.get('embedding_chunks',[]):
        print(json.dumps(r, ensure_ascii=False, indent=2))
