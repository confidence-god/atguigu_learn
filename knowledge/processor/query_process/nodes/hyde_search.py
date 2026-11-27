from shlex import join
from typing import Dict


from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.exceptions import StateFieldError
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompt.query_prompt import HYDE_USER_PROMPT_TEMPLATE
from knowledge.utils import embedding_util, milvus_util
from knowledge.utils.client.ai_clients import AIClients
from langchain_core.messages import HumanMessage,SystemMessage

from knowledge.utils.client.storage_clients import StorageClients


class HyDeSearchNode(BaseNode):
    name = "search_embedding_hyde"
    """
    本节点(hyde)的作用是通过假设性回答+问题 提高检索的语义检索能力
    主要是通过调用大模型对于 问题进行假设性回复
    然后再次进行匹配
    """
    def process(self, state: QueryGraphState) -> Dict:
        # 1.对于数据进行校验
        vaildated_rewritten_query,vaildated_item_names = self._validate_query_inputs(state)
        # 2.生成假设性文档
        llm_result = self._generate_hy_document(vaildated_rewritten_query,vaildated_item_names)
        # 3.将结果进行整合整合为hyde+问题 并转为向量
        embedding_hyde = self._embedding_hyde(llm_result,vaildated_rewritten_query)
        # 4.对于milvus 进行创建
        try:
            milvus_client = StorageClients.get_milvus_client()
        except Exception as e:
            self.logger.warning(f'milvus客户端初始化失败 错误结果{e}')

        # 5.获取item_expr表达式 
        filter_expr = self._item_name_filte_expr(vaildated_item_names)
        # 6 编写milvus查询请求
        hybrid_search_requests = milvus_util.create_hybrid_search_requests(
            dense_vector=embedding_hyde['dense'][0],
            sparse_vector=embedding_hyde['sparse'][0],
            expr=filter_expr
        )
        # 7 进行混合索引的请求
        reps = milvus_util.execute_hybrid_search_query(
            milvus_client=milvus_client,
            collection_name=self.config.chunks_collection,
            search_requests=hybrid_search_requests,
            norm_score=True,
            output_fields=["chunk_id","content","item_name","title"]
        )
        if not reps or not reps[0]:
            return state
        
        return {"hyde_embedding_chunks" : reps[0]}

    def _validate_query_inputs(self,state):
        rewritten_query = state.get('rewritten_query')
        item_names = state.get('item_names')

        if not rewritten_query or not isinstance(rewritten_query,str):
            raise StateFieldError(node_name=self.name,field_name='rewritten_query',
                                  expected_type=str)
        if not item_names or not isinstance(item_names,list):
            raise StateFieldError(node_name=self.name,field_name='item_names',
                                              expected_type=list)
        return rewritten_query, item_names
        
    def _generate_hy_document(self,vaildated_rewritten_query,vaildated_item_names):
        open_llm_client = AIClients.get_llm_openai(False)
        
        if not open_llm_client:
            return ""

        user_prompt = HYDE_USER_PROMPT_TEMPLATE.format(
            item_names=vaildated_item_names,
            rewritten_query=vaildated_rewritten_query  # 注意：确认模板里第二个变量名是 rewritten_query 还是 query
        )
        system_prompt =  f"您是一位{vaildated_item_names}的技术文档领域的专家，主要擅长编写技术文档、操作手册、文档规格说明"

        # 方法的调用
        try:
            llm_response = open_llm_client.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ])
            # getattr 从一个对象中获取数据
            llm_response_content = getattr(llm_response, 'content', "").strip()

            if not llm_response_content:
                return ""
            
            return llm_response_content

        except Exception as e:
            self.logger.error(f'LLM大模型调用失败{e}')
            return ""
        
    def _embedding_hyde(self,llm_result:str,vaildated_rewritten_query):
        try:
            bge_client = AIClients.get_bge_m3_client()
        except Exception as e:
            self.logger.info(f'客户端创建失败 失败原因:{e}')
        
        hyde_quary = f"{vaildated_rewritten_query}\n{llm_result}"
        self.logger.info(f"本次拼接后的假设性的拼接文本如上{hyde_quary}")
        try:
            embedding_ans = embedding_util.generate_bge_m3_hybrid_vectors(
                bge_client,[hyde_quary]
            )
            return embedding_ans
        except Exception as e:
            self.logger.warning(f'问题转向量化嵌入失败{e}')
            return ""
    def _item_name_filte_expr(self,vaildated_item_names:list[str])->str:
        """构建商品名过滤表达式"""
        quoted = ",".join(f'"{v}"'for v in vaildated_item_names)
        # 从列表中取出商品名称
        return f"item_name in [{quoted}]"

if __name__ == "__main__":
    from knowledge.processor.query_process.base import setup_logging

    setup_logging()

    print("=" * 60)
    print("开始测试: HyDE 检索节点 (HydeSearchNode)")
    print("=" * 60)

    mock_state =  {
        "rewritten_query": "hak180具体是做什么的?",
        "item_names": ["HAK 180 烫金机"]
    }

    print("【输入状态】:")
    print(f"  查询: {mock_state['rewritten_query']}")
    print(f"  商品: {mock_state['item_names']}")
    print("-" * 60)

    node = HyDeSearchNode()
    result = node.process(mock_state)

    chunks = result.get("hyde_embedding_chunks", [])
    print(f"\n【HyDE 检索结果】: {len(chunks)} 条")
    for i, chunk in enumerate(chunks, 1):
        entity = chunk.get("entity", {})
        print(f"  [{i}] chunk_id={entity.get('chunk_id')} "
              f"item_name={entity.get('item_name')} "
              f"distance={chunk.get('distance', 'N/A')}")
        content = entity.get("content", "")
        print(f"      内容: {content[:80]}...")

    print("-" * 60)
    print("测试完成")
