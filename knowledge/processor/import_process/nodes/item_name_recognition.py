import json
import os
from textwrap import indent
from tracemalloc import start
from typing import final

from pymilvus import DataType
from regex import D

from knowledge.processor.import_process.base import BaseNode, setup_logging
from knowledge.processor.import_process.exceptions import StateFieldError
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.prompt.import_prompt import ITEM_NAME_SYSTEM_PROMPT, ITEM_NAME_USER_PROMPT_TEMPLATE
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.client.storage_clients import StorageClients
from langchain_core.messages import HumanMessage,SystemMessage


class ItemNameRecognitionNode(BaseNode):
    """向量化节点"""

    name:str = "item_name_recognition_node"

    def process(self, state:ImportGraphState) -> ImportGraphState|dict:
        """
        1. 首先对所需参数进行获取 并且进行校验
        """
        file_title,chunks,item_name_chunks_k,item_name_chunk_size = self._validate_state(state)

        #2. 构建商品名称识别上下文
        item_name_recongnition_context = self._prepar_item_name_recognition_context(
            chunks,item_name_chunks_k,item_name_chunk_size
        )

        #3.调用大模型对商品名称进行分析
        item_name = self._recognition_name(file_title,item_name_recongnition_context)

        #4.向量化提取到商品名
        dense_vector,sparse_vector = self._embedding_item_name(item_name)

        #5.存储到milvus中
        self._insert_milvus(file_title,item_name,dense_vector,sparse_vector,self.config.item_name_collection)

        #6.回填item_name信息
        self._fill_item_name(item_name,state,chunks)

        self._backup_chunks(state,chunks)

        return state

        
    def  _validate_state(self,state)->tuple:
        """
        file_title:文件名进行获取
        chunks : 对于切片获取
        item_nem_chunks_k:商品识别名所使用的切片数量
        item_name_chunk_size: 对于商品名称切片进行分析
        """
        file_title = state.get("file_title")
        chunks = state.get("chunks")

        if not file_title:
            raise StateFieldError(node_name=self.name,field_name="file_title",expected_type=str)
        if not chunks or not isinstance(chunks,list):
            raise StateFieldError(node_name=self.name,field_name="chunks",expected_type=list)
        item_name_chunks_k = self.config.item_name_chunk_k
        if not item_name_chunks_k or item_name_chunks_k <=0:
            raise ValueError(message="item_name_chunk_k为空或者无效",node_name = self.name)
        item_name_chunk_size = self.config.item_name_chunk_size
        if not item_name_chunk_size or item_name_chunk_size<=0:
            raise ValueError(message = "item_name_chunksize为空或者无效",node_name = self.name)

        return file_title,chunks,item_name_chunks_k,item_name_chunk_size

    def _prepar_item_name_recognition_context(self,chunks,item_name_chunks_k,item_name_chunk_size)->str:
        """
        本函数的作用是讲chunk进行获取和截断 转化为字符串
        为后续商品分析做准备
        """
        total = 0
        final_context = []
        for index,chunk in enumerate(chunks[:item_name_chunks_k]):
            if not isinstance(chunk,dict):
                continue
            chunk_content = chunk.get('content')
            context = f"[切片]-{index}--{chunk_content}"

            if total + len(context) > item_name_chunk_size:
                break # 如果新加片段大于限制长度则不进行添加

            total += len(context)
            final_context.append(context)
        return "\n".join(final_context)

    def _recognition_name(self,file_title,item_name_recongnition_context)-> str:

        """
        这一步的作用是调用大模型 对于切分后的文档进行大模型的分析
        """
        try:
            llm_client = AIClients.get_llm_openai(response_format=False)
            user_prompt =ITEM_NAME_USER_PROMPT_TEMPLATE.format(
                file_title = file_title,context = item_name_recongnition_context
            )
            llm_response = llm_client.invoke([
                SystemMessage(content=ITEM_NAME_SYSTEM_PROMPT),
                HumanMessage(content = user_prompt)
            ])
            llm_result = json.loads(llm_response.content.strip())['item_name']

            if not llm_result or llm_result == "UNKNOW":
                self.logger.info(f"LLM未识别出商品名,使用降级标题:{file_title}")
                return file_title

            self.logger.info(f"LLM提取到商品名:{llm_result}")
            return llm_result
        except Exception as e:
            self.logger.error(f"LLM调用失败,降级使用标题{file_title} error {e}")
            return file_title
    def _embedding_item_name(self,item_name:str)->tuple[list[float],dict[int,float]]:
        try:
            beg_m3_client = AIClients.get_bge_m3_client()
            vector_result = beg_m3_client.encode_documents([item_name])
            """预期的返回结果
                        {
                "dense_vecs": [
                    [0.0123, -0.0345, 0.0567, ...]
                ],
                "lexical_weights": [
                    {
                        "1024": 0.35,
                        "2048": 0.62,
                        "3056": 0.18
                    }
                ]
            }
            """
            dense_vector = vector_result['dense'][0].tolist()
            start_index = vector_result['sparse'].indptr[0]
            end_index = vector_result['sparse'].indptr[1]
            # indptr 的作用是为了记录索引 而关于indices的作用是获取区间
            token_id = vector_result['sparse'].indices[start_index:end_index].tolist()
            weight = vector_result['sparse'].data[start_index:end_index].tolist()
            sparse_vector = dict(zip(token_id,weight))
            

            return dense_vector,sparse_vector
        except ConnectionError as e:
            self.logger.error(f"BGE-M3 客户端获取失败:{e}")
            return None,None

        except Exception as e:
            self.logger.error(f"商品名 [{item_name}] 向量化处理失败: {e}")
            return None, None

    def _insert_milvus(self,file_title,item_name,dense_vector,sparse_vector,item_name_collection):
        if not dense_vector or not sparse_vector:
            self.logger.error(f"{file_title}对应的商品名{item_name}向量生成不完整")
            return
        try: 
            milvus_client = StorageClients.get_milvus_client()
        except Exception as e:
            self.logger.error(f"客户端创建失败{e}")
            return
        try:
            if milvus_client.has_collection(item_name_collection):
                milvus_client.drop_collection(item_name_collection)
            if not milvus_client.has_collection(item_name_collection):
                self._create_item_name_collection(item_name_collection,milvus_client)
            data = {
                "file_title":file_title,
                "item_name":item_name,
                "dense_vector":dense_vector,
                "sparse_vector":sparse_vector
            }
            result = milvus_client.insert(collection_name=item_name_collection,data=[data])
            self.logger.info(f"已经成功保存到Milvus,ID:{result['ids'][0]}")
        except Exception as e:
            self.logger.error(f"Milvus 数据操作失败{e}")

    def _create_item_name_collection(self,collection_name,milvus_client):
        """
        这一步的作用是创建数据库 对各列的数据结构进行定义
        主要步骤是创建客户端
        然后为各个字段进行定义 DDL
        并且对有需要的字段进行添加索引 为后续递归查找做准备
        """
        schema = milvus_client.create_schema()
        schema.add_field(field_name="pk", datatype=DataType.VARCHAR, is_primary=True, auto_id=True, max_length=100)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=1024)  # ◀ 新增这一行
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        index_param = milvus_client.prepare_index_params()
        index_param.add_index(field_name="dense_vector", index_name="dense_vector_index", index_type="AUTOINDEX", metric_type="COSINE")
        index_param.add_index(field_name="sparse_vector", index_name="sparse_vector_index", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")

        milvus_client.create_collection(collection_name=collection_name, schema=schema, index_params=index_param)
        self.logger.info(f"集合 {collection_name} 创建成功并构建了索引")

    def _fill_item_name(self,item_name,state,chunks):
        for chunk in chunks:
            chunk['item_name'] = item_name
        state[item_name] = item_name

    def _backup_chunks(self,state,chunks):
        """
        将回填的item_name的切片列表结构备份到json文件,给下一个节点单元测试使用.
        :param state:
        :param chunks:
        :return:
        """
        local_dir = state.get("file_dir","")
        if not local_dir:
            return
        os.makedirs(local_dir,exist_ok=True) #exist_ok=True:如果目录已经存在,不会抛出异常,直接跳过
        output_path = os.path.join(local_dir,"chunks_item_name.json")
        try:
            with open(output_path,"w",encoding="utf-8") as f:
                json.dump(chunks,f,ensure_ascii = False,indent = 4)
        except Exception as e:
            self.logger.warning(f"备份失败{e}")

# if __name__ == "__main__":
#     setup_logging()
#     content = ""
#     file_path = r"E:\atguigu_project\output\9bab4fa0-5823-402e-99c8-63f93636a875\hak180产品安全手册\chunks.json"
#     with open(file_path, "r", encoding="utf-8") as f:
#         content = json.load(f)

#     state = {
#         "file_title": "hak180产品安全手册",
#         "chunks": content,
#         "file_dir": r"E:\atguigu_project\output\9bab4fa0-5823-402e-99c8-63f93636a875\hak180产品安全手册\auto"

#     }
#     node = ItemNameRecognitionNode()
#     final_state = node(state)
#     print(json.dumps(final_state, ensure_ascii=False, indent=4))