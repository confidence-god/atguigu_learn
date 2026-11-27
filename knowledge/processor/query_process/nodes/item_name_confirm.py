from typing import Dict, Any, List
import json
import re
from typing import Any

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompt.query_prompt import ITEM_NAME_EXTRACT_TEMPLATE
from knowledge.utils.client.ai_clients import AIClients
from langchain_core.messages import HumanMessage,SystemMessage

from knowledge.utils.client.storage_clients import StorageClients
from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
from knowledge.utils.milvus_util import create_hybrid_search_requests, execute_hybrid_search_query, item_names_filter
from knowledge.utils.mongo_history_util import get_recent_messages


class ItemNameConfirmNode(BaseNode):

    name = "item_name_confirm"

    def __init__(self):
        super().__init__()
        self._item_name_extractor = ItemNameExtractor(self.logger,self.name)
        self._item_name_aligner = ItemNameAligner(self.logger,self.name)

    def process(self, state: QueryGraphState) -> QueryGraphState:
        # 1.获取用户的原始问题
        original_query = state.get("original_query")
        session_id = state.get('session_id')
        # 2.获取历史对话 session_id由对话窗口创建并且存入充当manggoDB的索引
        chat_history = get_recent_messages(session_id,limit = 10)
        history_text = ""
        for msg in chat_history:
            role = msg.get('role')
            content = msg.get('text',"") # 获取 如果为空输出""
            history_text += f"{role}:{content}\n"
        clean_llm_result = self._item_name_extractor.extract_item_name(original_query,history_text)
        item_names = clean_llm_result.get('item_names')
        rewritten_query = clean_llm_result.get('rewritten_query')
        # 4.查询向量数据库 && 过滤
        if item_names:
            confirmed,options = self._item_name_aligner.match_align_filter(item_names)
        else:
            confirmed,options = [],[]

        # 5 决策分支,更新state 进行回填 主要针对于answer以及商品名称
        # 针对于confirmed 以及option两种不同的情况进行更新
        self._decide(state,item_names,confirmed,options,rewritten_query)

        # 历史回填状态更新 对于没有更新的值进行更新
        state['history'] = chat_history

        return state
    
    def _decide(self,state:QueryGraphState,item_names:List[str],confirmed:List[str],options:List[str],rewritten_query:str):
        """
        根据结果对state进行更新 更新state以及rewirtten_query
        这里就针对于confirmed以及options之间进行抉择
        两者只能使用一个
        """
        if confirmed:
            state['rewritten_query'] = rewritten_query
            state['item_names'] = confirmed
        elif options:
            state['answer'] = (
                f"我不确定您指的是那款产品."
                f"您是在询问以下商品吗:{','.join(options)}?"
            )
        else:
            state['answer'] = "抱歉,我无法识别到您询问的具体产品名称."
            

class ItemNameExtractor:

    def __init__(self,logger,name):
        self.logger = logger
        self.name = name

    def extract_item_name(self,original_query:str,history_text:str) -> dict[str,Any]:
        """
        LLM 根据用户原始问题提取商品名称 
        args:
            original_query: 用户的原始问题
            history_text:格式化后的历史对话文本
        Returns:
            {"item_names":[...],"rewritten_query"}
        思路:
            通过用户的原始问题以及历史对话 对于商品的名称进行提取并且生成
            最终返回ai认为的有关商品名 以及重新编写后的问题
        """
        # 设置result的默认值
        result: dict[str,Any] = {"item_names":[],"rewritten_query":original_query}

        llm_client = AIClients.get_llm_openai(response_format=True)
        # 使用提前写好的封装工具类 确保输出格式为json
        if llm_client is None:
            return result

        # 准备为后序ai调用所生成提示词 使用.format对提示词进行拼接
        human_prompt = ITEM_NAME_EXTRACT_TEMPLATE.format(
            history_text = history_text,
            query = original_query
        )
        system_prompt = "你说一个专业的客服助手,擅长理解用户意图和提取关键信息"

        llm_response = llm_client.invoke([
            SystemMessage(content = system_prompt),
            HumanMessage(content = human_prompt)
        ])
        #需要从大模型输出的json中对json格式进行清洗后获得想要的格式
        llm_content = llm_response.content.strip()

        if not llm_content:
            return result
        try:
            parsed_result = self._clean_parse(llm_content)
            # 对数据进行清洗后 使用清洗后的数据进行修改
            result['rewritten_query'] = parsed_result.get("rewritten_query") or original_query
            result['item_names'] = parsed_result.get("item_names")
        except Exception as e:
            self.logger.error(f"清洗以及解析LLM的输出失败:{str(e)}")

        return result
            

    def _clean_parse(self,llm_content:str) -> dict[str,Any]:
        """
        本方法主要针对于大模型返回的数据进行清理 有部分ai会返回含有
        ```:json
        {
         {
         这种格式的json值 ,所以要使用正则对其进行修改
         }
        }
        ```
        """
        cleaned = re.sub(r"^```(?:json)?\s*","",llm_content.strip())
        # 解析:以```开头并且(? )不获取匹配组 ? 表示出现零次或者一次 替换为""
        # 解析:匹配以```结尾的 然后进行替换为空
        content = re.sub(r"\s*```$","",cleaned)

        try:
            parsed_llm_result = json.loads(content)
            raw_item_names = parsed_llm_result.get('item_names')
            if not isinstance(raw_item_names,list):
                clean_item_names = []
            else:
                clean_item_names = [raw_item for raw_item in raw_item_names if raw_item.strip()]
            raw_rewritten_query = parsed_llm_result.get('rewritten_query')
            clean_rewritten_query = "" if not isinstance(raw_rewritten_query,str) else raw_rewritten_query.strip()

            return {"item_names": clean_item_names,"rewritten_query": clean_rewritten_query}
        except Exception as e:
            raise ValueError(f"JSON反序列llm输出失败:{str(e)}")

class ItemNameAligner:

    def __init__(self,logger,name):
        self.loggin = logger
        self.name = name

    def match_align_filter(self,item_names:List[str]):
        # 这里起的是汇总调用的过程
        # 本质上执行了 匹配,对齐,以及过滤的三步流程

        # 这一步是将查询的结果以及分数值进行输出
        search_result: List[Dict[str,Any]] = self._match_vector(item_names)

        # 这一步进行
        confirmed,options =self._item_name_score_align(search_result)

        if len(confirmed) > 1:
            confirmed = self._item_name_score_filter(confirmed,search_result)

        return confirmed,options


    def _match_vector(self,item_names:List[str]) -> list[Dict[str,Any]]:
        """
        根据LLM提取的商品名,查询向量数据库
        args:
            item_names: LLM 提取商品名称列表
        Returns:
            每个item_name 下的查询结果
            Dict 格式:{"extacted_name":"LLM提取的商品名称",
                        "matches":[{"item_name":"向量数据库","score":分数值}]}
        """
        # 1.定义最终搜索结果
        search_results = []

        # 2.准备客户端 bgm3 以及milvus 一个进行转化向量 一个为了进行向量匹配
        milvus_client = StorageClients.get_milvus_client()
        if milvus_client is None:
            return search_results

        embedding_model = AIClients.get_bge_m3_client()
        if embedding_model is None:
            self.loggin.error(f"获取嵌入模型失败")
            return search_results

        # 首先调用bgem3 模型生成稀疏和稠密向量
        hybrid_embedding_result = generate_bge_m3_hybrid_vectors(embedding_model,item_names)
        # 调用生成的稠密向量和稀疏向量进行混合检索
        for index,extract_item_name in enumerate(item_names):
            hybrid_search_requests = create_hybrid_search_requests(
                dense_vector = hybrid_embedding_result['dense'][index],
                sparse_vector = hybrid_embedding_result['sparse'][index]
            )
            # 进行混合检索进行打分 需要调用工具类
            hybrid_search_result = execute_hybrid_search_query(
                milvus_client,
                collection_name = 'kb_item_names_v1',
                search_requests=hybrid_search_requests,
                ranker_weights=(0.5,0.5),
                norm_score=True,
                output_fields=['item_name']
            )
            # 对获取的数据进行拆分
            item_name_search_result ={
                "extracted_name": extract_item_name,
                "matches":[
                    {"item_name":h["entity"]["item_name"],"score":h["distance"]}
                    for h in (hybrid_search_result[0] if hybrid_search_result else [])

                ]
            }
            search_results.append(item_name_search_result)
        # 返回了预期的拆分结果
        return search_results

    def _item_name_score_align(self,search_results):
        """
        本方法的目标根据商品名称进行对齐
        将商品名称根据指定好的逻辑转化图进行转化 
        转为confirmed 以及options
        """
        confirmed = []
        options = []
        # 这一步是将商品名称进行遍历 对于每一个ai给出的待选项进行选择
        for item_name_search_result in search_results:
            extracted_name = item_name_search_result.get('extracted_name')
            # 下面的目的是将针对于这个题目所匹配的名称得分 按照大小进行排序
            # 这里的目的是为后续的只取一个最高分做准备
            matches = sorted(
                item_name_search_result.get('matches'),
                key=lambda x: x['score'],
                reverse=True
            )
            print(matches)
            # 商品对齐逻辑
            # 高分区 
            # 如果商品名称和检索的标题一直则进行直接导入confirm 
            # 或者分数大于0.7 且唯一 则直接添加
            # 如果出现多个则选择前三条进行候选
            # 中分区
            # 在大于0.6小于0.7区间的
            # 返回:confirmed(确认列表)[本质上不限制 因为单个候选词一般只能有一个confirm 和 option(候选列表,最多三个)
            # 一旦出现存在confirmed列表 就自动将option进行忽略了
            high = [m for m in matches if m.get('score')>= 0.7]
            if high:
                extract = None
                for h in high:
                    if str(h['item_name']) == extracted_name:
                        extract = h
                        break
                if extract:
                    picked = extract["item_name"]
                # 如果出现名称一致的商品名称 则直接进行添加
                # confirmed中没有出现类似的则直接进行输出
                    if picked not in confirmed:
                        confirmed.append(picked)
                elif len(high) == 1:
                    picked = high[0]["item_name"]
                    if picked not in confirmed:
                        confirmed.append(picked)
                else:
                    # 当出现多种高置信值后的情况
                    for h in high[:3]:
                        picked = h.get('item_name')
                        if picked not in options and picked not in confirmed:
                            options.append(picked)
            else:
                # 针对于中置信的情况
                mid = [m for m in matches if 
                       m['score'] >= 0.6 and m.get('item_name') not in options 
                       and m.get('item_name') not in confirmed]
                if mid:
                    for m in mid[:3]:
                        picked = m.get('item_name')
                        options.append(picked)
        return confirmed,options[:3]
    
    def _item_name_score_filter(self,confirmed:List[str],search_results:List[Dict[str,Any]]):
        """
        本方法的作用是剔除分数差过大的情况
        [item1:90 , item2:80 ,item3:73]
        设定断崖分数为15
        所以要对item3进行剔除
        """
        item_name_score = {}
        for search_result in search_results:
            matches = search_result.get('matches')
            for m in matches:
                score = m.get('score')
                item_name = m.get('item_name')
                if item_name in confirmed:
                    item_name_score[item_name] = max(item_name_score.get(item_name) or 0, score)
        sorted_item_name_score = sorted(item_name_score.items(),key=lambda x:x[1],reverse=True)
        max_item_name_score = sorted_item_name_score[0][1]
        return [name for name,score in item_name_score.items() if max_item_name_score - score <=0.15]


if __name__ == "__main__":
    test_state: QueryGraphState = {
        "original_query": "烫金机怎么进行使用?"
    }
    print(f"输入: {json.dumps(test_state, ensure_ascii=False, indent=2)}\n")

    node_item_name_confirm = ItemNameConfirmNode()
    result = node_item_name_confirm.process(test_state)
    print(f"确认商品: {result.get('item_names')}")
    print(f"改写查询: {result.get('rewritten_query')}")
    if result.get("answer"):
        print(f"拦截回复: {result.get('answer')}")
        