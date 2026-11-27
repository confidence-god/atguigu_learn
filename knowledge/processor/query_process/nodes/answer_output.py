from typing import Dict, List, Tuple

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompt.query_prompt import ANSWER_PROMPT
from knowledge.utils.client.ai_clients import AIClients
from knowledge.utils.mongo_history_util import save_chat_message
from knowledge.utils.sse_util import SSEEvent, push_sse_event
from knowledge.utils.task_util import set_task_result


class AnswerOutputNode(BaseNode):
    name = "answer_output"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        Args:
            state: 需要包含task_id,session_id,reranked_docs等
        Returns:
            更新后的state,包含answer和prompt
        方法的目的是将提示词进行整合 将问题和提示词进行整合后
        交给ai进行输出 输出之后将ai的输出选择采用直接输出还是流式输出
        最后将ai的问答历史情况存储到mangoBD中
        """
        task_id = state.get('task_id')
        is_stream = state.get('is_stream')

        if state.get('answer'):
            self._push_existing_answer(state)
        else:
            prompt = self._bulid_prompt(state)
            state["prompt"] = prompt
            self._generate_answer(state,prompt)

        self._write_history(state)

        if is_stream:
            push_sse_event(task_id,SSEEvent.FINAL,{"answer":state.get("answer","")})

        return state

    def _push_existing_answer(self,state:QueryGraphState):
        """
        非流式模型:存入任务结果;流式模型:让FINAL统一推送
        """
        if not state.get("is_stream"):
            set_task_result(state["task_id"],"answer",state['answer'])

    def _bulid_prompt(self,state:QueryGraphState) -> str:
        """
        根据历史检索结果,历史对话组装LLM提示词
        要根据历史限制进行提示词的获取和组装
        期待的返回结果
        针对于ANSWER_PROMPT进行添加相关数据
        """
        char_budget = self.config.max_context_chars

        # 1.获取问题和商品名称
        question = state.get('rewritten_query') or state.get('original_query',"")
        item_names = state['item_names']

        # 这里要对切分后的文本片段进行组装 调用方法进行组装
        context_str,char_budget = self._format_reranked_docs(
            state.get("reranked_docs") or [],char_budget
        )
        # 2.格式化上下文文档
        history_str,char_budget = self._format_char_history(
            state.get("history") or [],char_budget
        )

        return ANSWER_PROMPT.format(
            context = context_str or "无参考内容",
            history = history_str if history_str else "暂无历史对话",
            item_names = ",".join(item_names),
            question = question
        )


    def _format_reranked_docs(self,reranked_docs:List[dict],char_budget:int)->Tuple[str,int]:
        """
        本函数由_bulid_prompt调用
        作用是将获取的文档按照规定的格式进行组装
        """
        formatted_lines = []
        user_chars = 0

        for idx,doc in enumerate(reranked_docs,1):
            content = doc.get('context',"").strip()
            if not content:
                continue
            mate_tags = [f"[{idx}]"]
            # 这里是对应的列表的位置
            for field,template in [
                ('source',"[source={}]"),
                ('chunk_id',"[chunk_id={}]"),
                ('urls',"[url={}]"),
                ('title',"[title={}]")
            ]:
                field_value = str(doc.get('field',"")).strip()
                if field_value:
                    mate_tags.append(template.format(field_value))
            # 这里的score本质上还是进行填充 只不过需要保留小数所以要手动操作
            relevance_score = doc.get('score')
            if relevance_score is not None:
                mate_tags.append(f"{float(relevance_score):.4f}")

            doc_entry = " ".join(mate_tags)+"\n"+content
            if user_chars+len(doc_entry)>=char_budget:
                break
            formatted_lines.append(doc_entry)
            user_chars=user_chars+len(doc_entry)+2
        return "\n\n".join(formatted_lines),char_budget-user_chars
    
    def _format_char_history(self,chat_history:List[Dict],char_budget:int)->Tuple[str,int]:
        """
        格式化历史对话
        本方法的作用将历史对话整合添加到提示词中
        """
        formatted_lines = []
        used_chars = 0
        role_label_map = {"user":"用户","assistant":"助手"}

        for message in chat_history:
            role = message.get("role","")
            text = message.get("text","")
            if not text or role not in role_label_map:
                continue
            formatted_line = f"{role_label_map[role]}:{text}"

            if used_chars+len(formatted_line) > char_budget:
                break

            formatted_lines.append(formatted_line)
            used_chars +=len(formatted_line)+1

        return "\n".join(formatted_lines),char_budget - used_chars

    def _generate_answer(self,state,prompt):
        """
        调用LLM生成答案(流式/非流式)
        总体分为四个输出 有答案流式/非流式 无答案流式/非流式
        """
        self.log_step("generate","生成答案")
        llm_client = AIClients.get_llm_openai(False)
        if llm_client is None:
            raise ValueError("LLM客户端初始化失败")

        task_id = state['task_id']

        if state.get('is_stream'):
            state['answer'] = self._stream_generate(llm_client,prompt,task_id)
        else:
            state['answer'] = self._invoke_generate(llm_client,prompt)
            set_task_result(task_id,"answer",state['answer'])

    def _invoke_generate(self,llm_client,prompt)->str:
        """
        非流式生成
        """
        self.log_step("generate","生成答案")
        try:
            response = llm_client.invoke(prompt)
            return response.content
        except Exception as e:
            self.logger.error(f"生成回答错误:{e}")
            return "抱歉,生成回答时出现错误"

    def _stream_generate(self,llm_client,prompt,task_id):
        """
        流式生成,逐chunk推送delta事件
        """
        accumulated_answer = ""
        try:
            for chunk in llm_client.stream(prompt):
                delta_text = getattr(chunk,"content","") or ""
                if delta_text:
                    accumulated_answer += delta_text
                    push_sse_event(task_id,"delta",{"delta":delta_text})
        except Exception as e:
            self.logger.error(f"流程生成出错:{e}")
        return accumulated_answer

    def _write_history(self,state:QueryGraphState):
        session_id = state['session_id']
        rewritten_query = state.get("rewritten_query","") or state.get("original_query","")
        item_names = state.get("item_names") or []
        try:
            save_chat_message(
                session_id = session_id,
                role = "user",
                text = state["original_query"],
                rewritten_query=rewritten_query,
                item_names = item_names,
            )
            if state.get("answer"):
                save_chat_message(
                    session_id=session_id,
                    role = "assistant",
                    text = state['answer'],
                    rewritten_query=rewritten_query,
                    item_names=item_names,
                )
        except Exception as e:
            self.logger.warning(f"写入历史记录失败:{e}")

if __name__ == "__main__":
    from dotenv import load_dotenv
    import json

    load_dotenv()

    from knowledge.processor.query_process.base import setup_logging
    setup_logging()

    print("=" * 60)
    print("开始测试: 答案生成节点 (AnswerOutputNode)")
    print("=" * 60)

    # 构造模拟状态
    mock_state = {
        "task_id": "test_task_001",
        "session_id": "test_session_001",
        "is_stream": False,
        "original_query": "万用表怎么测电压？",
        "rewritten_query": "RS-12数字万用表如何测量电压？",
        "item_names": ["RS-12数字万用表"],
        "reranked_docs": [
            {
                "content": "数字万用表测量电压步骤：1. 将旋钮转到V档位；2. 黑表笔插COM孔，红表笔插V孔；3. 将表笔并联到被测点两端。",
                "source": "local",
                "chunk_id": "chunk_001",
                "title": "万用表使用手册",
                "score": 0.9234
            },
            {
                "content": "测量直流电压时需注意正负极性，红表笔接正极，黑表笔接负极。",
                "source": "web",
                "url": "https://example.com/guide",
                "title": "电压测量指南",
                "score": 0.8756
            }
        ],
        "history": [
            {"role": "user", "text": "万用表是什么？"},
            {"role": "assistant", "text": "万用表是一种多功能电子测量仪器..."}
        ],
    }

    print("【输入状态】:")
    print(f"  query: {mock_state['rewritten_query']}")
    print(f"  item_names: {mock_state['item_names']}")
    print(f"  reranked_docs: {len(mock_state['reranked_docs'])} 篇")
    print("-" * 60)

    # 执行答案生成
    node = AnswerOutputNode()
    result = node.process(mock_state)

    # 打印结果
    print("\n【生成结果】:")
    print("-" * 60)
    print(result.get("answer", "无答案"))
    print("-" * 60)

    print("\n测试完成")