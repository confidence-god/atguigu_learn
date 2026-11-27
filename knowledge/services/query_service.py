from readline import clear_history
from turtle import up
import uuid
import logging
from typing import List,Dict,Any
from knowledge.processor.query_process.main_graph import query_app

from knowledge.utils import mongo_history_util
from knowledge.utils.task_util import TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, TASK_STATUS_PROCESSING, get_task_result, update_task_status



logger = logging.getLogger(__name__)

class QueryService:

    # 生成会话id
    def genrate_session_id(self)->str:
        return str(uuid.uuid4())

    def genrate_task_id(self) -> str:
        return str(uuid.uuid4())

    def run_query_graph(self,task_id:str,session_id:str,user_query:str,is_stream:bool):
        """
        执行langgraph 查询流程,也就是这里是启动的总按钮
        注意:流式模式的SSE队列由路由层再调用前创建
        """
        # 1.更新任务状态
        update_task_status(task_id,TASK_STATUS_PROCESSING)

        try:
            default_state = {
                "original_query":user_query,
                "session_id":session_id,
                "task_id":task_id,
                "is_stream":is_stream
            }

            query_app.invoke(default_state)
            #对于整个图节点进行调用

            update_task_status(task_id,TASK_STATUS_COMPLETED)

        except Exception as e:
            logger.error(f"查询流程执行失败:{e}",exc_info=True)

            update_task_status(task_id,TASK_STATUS_FAILED)

    # 尝试从state中取出答案
    def get_answer(self,task_id:str)->str:
        return get_task_result(task_id,"answer","")
    
    def get_history(self,session_id:str,limit:int = 50)->List[Dict[str,Any]]:
        from knowledge.utils.mongo_history_util import get_recent_messages
        records = get_recent_messages(session_id,limit=limit)
        return [{
            "_id":str(r.get('_id',"")),
            "session_id":r.get("session_id",""),
            "role":r.get("role",""),
            "text":r.get("text",""),
            "rewritten_query":r.get("rewritten_query",""),
            "item_names":r.get("item_name",[]),
            "ts":r.get("ts"),
        } for r in records
        ]

    def clear_history(self,session_id:str) -> int:
        from knowledge.utils.mongo_history_util import clear_history
        # 此处的两个history并不是同一个 他们分别有着不同的代指
        # 上面是关于方法的调用 下面是关于工具类方法的使用 由于LEGB作用域原则
        return clear_history(session_id)