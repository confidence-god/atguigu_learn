from typing import Any, Dict, List
from cv2 import normalize
from langchain_protocol import Any
from knowledge.processor.query_process.base import BaseNode, setup_logging
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.client.ai_clients import AIClients


class RerankNode(BaseNode):
    name = "rerank"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        rerank排序的主要作用就是实现
        对于倒序排序融合中获得的数据以及网络搜索得到的数据进行重排序
        向量检索以及假设答案hyde检索本质使用的是双塔模型
        而重排序模型使用的交叉编码器模型
        双塔模型 : 本质上采用切片和问题 分别进行向量化后进行匹配
        交叉编码模型: 直接将问题和切片直接进行交叉检索 精度高 缺点只能运行检索
        需要采用问题+结果进行精排序
        """
        #获取query
        user_query = state.get('rewritten_query','') or state.get('original_query','')
        #合并多源文档
        merged_multi_docs = self._merge_multi_scorce_docs(state)
        #Rerank精细排序
        reranked_docs = self._rerank_merged_docs(user_query,merged_multi_docs)

        cutoff_docs = self._cliff_cutoff(reranked_docs)

        state['reranked_docs'] = cutoff_docs
        return state

    def _merge_multi_scorce_docs(self,state):
        """
        将搜索到的切片数据和rrf后的数据进行合并进行重排序
        """
        final_docs = []

        for rrf_doc in (state.get('rrf_chunks') or []):
            if not isinstance(rrf_doc,dict):
                continue
            title = rrf_doc.get('title','').strip()
            chunk_id = rrf_doc.get('chunk_id')
            content = rrf_doc.get('content','').strip()
            format_rrf_doc = self._format_rrf_docs(
                content = content,title = title,chunk_id = chunk_id,source ="local"
            )
            final_docs.append(format_rrf_doc)
        for web_doc in (state.get('web_search_docs') or []):
            if not isinstance(web_doc,dict):
                continue
            content = web_doc.get('content','') or web_doc.get('snippet','').strip()
            if not content:
                continue
            title = web_doc.get('title','').strip()
            url = web_doc.get('url','').strip()
            format_web_doc = self._format_rrf_docs(
                content=content, title=title, url=url, source="web"
            )
            final_docs.append(format_web_doc)

        self.logger.info(f"收集到准备进行 Rerank 精排的文档 {len(final_docs)}")
        return final_docs

    def _format_rrf_docs(self, content: str, title: str = "", chunk_id=None,
                        url: str = "", source: str = ""):
        """
        对于已经有的值进行封装
        """
        return {
            "content": content,
            "title": title,
            "chunk_id": chunk_id,
            "url": url,
            "source": source
        }

    def _rerank_merged_docs(self, user_query: str, merged_multi_docs: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
        """使用 Reranker 模型对文档进行精排"""
        if not merged_multi_docs:
            return []

        rerank_client = AIClients.get_bge_m3_rerank_client()
        if rerank_client is None:
            self.logger.error("重排序模型获取失败")
            return []

        query_doc_content_pairs = [(user_query, doc.get('content')) for doc in merged_multi_docs]

        try:
            rerank_scores = rerank_client.compute_score(sentence_pairs=query_doc_content_pairs,normalize=True)

            # 单文档防护
            if isinstance(rerank_scores, (float, int)):
                rerank_scores = [rerank_scores]

            # 归一化处理
            score_docs = [{**doc, "score": score} for doc, score in zip(merged_multi_docs, rerank_scores)]

            sorted_score_docs = sorted(score_docs, key=lambda x: x["score"], reverse=True)

            return sorted_score_docs

        except Exception as e:
            self.logger.error(f"Rerank 重排序失败: {str(e)}")
            return [{**doc, "score": None} for doc in merged_multi_docs]

    def _cliff_cutoff(self,reranked_docs:List[dict[str,any]]) -> List[dict[str,any]]:
        """
        断言动态截断
        扫描所有相邻分数差,找到最大落差位置进行截断.
        本项目使用的是第一断崖截断
        参数:
        reranksed_docs:按照分数降序排序的文档列表
        rerank_min_top_k:最少返回文档数
        rerank_max_top_k:最多返回文档数量
        返回值:
        截断后的文档列表
        """
        upper_bound = min(self.config.rerank_max_top_k,len(reranked_docs))
        lower_bound = min(self.config.rerank_min_top_k,upper_bound)

        if upper_bound<=1:
            return reranked_docs[:upper_bound]

        cut_off = upper_bound
        max_gap = 0.0

        for i in range(0,upper_bound - 1):
            current_score = reranked_docs[i].get('score')
            next_score = reranked_docs[i+1].get('score')

            if current_score is None or next_score is None:
                continue

            gap = current_score - next_score

            if gap >= self.config.rerank_gap_abs and gap > max_gap:
                max_gap = gap
                cut_off = i + 1
                self.logger.info(f"位置{cut_off}发生断崖,gap = {gap:.4f}")
            # 兜底:不管断崖在哪,至少保留lower_bound个
        cut_off = max(cut_off,lower_bound)
        return reranked_docs[:cut_off]
    

if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    setup_logging()

    print("=" * 60)
    print("开始测试: 重排序节点 (RerankNode)")
    print("=" * 60)

    mock_state = {
        "rewritten_query": "怎么测这块主板的短路问题？",
        "rrf_chunks": [
            {"chunk_id": "local_1", "title": "主板维修手册",
             "content": "主板短路通常表现为通电后风扇转一下就停，可以使用万用表的蜂鸣档测量。"},
            {"chunk_id": "local_2", "title": "闲聊",
             "content": "今天中午去吃猪脚饭吧，这块主板外观很漂亮。"},
        ],
        "web_search_docs": [
            {"url": "https://example.com/repair", "title": "短路查修指南",
             "snippet": "主板通电前先打各主供电电感的对地阻值，阻值偏低就是短路。"},
            {"url": "https://example.com/news", "title": "科技新闻",
             "snippet": "苹果发布新款手机，A系列芯片性能提升20%。"},
        ],
    }

    print("【输入状态】:")
    print(f"  查询: {mock_state['rewritten_query']}")
    print(f"  本地文档: {len(mock_state['rrf_chunks'])} 篇")
    print(f"  网络文档: {len(mock_state['web_search_docs'])} 篇")
    print("-" * 60)

    node = RerankNode()
    result = node.process(mock_state)

    print("\n【重排序结果】:")
    for i, doc in enumerate(result["reranked_docs"], 1):
        score = doc.get('score')
        score_str = f"{score:.4f}" if score is not None else "N/A"
        print(f"[{i}] score={score_str} | {doc['source']:5} | {doc['content'][:50]}...")

    print("-" * 60)
    print("测试完成")
    
        