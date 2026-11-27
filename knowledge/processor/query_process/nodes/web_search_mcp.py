import asyncio
from json import JSONDecodeError
from typing import Dict
from agents.mcp import MCPServerStreamableHttp
from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.exceptions import StateFieldError
from knowledge.processor.query_process.state import QueryGraphState

# 使用mvp进行联网搜索后得到答案后进行拼接并进行检索

import os
for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(proxy_key, None)

class WebSearchMcpNode(BaseNode):
    name = "web_search_mcp"

    def process(self, state: QueryGraphState) -> Dict:
        validated_query,validate_item_names = self._validate_state(state)

        try:
            mcp_result = asyncio.run(self._execute_web_mcp_search(validated_query))
        except Exception as e:
            self.logger.error(f"web_search_mcp 执行失败（降级返回空列表）: {e}")
            return {"web_search_docs": []}
        if not mcp_result:
            return {"web_search_docs": []}

        return {
            "web_search_docs": mcp_result
        }
    
    def _validate_state(self, state: QueryGraphState):
        """校验输入参数。

        Args:
            state: 查询图状态。

        Returns:
            校验后的 rewritten_query 和 item_names。

        Raises:
            StateFieldError: 参数校验失败时抛出。
        """
        # 1. 获取参数
        rewritten_query = state.get('rewritten_query')
        item_names = state.get('item_names')

        # 2. 校验
        if not rewritten_query or not isinstance(rewritten_query, str):
            raise StateFieldError(node_name=self.name, field_name='rewritten_query', expected_type=str)

        if not item_names or not isinstance(item_names, list):
            raise StateFieldError(node_name=self.name, field_name='item_names', expected_type=list)

        # 3. 返回
        return rewritten_query, item_names

    async def _execute_web_mcp_search(self, validated_query: str):
        """异步执行 MCP 网络搜索。

        使用 async with 上下文管理器自动管理连接生命周期：
        - 进入 with 块时自动建立连接（connect）
        - 退出 with 块时自动关闭连接（cleanup），即使抛异常也会执行

        Args:
            validated_query: 校验后的查询文本。

        Returns:
            搜索结果列表，每项包含 title、url、snippet。
        """
        # 1. 定义 MCP 客户端（Streamable HTTP 模式，自动管理连接）
        async with MCPServerStreamableHttp(
            name="search_mcp",
            params={
                "url": self.config.mcp_dashscope_base_url,
                "headers": {"Authorization": f"Bearer {self.config.dashscope_api_key}"},
                "timeout": 300,#单次请求超时,秒
                "terminate_on_close": True,
            },
            max_retry_attempts=2,#失败重试次数
            cache_tools_list=True,#缓存工具列表避免重复请求
            client_session_timeout_seconds=30 #客户端会话超时,秒
        ) as client:

            # 2. 调用工具
            execute_tool_result = await client.call_tool(
                tool_name="bailian_web_search",
                arguments={"query": validated_query, "count": 3}#3条数据
            )

            # 3. 解析工具执行完的结果
            # 3.1 获取最外层的对象
            if not execute_tool_result:
                return []
            # 3.2 获取对象的 content 属性
            if not execute_tool_result.content[0]:
                return []
            # 3.3 获取 TextContent 对象的 text
            text_content_text: str = execute_tool_result.content[0].text
            if not text_content_text:
                return []
            # 3.4 反序列化
            try:
                text_content_text: Dict[str, Any] = json.loads(text_content_text)

                # a) 获取 pages
                pages = text_content_text.get('pages', "")
                if not pages:
                    return []
                search_result = []
                # b) 遍历得到每一个结果
                for page in pages:
                    snippet = page.get('snippet', "").strip()
                    title = page.get('title', "").strip()
                    url = page.get('url', "").strip()
                    search_result.append({"snippet": snippet, "title": title, "url": url})
                # c) 最终返回
                return search_result
            except JSONDecodeError as e:
                self.logger.error(
                    f"反序列MCP结果失败信息 {str(e.msg)} 原文{e.doc} 位置{e.pos}"
                )
                return []

if __name__ == '__main__':
    import json

    state = {
        "rewritten_query": "今天的天气怎么样",
        "item_names": ["RS-12 数字万用表"]
    }

    web_mcp_search = WebSearchMcpNode()
    result = web_mcp_search.process(state)

    for r in result.get('web_search_docs', []):
        print(json.dumps(r, ensure_ascii=False, indent=2))