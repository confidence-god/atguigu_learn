"""AI 模型客户端单例管理（迁移自 knowledge/utils/client/ai_clients.py）。

修复项：
1. 修复 BGE_FP16 环境变量字符串 "0" 直接传入导致 bool("0") == True 的 Bug；
2. 修复 Reranker 错误读取 BGE_DEVICE/BGE_FP16 而未读取 BGE_RERANKER_DEVICE/BGE_RERANKER_FP16 的问题；
3. 清理冗余/错误导入，统一从环境变量读取温度参数，零硬编码密钥。
"""

import logging
import threading
from typing import Optional

from dotenv import load_dotenv
from FlagEmbedding import FlagReranker
import httpx
from langchain_openai import ChatOpenAI
from openai import OpenAI
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

from financial_rag.utils.client.base import BaseClientManager

logger = logging.getLogger(__name__)
load_dotenv()

# 跳过本地系统代理直连模型 API，避免代理干扰
_no_proxy_http_client = httpx.Client(trust_env=False, timeout=120.0)


class AIClients(BaseClientManager):
    """统一管理 OpenAI(VLM) / ChatOpenAI(LLM) / BGE-M3 / BGE-Reranker 单例。"""

    # ── OpenAI 原生客户端（用于 VLM 多模态图表解读）──
    _openai_client: Optional[OpenAI] = None
    _openai_lock = threading.Lock()

    @classmethod
    def get_openai(cls) -> OpenAI:
        return cls._get_or_create("_openai_client", cls._openai_lock, cls._create_openai)

    @classmethod
    def _create_openai(cls) -> OpenAI:
        try:
            api_key = cls._require_env("DASHSCOPE_API_KEY")
            base_url = cls._require_env("DASHSCOPE_BASE_URL")
            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                http_client=_no_proxy_http_client,
            )
            logger.info(f"OpenAI/VLM 客户端初始化成功: {base_url}")
            return client
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"OpenAI 客户端创建失败: {e}")
            raise ConnectionError(f"OpenAI 连接失败: {e}") from e

    # ── ChatOpenAI LLM 客户端（区分普通文本模式与 JSON 严格输出模式）──
    _openai_llm_text_client: Optional[ChatOpenAI] = None
    _openai_llm_text_lock = threading.Lock()

    _openai_llm_json_client: Optional[ChatOpenAI] = None
    _openai_llm_json_lock = threading.Lock()

    @classmethod
    def get_llm_openai(cls, response_format: bool = False) -> ChatOpenAI:
        """获取 LLM 客户端。

        Args:
            response_format: True 返回强制 JSON 输出模式的客户端，False 返回标准文本/工具调用客户端。
        """
        if response_format:
            return cls._get_or_create(
                "_openai_llm_json_client",
                cls._openai_llm_json_lock,
                lambda: cls._create_llm_openai(True),
            )
        return cls._get_or_create(
            "_openai_llm_text_client",
            cls._openai_llm_text_lock,
            lambda: cls._create_llm_openai(False),
        )

    @classmethod
    def _create_llm_openai(cls, response_format: bool) -> ChatOpenAI:
        try:
            api_key = cls._require_env("DASHSCOPE_API_KEY")
            base_url = cls._require_env("DASHSCOPE_BASE_URL")
            model_name = cls._require_env("LLM_DEFAULT_MODEL")
            temperature = float(cls._get_env("LLM_DEFAULT_TEMPERATURE", "0.0"))

            model_kwargs = {}
            if response_format:
                model_kwargs["response_format"] = {"type": "json_object"}

            client = ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                model_kwargs=model_kwargs,
                http_client=_no_proxy_http_client,
            )
            logger.info(f"ChatOpenAI 客户端初始化成功 (model={model_name}, json_mode={response_format})")
            return client
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"ChatOpenAI 客户端初始化失败: {e}")
            raise ConnectionError(f"ChatOpenAI 连接失败: {e}") from e

    # ── BGE-M3 混合向量嵌入模型 ──
    _bge_m3_client: Optional[BGEM3EmbeddingFunction] = None
    _bge_m3_lock = threading.Lock()

    @classmethod
    def get_bge_m3_client(cls) -> BGEM3EmbeddingFunction:
        return cls._get_or_create("_bge_m3_client", cls._bge_m3_lock, cls._create_bge_m3_client)

    @classmethod
    def _create_bge_m3_client(cls) -> BGEM3EmbeddingFunction:
        try:
            model_name = cls._require_env("BGE_M3_PATH")
            device = cls._get_env("BGE_DEVICE", "cpu")
            fp16 = cls._parse_bool(cls._get_env("BGE_FP16", "0"), default=False)

            bge_m3_ef = BGEM3EmbeddingFunction(
                model_name=model_name,
                device=device,
                use_fp16=fp16,
            )
            logger.info(f"BGE-M3 客户端初始化成功 (device={device}, fp16={fp16})")
            return bge_m3_ef
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"BGE-M3 客户端初始化失败: {e}")
            raise ConnectionError(f"BGE-M3 创建失败: {e}") from e

    # ── BGE-Reranker 交叉编码器精排模型 ──
    _bge_rerank_client: Optional[FlagReranker] = None
    _bge_rerank_lock = threading.Lock()

    @classmethod
    def get_bge_rerank_client(cls) -> FlagReranker:
        return cls._get_or_create("_bge_rerank_client", cls._bge_rerank_lock, cls._create_bge_rerank_client)

    # 保留兼容别名，方便迁移参考原项目代码
    get_bge_m3_rerank_client = get_bge_rerank_client

    @classmethod
    def _create_bge_rerank_client(cls) -> FlagReranker:
        try:
            model_name_or_path = cls._require_env("BGE_RERANKER_LARGE")
            device = cls._get_env("BGE_RERANKER_DEVICE", cls._get_env("BGE_DEVICE", "cpu"))
            fp16 = cls._parse_bool(
                cls._get_env("BGE_RERANKER_FP16", cls._get_env("BGE_FP16", "0")),
                default=False,
            )

            reranker = FlagReranker(
                model_name_or_path=model_name_or_path,
                device=device,
                use_fp16=fp16,
            )
            logger.info(f"BGE-Reranker 客户端初始化成功 (device={device}, fp16={fp16})")
            return reranker
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"BGE-Reranker 客户端初始化失败: {e}")
            raise ConnectionError(f"BGE-Reranker 创建失败: {e}") from e
