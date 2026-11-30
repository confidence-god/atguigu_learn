"""统一自定义异常体系（合并自 knowledge 导入与查询流程异常，补充金融场景异常）。"""

from typing import Optional


class FinancialRAGError(Exception):
    """金融 RAG 工作流基础异常。"""

    def __init__(self, message: str, node_name: str = "", cause: Optional[Exception] = None):
        self.node_name = node_name
        self.cause = cause
        super().__init__(message)

    def __str__(self) -> str:
        parts = []
        if self.node_name:
            parts.append(f"[{self.node_name}]")
        parts.append(super().__str__())
        if self.cause:
            parts.append(f"(原因: {self.cause})")
        return " ".join(parts)


class ImportProcessError(FinancialRAGError):
    """导入流程基础异常。"""


class QueryProcessError(FinancialRAGError):
    """查询流程基础异常。"""


class StateFieldError(FinancialRAGError):
    """图状态必需字段缺失或类型不符异常。"""

    def __init__(
        self,
        node_name: str = "",
        field_name: str = "",
        expected_type: Optional[type] = None,
        message: str = "",
        cause: Optional[Exception] = None,
    ):
        self.field_name = field_name
        self.expected_type = expected_type
        if not message:
            message = f"状态字段 '{field_name}' 缺失或无效"
            if expected_type:
                message += f"，期望类型: {expected_type.__name__}"
        super().__init__(message, node_name=node_name, cause=cause)


class ConfigurationError(FinancialRAGError):
    """配置或环境变量错误。"""


class ValidationError(FinancialRAGError):
    """数据校验错误。"""


class FileProcessingError(ImportProcessError):
    """文件读写、格式不支持或损坏错误。"""


class PdfConversionError(FileProcessingError):
    """MinerU PDF 转 Markdown 失败。"""


class ExcelParsingError(FileProcessingError):
    """Excel / CSV 解析或财务数值清洗失败。"""


class ImageProcessingError(FileProcessingError):
    """金融图表 VLM 摘要或 MinIO 上传失败。"""


class DocumentSplitError(ImportProcessError):
    """父子切分或跨页表格拼接失败。"""


class EmbeddingError(FinancialRAGError):
    """向量生成失败。"""


class LLMError(FinancialRAGError):
    """LLM / VLM 调用或结构化输出解析失败。"""


class StorageError(FinancialRAGError):
    """底层存储访问错误。"""


class MilvusError(StorageError):
    """Milvus 操作失败。"""


class MongoDBError(StorageError):
    """MongoDB 操作失败。"""


class MinioError(StorageError):
    """MinIO 对象存储操作失败。"""


class PostgresError(StorageError):
    """PostgreSQL 操作失败。"""


class SearchError(QueryProcessError):
    """向量检索、混合检索或联网检索失败。"""


class RerankError(QueryProcessError):
    """精排重排序失败。"""


class EntityAlignmentError(QueryProcessError):
    """金融实体（公司/股票代码）归一化对齐失败。"""


class SqlSecurityError(QueryProcessError):
    """SQL 安全审计拦截异常（检测到非只读操作或高危语句）。"""


class SqlExecutionError(QueryProcessError):
    """Text-to-SQL 执行失败。"""


class CalculationError(QueryProcessError):
    """金融计算工具（calc_tools）执行失败。"""


class ComplianceRejectionError(QueryProcessError):
    """金融合规策略触发拦截。"""
