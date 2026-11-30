"""客户端单例管理器基类（迁移自 knowledge/utils/client/base.py）。"""

import logging
import os
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


class BaseClientManager:
    """线程安全的延迟初始化客户端管理器基类。

    提供：
    - `_require_env()`: 读取必需环境变量，缺失立即抛错
    - `_get_env()`: 读取可选环境变量（带默认值）
    - `_parse_bool()`: 正确解析 "1"/"true"/"yes" 为布尔值，避免 bool("0") == True 陷阱
    - `_get_or_create()`: 双重检查锁单例模板方法
    """

    @staticmethod
    def _require_env(key: str) -> str:
        value = os.getenv(key)
        if value is None or not value.strip():
            raise EnvironmentError(f"缺少必需的环境变量: {key}")
        return value.strip()

    @staticmethod
    def _get_env(key: str, default: str = "") -> str:
        value = os.getenv(key)
        if value is None or not value.strip():
            return default
        return value.strip()

    @staticmethod
    def _parse_bool(value: Optional[str], default: bool = False) -> bool:
        if value is None:
            return default
        return value.strip().lower() in ("1", "true", "yes", "on")

    @classmethod
    def _get_or_create(cls, attr_name: str, lock: threading.Lock, factory: Callable[[], Any]) -> Any:
        instance = getattr(cls, attr_name, None)
        if instance is not None:
            return instance

        with lock:
            instance = getattr(cls, attr_name, None)
            if instance is not None:
                return instance
            instance = factory()
            setattr(cls, attr_name, instance)
            return instance
