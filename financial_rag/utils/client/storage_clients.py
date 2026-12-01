"""存储与数据引擎客户端单例管理。

迁移自 knowledge/utils/client/storage_clients.py，并扩展金融 RAG 所需的：
- PostgreSQL 读写引擎（供导入流水线与元数据管理）
- PostgreSQL 只读引擎（专供 Text-to-SQL，数据库层防写删改）
- Redis 客户端（供任务状态、SSE 缓冲与高频实体缓存）
"""

import logging
from pathlib import Path
import threading
from typing import Optional
from urllib.parse import quote_plus

from dotenv import load_dotenv
from minio import Minio
from pymilvus import MilvusClient
from pymongo import MongoClient
from pymongo.database import Database
import redis
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from financial_rag.utils.client.base import BaseClientManager

logger = logging.getLogger(__name__)
_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=_ENV_PATH if _ENV_PATH.exists() else None)


class StorageClients(BaseClientManager):
    """统一管理 MinIO / Milvus / MongoDB / PostgreSQL(读写+只读) / Redis 客户端单例。"""

    # ── MinIO ──
    _minio_client: Optional[Minio] = None
    _minio_lock = threading.Lock()

    @classmethod
    def get_minio_client(cls) -> Minio:
        return cls._get_or_create("_minio_client", cls._minio_lock, cls._create_minio)

    @classmethod
    def _create_minio(cls) -> Minio:
        try:
            endpoint = cls._require_env("MINIO_ENDPOINT")
            access_key = cls._require_env("MINIO_ACCESS_KEY")
            secret_key = cls._require_env("MINIO_SECRET_KEY")
            bucket_name = cls._require_env("MINIO_BUCKET_NAME")
            secure = cls._parse_bool(cls._get_env("MINIO_SECURE", "false"), default=False)

            client = Minio(endpoint, access_key, secret_key, secure=secure)
            if not client.bucket_exists(bucket_name):
                client.make_bucket(bucket_name)
                logger.info(f"MinIO 自动创建存储桶: {bucket_name}")
            else:
                logger.info(f"MinIO 存储桶已就绪: {bucket_name}")
            return client
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"MinIO 客户端初始化失败: {e}")
            raise ConnectionError(f"MinIO 连接失败: {e}") from e

    # ── Milvus ──
    _milvus_client: Optional[MilvusClient] = None
    _milvus_lock = threading.Lock()

    @classmethod
    def get_milvus_client(cls) -> MilvusClient:
        return cls._get_or_create("_milvus_client", cls._milvus_lock, cls._create_milvus_client)

    @classmethod
    def _create_milvus_client(cls) -> MilvusClient:
        try:
            milvus_uri = cls._require_env("MILVUS_URL")
            user = cls._get_env("MILVUS_USER", "")
            password = cls._get_env("MILVUS_PASSWORD", "")
            kwargs = {
                "uri": milvus_uri,
                # 绕过本地 HTTP 系统代理，避免 gRPC 连接内网/虚拟机 Milvus 时被代理拦截
                "grpc_options": {"grpc.enable_http_proxy": 0},
            }
            if user and password:
                kwargs["token"] = f"{user}:{password}"

            client = MilvusClient(**kwargs)
            logger.info(f"Milvus 客户端初始化成功: {milvus_uri}")
            return client
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"Milvus 客户端初始化失败: {e}")
            raise ConnectionError(f"Milvus 连接失败: {e}") from e

    # ── MongoDB ──
    _mongo_db: Optional[Database] = None
    _mongo_lock = threading.Lock()

    @classmethod
    def get_mongo_db(cls) -> Database:
        return cls._get_or_create("_mongo_db", cls._mongo_lock, cls._create_mongo_db)

    @classmethod
    def _create_mongo_db(cls) -> Database:
        try:
            mongo_url = cls._require_env("MONGO_URL")
            db_name = cls._require_env("MONGO_DB_NAME")
            client = MongoClient(mongo_url, serverSelectionTimeoutMS=5000)
            db = client[db_name]
            logger.info(f"MongoDB 客户端初始化成功 (db={db_name})")
            return db
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"MongoDB 客户端创建失败: {e}")
            raise ConnectionError(f"MongoDB 连接失败: {e}") from e

    # ── PostgreSQL (读写管理引擎：用于导入 Excel/CSV 与元数据维护) ──
    _pg_engine: Optional[Engine] = None
    _pg_lock = threading.Lock()

    @classmethod
    def get_pg_engine(cls) -> Engine:
        return cls._get_or_create("_pg_engine", cls._pg_lock, cls._create_pg_engine)

    @classmethod
    def _create_pg_engine(cls) -> Engine:
        try:
            host = cls._require_env("PG_HOST")
            port = cls._get_env("PG_PORT", "5432")
            db = cls._require_env("PG_DATABASE")
            user = cls._require_env("PG_ADMIN_USER")
            password = quote_plus(cls._require_env("PG_ADMIN_PASSWORD"))

            url = f"postgresql+psycopg://{user}:{password}@{host}:{port}/{db}"
            engine = create_engine(
                url,
                pool_size=5,
                max_overflow=10,
                pool_pre_ping=True,
                future=True,
            )
            logger.info(f"PostgreSQL 读写引擎初始化成功 ({host}:{port}/{db})")
            return engine
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"PostgreSQL 读写引擎初始化失败: {e}")
            raise ConnectionError(f"PostgreSQL 读写连接失败: {e}") from e

    # ── PostgreSQL (只读查询引擎：专供 Text-to-SQL 安全执行) ──
    _pg_ro_engine: Optional[Engine] = None
    _pg_ro_lock = threading.Lock()

    @classmethod
    def get_pg_readonly_engine(cls) -> Engine:
        return cls._get_or_create("_pg_ro_engine", cls._pg_ro_lock, cls._create_pg_readonly_engine)

    @classmethod
    def _create_pg_readonly_engine(cls) -> Engine:
        try:
            host = cls._require_env("PG_HOST")
            port = cls._get_env("PG_PORT", "5432")
            db = cls._require_env("PG_DATABASE")
            user = cls._require_env("PG_READONLY_USER")
            password = quote_plus(cls._require_env("PG_READONLY_PASSWORD"))

            url = f"postgresql+psycopg://{user}:{password}@{host}:{port}/{db}"
            engine = create_engine(
                url,
                pool_size=5,
                max_overflow=10,
                pool_pre_ping=True,
                future=True,
                connect_args={"options": "-c default_transaction_read_only=on -c statement_timeout=5000"},
            )
            logger.info(f"PostgreSQL 只读引擎初始化成功 ({host}:{port}/{db})")
            return engine
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"PostgreSQL 只读引擎初始化失败: {e}")
            raise ConnectionError(f"PostgreSQL 只读连接失败: {e}") from e

    # ── Redis ──
    _redis_client: Optional[redis.Redis] = None
    _redis_lock = threading.Lock()

    @classmethod
    def get_redis_client(cls) -> redis.Redis:
        return cls._get_or_create("_redis_client", cls._redis_lock, cls._create_redis_client)

    @classmethod
    def _create_redis_client(cls) -> redis.Redis:
        try:
            redis_url = cls._require_env("REDIS_URL")
            client = redis.from_url(
                redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            logger.info(f"Redis 客户端初始化成功: {redis_url}")
            return client
        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"Redis 客户端初始化失败: {e}")
            raise ConnectionError(f"Redis 连接失败: {e}") from e
