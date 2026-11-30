#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Financial RAG 全基础设施连通性自检脚本。

迁移并升级自 knowledge/test/day01/02_test_connections.py。
检测范围：
1. Milvus v2.5+（含服务端版本检查）
2. MongoDB（验证 fin_rag 库可达）
3. MinIO（验证连接与桶列表）
4. PostgreSQL 读写账号（验证 fin_meta / fin_data Schema 初始化结果）
5. PostgreSQL 只读账号（验证只读权限与防写删改保护生效）
6. Redis（验证 Ping 连通性）
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import text

# 允许直接以脚本方式运行：python financial_rag/tests/test_connections.py
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 优先加载 financial_rag/.env
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(dotenv_path=ENV_PATH if ENV_PATH.exists() else None)

from financial_rag.utils.client.storage_clients import StorageClients  # noqa: E402


def test_milvus() -> bool:
    print("1. 测试 Milvus 连接...")
    try:
        client = StorageClients.get_milvus_client()
        version = client.get_server_version()
        print(f"   ✓ Milvus 连接成功，版本: {version}")
        return True
    except Exception as e:
        print(f"   ✗ Milvus 连接失败: {e}")
        return False


def test_mongodb() -> bool:
    print("2. 测试 MongoDB 连接...")
    try:
        db = StorageClients.get_mongo_db()
        db.client.admin.command("ping")
        print(f"   ✓ MongoDB 连接成功，目标库: {db.name}")
        return True
    except Exception as e:
        print(f"   ✗ MongoDB 连接失败: {e}")
        return False


def test_minio() -> bool:
    print("3. 测试 MinIO 连接...")
    try:
        client = StorageClients.get_minio_client()
        buckets = [b.name for b in client.list_buckets()]
        print(f"   ✓ MinIO 连接成功，当前存储桶: {buckets}")
        return True
    except Exception as e:
        print(f"   ✗ MinIO 连接失败: {e}")
        return False


def test_postgres_admin() -> bool:
    print("4. 测试 PostgreSQL 读写账号及 Schema 初始化...")
    try:
        engine = StorageClients.get_pg_engine()
        with engine.connect() as conn:
            version = conn.execute(text("SELECT version()")).scalar()
            schemas = [
                row[0]
                for row in conn.execute(
                    text(
                        "SELECT schema_name FROM information_schema.schemata "
                        "WHERE schema_name IN ('fin_meta', 'fin_data')"
                    )
                )
            ]
        print(f"   ✓ PostgreSQL 读写连接成功，已就绪 Schema: {schemas}")
        print(f"     版本: {str(version)[:60]}...")
        return "fin_meta" in schemas and "fin_data" in schemas
    except Exception as e:
        print(f"   ✗ PostgreSQL 读写连接失败: {e}")
        return False


def test_postgres_readonly() -> bool:
    print("5. 测试 PostgreSQL 只读账号安全隔离...")
    try:
        engine = StorageClients.get_pg_readonly_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT COUNT(*) FROM fin_meta.doc_registry")).scalar()
            try:
                conn.execute(text("CREATE TABLE fin_data._should_fail (id int)"))
                print("   ✗ 安全警告：只读账号竟然执行了建表操作，请检查 init.sql 权限！")
                return False
            except Exception:
                conn.rollback()
        print("   ✓ PostgreSQL 只读账号查询正常，且写操作已被数据库层安全拦截")
        return True
    except Exception as e:
        print(f"   ✗ PostgreSQL 只读连接失败: {e}")
        return False


def test_redis() -> bool:
    print("6. 测试 Redis 连接...")
    try:
        client = StorageClients.get_redis_client()
        pong = client.ping()
        print(f"   ✓ Redis 连接成功 (PING -> {pong})")
        return bool(pong)
    except Exception as e:
        print(f"   ✗ Redis 连接失败: {e}")
        return False


def main() -> bool:
    print("=" * 60)
    print("Financial RAG - 基础设施连通性测试")
    print("=" * 60)

    checks = {
        "Milvus": test_milvus(),
        "MongoDB": test_mongodb(),
        "MinIO": test_minio(),
        "PostgreSQL(读写)": test_postgres_admin(),
        "PostgreSQL(只读)": test_postgres_readonly(),
        "Redis": test_redis(),
    }

    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    all_passed = True
    for name, ok in checks.items():
        print(f"  {'✓' if ok else '✗'} {name}: {'通过' if ok else '失败'}")
        if not ok:
            all_passed = False
    print("=" * 60)
    return all_passed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
