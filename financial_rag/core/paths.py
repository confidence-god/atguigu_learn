"""项目路径统一管理模块（迁移自 knowledge/core/paths.py）。"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_BASE_DIR = PROJECT_ROOT / "temp_data"
FRONT_PAGE_DIR = PROJECT_ROOT / "front"


def get_project_root() -> str:
    return str(PROJECT_ROOT)


def get_local_base_dir() -> str:
    os.makedirs(LOCAL_BASE_DIR, exist_ok=True)
    return str(LOCAL_BASE_DIR)


def get_front_page_dir() -> str:
    return str(FRONT_PAGE_DIR)
