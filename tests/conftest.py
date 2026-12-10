"""数据库测试的公共夹具：每个测试会话新建一个干净的测试库 inferagent_test，执行全部迁移。

PostgreSQL 没启动时，依赖数据库的测试全部跳过。
"""

from __future__ import annotations

import psycopg
import pytest
from psycopg import sql

from inferagent.db import migrate
from inferagent.settings import get_settings

TEST_DB = "inferagent_test"


@pytest.fixture(scope="session")
def test_conninfo() -> str:
    settings = get_settings()
    try:
        admin = psycopg.connect(settings.postgres_conninfo(), autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("PostgreSQL 未启动")
    with admin:
        admin.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(TEST_DB))
        )
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(TEST_DB)))
    conninfo = settings.postgres_conninfo(TEST_DB)
    migrate(conninfo)
    return conninfo
