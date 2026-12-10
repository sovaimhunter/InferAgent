"""数据库连接与迁移。

迁移：按编号顺序执行 migrations/ 下的 SQL 文件，执行过的记录在 schema_migrations 表里，
不会重复执行。表结构要改时新增一个文件，不改已经执行过的文件。

用法：
    uv run python -m inferagent.db      执行还没执行过的迁移
"""

from __future__ import annotations

import psycopg

from inferagent.settings import PROJECT_ROOT, get_settings

MIGRATIONS_DIR = PROJECT_ROOT / "migrations"


def connect(conninfo: str | None = None) -> psycopg.Connection:
    return psycopg.connect(conninfo or get_settings().postgres_conninfo())


def migrate(conninfo: str | None = None) -> list[str]:
    """执行还没执行过的迁移，返回这次执行的文件名。"""
    applied: list[str] = []
    with connect(conninfo) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name text PRIMARY KEY)")
        done = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            if path.name in done:
                continue
            conn.execute(path.read_text(encoding="utf-8"))  # type: ignore[arg-type]  # 文件内容，不是用户输入
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
            applied.append(path.name)
    return applied


if __name__ == "__main__":
    applied = migrate()
    print("已执行：" + "、".join(applied) if applied else "没有需要执行的迁移")
