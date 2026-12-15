"""新章进来后，道论、玄理里哪些词条该重写。

判断办法和列传、势力志一样（见 inferagent/pipeline/derived.py）：稿子记着写的时候读到第几块
（upto_block）和写成的时间（created_at），之后出现的笔记——块号更大，或旧块的笔记重写过——
如果提到这个词条的名字或别名，就算「有新材料」。

和列传不同的是，「太虚」「神妙」「果位」这种词几乎每章都会顺嘴提到，一提就重写会让每次更新
都把大半个道论重写一遍。所以这里只数讲设定的笔记（道论说法、世界设定），攒够 AT_LEAST 条
才重写；没攒够的留到下次，新笔记不会丢，下次接着数。

用法（在项目根目录运行，只看不写）：
    uv run python -m inferagent.write.stale
"""

from __future__ import annotations

import psycopg

from inferagent.db import connect

KINDS = ["道论说法", "世界设定"]  # 只数这两类笔记
AT_LEAST = 3  # 攒够几条新笔记才重写


def stale(
    conn: psycopg.Connection, kind: str, names: dict[str, list[str]], at_least: int = AT_LEAST
) -> dict[str, int]:
    """kind：writeups.kind（dao / xuanli）；names：词条名 → 名字和别名。
    返回 {词条名: 成稿后新出现的相关笔记条数}，只列够数的。
    还没写过的词条不算（那是 --all 的事）。"""
    rows = conn.execute(
        "SELECT name, upto_block, created_at FROM writeups WHERE kind = %s ORDER BY name", (kind,)
    ).fetchall()
    found: dict[str, int] = {}
    for name, upto, written_at in rows:
        words = [w for w in names.get(name, []) if w]
        if not words:  # 名单里已经没有这一条：不动它
            continue
        count = conn.execute(
            """
            SELECT count(*)
              FROM note_items i
              JOIN block_notes b ON b.block_no = i.block_no
             WHERE i.kind = ANY(%s)
               AND i.content LIKE ANY(%s)
               AND (i.block_no > %s OR b.created_at > %s)
            """,
            (KINDS, [f"%{w}%" for w in words], upto, written_at),
        ).fetchone()
        if count and count[0] >= at_least:
            found[name] = count[0]
    return found


def dao_names(conn: psycopg.Connection) -> dict[str, list[str]]:
    """道统树上的道统和德（curated）：名字和别名。"""
    rows = conn.execute(
        "SELECT name, aliases FROM headwords WHERE curated AND type IN ('道统', '德')"
    ).fetchall()
    return {r[0]: [r[0], *(r[1] or [])] for r in rows}


def xuanli_names() -> dict[str, list[str]]:
    from inferagent.write.xuanli import TERMS  # 避免和 xuanli 互相导入

    return {t.name: [t.name, *t.aliases] for t in TERMS}


def stale_dao(conn: psycopg.Connection, at_least: int = AT_LEAST) -> dict[str, int]:
    return stale(conn, "dao", dao_names(conn), at_least)


def stale_xuanli(conn: psycopg.Connection, at_least: int = AT_LEAST) -> dict[str, int]:
    return stale(conn, "xuanli", xuanli_names(), at_least)


def main() -> None:
    with connect() as conn:
        for title, found in (("道论", stale_dao(conn)), ("玄理", stale_xuanli(conn))):
            if found:
                which = "、".join(f"{n}（{c}）" for n, c in found.items())
                print(f"{title}该重写 {len(found)} 条：{which}")
            else:
                print(f"{title}：没有攒够新材料的词条")


if __name__ == "__main__":
    main()
