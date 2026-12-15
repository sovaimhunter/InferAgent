"""新笔记写完后，找出真正需要重写的展示稿。

展示稿自己带 ``upto_block`` 和 ``created_at``，所以不需要额外维护一份总进度：

- 新块编号超过稿件的 ``upto_block``，说明稿件没看过这些笔记；
- 旧块的笔记后来被重写，``block_notes.created_at`` 会晚于稿件，也要重写；
- 重写成功后稿件整行覆盖，两个条件自然消失；失败则保留旧值，下次仍会入队。

这里只更新已经存在的列传和势力志。新人物、新势力是否值得单独建词条仍由各自的批量
建稿流程决定，避免新章里随口出现一个名字就自动花钱写整篇。
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg

from inferagent.write.faction import FACTIONS
from inferagent.write.titles import person_of


@dataclass(frozen=True)
class DerivedPlan:
    people: list[str]
    factions: list[str]


def affected_people(conn: psycopg.Connection) -> list[str]:
    """已有列传中，在成稿后出现了新关联笔记的人。返回人物本名，不返回列传题名。"""
    affected: list[str] = []
    rows = conn.execute(
        "SELECT name, upto_block, created_at FROM writeups WHERE kind = 'person' ORDER BY name"
    ).fetchall()
    for title, upto, written_at in rows:
        person = person_of(title)
        changed = conn.execute(
            """
            SELECT EXISTS (
              SELECT 1
                FROM note_persons p
                JOIN note_items i ON i.id = p.note_id
                JOIN block_notes b ON b.block_no = i.block_no
               WHERE p.person = %s
                 AND (i.block_no > %s OR b.created_at > %s)
            )
            """,
            (person, upto, written_at),
        ).fetchone()
        if changed and changed[0]:
            affected.append(person)
    return affected


def affected_factions(conn: psycopg.Connection) -> list[str]:
    """已有势力志中，在成稿后又被新笔记提到的势力。"""
    affected: list[str] = []
    rows = conn.execute(
        "SELECT name, upto_block, created_at FROM writeups WHERE kind = 'faction' ORDER BY name"
    ).fetchall()
    for name, upto, written_at in rows:
        aliases = FACTIONS.get(name, ("组织", [name]))[1]
        changed = conn.execute(
            """
            SELECT EXISTS (
              SELECT 1
                FROM note_items i
                JOIN block_notes b ON b.block_no = i.block_no
               WHERE i.content LIKE ANY(%s)
                 AND (i.block_no > %s OR b.created_at > %s)
            )
            """,
            ([f"%{alias}%" for alias in aliases], upto, written_at),
        ).fetchone()
        if changed and changed[0]:
            affected.append(name)
    return affected


def plan(conn: psycopg.Connection) -> DerivedPlan:
    return DerivedPlan(people=affected_people(conn), factions=affected_factions(conn))
