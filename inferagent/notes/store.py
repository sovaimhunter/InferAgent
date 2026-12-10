"""把一块笔记写进数据库。同一块重跑时先删掉旧笔记，再写新的。

同一个事务里顺带写好每条笔记关联哪些人（note_persons，见 persons.py）。
"""

from __future__ import annotations

import psycopg
from psycopg.types.json import Jsonb

from inferagent.notes.persons import link_block
from inferagent.notes.schema import BlockNotes


def save_notes(
    conn: psycopg.Connection, block_no: int, notes: BlockNotes, problems: list[str]
) -> None:
    status = "ok" if not problems else "needs_review"
    with conn.transaction():
        conn.execute("DELETE FROM block_notes WHERE block_no = %s", (block_no,))  # 条目级联删除
        conn.execute(
            "INSERT INTO block_notes (block_no, summary, status, problems) VALUES (%s, %s, %s, %s)",
            (block_no, Jsonb([s.model_dump() for s in notes.summary]), status, Jsonb(problems)),
        )
        for ordinal, item in enumerate(notes.items, start=1):
            conn.execute(
                """
                INSERT INTO note_items (block_no, ordinal, kind, content, speaker_type,
                                        speaker_name, mentions, pids,
                                        state_person, state_attribute, state_value)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    block_no,
                    ordinal,
                    item.kind,
                    item.content,
                    item.speaker_type,
                    item.speaker_name,
                    Jsonb([m.model_dump() for m in item.mentions]),
                    item.pids,
                    item.state.person if item.state else None,
                    item.state.attribute if item.state else None,
                    item.state.value if item.state else None,
                ),
            )
        link_block(conn, block_no)  # 同一个事务：笔记和人物对应一起写进去
