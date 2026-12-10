"""把对比结果写进数据库：追加新段落、原地更新改了字的段落、更新小标题。全部在一个事务里，出错整批回滚。"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg

from inferagent.blocks import Block, make_blocks
from inferagent.pipeline.diff import SourceDiff, Stored
from inferagent.source import Paragraph


@dataclass
class Applied:
    new_range: tuple[int, int] | None  # 新段落的 (first_pid, last_pid)；没有新段落为 None
    changed_blocks: list[int]  # 有段落改了字的块（已标 source_changed）


def load_stored(conn: psycopg.Connection) -> list[Stored]:
    rows = conn.execute("SELECT pid, chapter, text, subtitle FROM paragraphs ORDER BY pid")
    return [Stored(*row) for row in rows]


def apply_diff(conn: psycopg.Connection, diff: SourceDiff) -> Applied:
    """2 级改动（段落号会错位）不能写，直接报错；调用方应该先看 diff.level。"""
    if diff.level == 2:
        raise ValueError("段数或章节顺序变了，段落号会错位，不能自动写入：\n" + diff.text())

    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE paragraphs SET text = %s WHERE pid = %s",
                [(new, pid) for pid, _, new in diff.edited],
            )
            cur.executemany(
                "UPDATE paragraphs SET subtitle = %s WHERE chapter = %s",
                [(new, chapter) for chapter, _, new in diff.retitled],
            )
        changed = [
            row[0]
            for row in conn.execute(
                "UPDATE blocks SET source_changed = true WHERE EXISTS"
                " (SELECT 1 FROM unnest(%s::int[]) AS p WHERE p BETWEEN first_pid AND last_pid)"
                " RETURNING block_no",
                ([pid for pid, _, _ in diff.edited],),
            )
        ]
        with (
            conn.cursor() as cur,
            cur.copy(
                "COPY paragraphs (pid, chapter, chapter_no, idx, text, subtitle) FROM STDIN"
            ) as copy,
        ):
            for p in diff.new:
                copy.write_row((p.pid, p.chapter, p.chapter_no, p.index, p.text, p.subtitle))

    new_range = (diff.new[0].pid, diff.new[-1].pid) if diff.new else None
    return Applied(new_range=new_range, changed_blocks=sorted(changed))


def cut_new_blocks(conn: psycopg.Connection) -> list[Block]:
    """把还没被任何块覆盖的段落切成新块，块号接着往后编，写进 blocks 表。

    已有的块一律不动（可能已经写过笔记）。按数据库算：上次切到一半断了，这次接着切。
    新内容不到半块时单独成一个小块。
    """
    row = conn.execute("SELECT coalesce(max(last_pid), 0), coalesce(max(block_no), 0) FROM blocks")
    last_pid, last_no = row.fetchone() or (0, 0)
    paragraphs = [
        Paragraph(*row)
        for row in conn.execute(
            "SELECT pid, chapter, chapter_no, idx, text, subtitle FROM paragraphs"
            " WHERE pid > %s ORDER BY pid",
            (last_pid,),
        )
    ]
    blocks = make_blocks(paragraphs, first_no=last_no + 1) if paragraphs else []
    with conn.transaction(), conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO blocks (block_no, first_pid, last_pid, chars) VALUES (%s, %s, %s, %s)",
            [(b.no, b.first_pid, b.last_pid, b.chars) for b in blocks],
        )
    return blocks
