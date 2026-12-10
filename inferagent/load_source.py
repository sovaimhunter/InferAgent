"""把原文段落和切好的块写进数据库。

原文只导入一次：数据库里已经有段落时直接结束，不重复写。

用法：
    uv run python -m inferagent.load_source
"""

from __future__ import annotations

import psycopg

from inferagent.blocks import make_blocks
from inferagent.db import connect
from inferagent.settings import get_settings
from inferagent.source import check_chapter_numbers, read_paragraphs


def load_source(conn: psycopg.Connection, novel_path) -> str:
    existing = conn.execute("SELECT count(*) FROM paragraphs").fetchone()
    if existing and existing[0] > 0:
        return f"已经导入过（{existing[0]} 段），跳过"

    paragraphs = read_paragraphs(novel_path)
    check_chapter_numbers(paragraphs)
    blocks = make_blocks(paragraphs)

    with conn.cursor() as cur:
        with cur.copy("COPY paragraphs (pid, chapter, chapter_no, idx, text) FROM STDIN") as copy:
            for p in paragraphs:
                copy.write_row((p.pid, p.chapter, p.chapter_no, p.index, p.text))
        with cur.copy("COPY blocks (block_no, first_pid, last_pid, chars) FROM STDIN") as copy:
            for b in blocks:
                copy.write_row((b.no, b.first_pid, b.last_pid, b.chars))
    conn.commit()
    return f"导入 {len(paragraphs)} 段、{len(blocks)} 块"


if __name__ == "__main__":
    with connect() as conn:
        print(load_source(conn, get_settings().novel_path))
