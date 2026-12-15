"""道论、玄理：成稿后攒够讲设定的新笔记才重写。"""

from __future__ import annotations

from datetime import UTC, datetime

import psycopg
import pytest
from psycopg.types.json import Jsonb

from inferagent.write.stale import stale


@pytest.fixture
def conn(test_conninfo: str):
    with psycopg.connect(test_conninfo) as conn:
        conn.execute(
            """
            INSERT INTO paragraphs (pid, chapter, chapter_no, idx, text) VALUES
              (101, '第1章', 1, 1, '旧'), (201, '第2章', 2, 1, '新');
            INSERT INTO blocks (block_no, first_pid, last_pid, chars) VALUES
              (1, 101, 101, 1), (2, 201, 201, 1);
            INSERT INTO block_notes (block_no, summary, status, problems, created_at) VALUES
              (1, '[]', 'ok', '[]', '2000-01-01'),
              (2, '[]', 'ok', '[]', '2026-01-02');
            """
        )
        for name in ("北岸渡口", "巡检表", "潮汐闸"):
            conn.execute(
                "INSERT INTO writeups (kind, name, content, upto_block, model, created_at)"
                " VALUES ('xuanli', %s, %s, 1, 'm', %s)",
                (name, Jsonb({}), datetime(2026, 1, 1, tzinfo=UTC)),
            )
        yield conn
        conn.rollback()


def note(conn, block: int, kind: str, content: str) -> None:
    conn.execute(
        """
        INSERT INTO note_items
          (block_no, ordinal, kind, content, speaker_type, speaker_name, mentions, pids,
           state_person, state_attribute, state_value)
        VALUES (%s, (SELECT coalesce(max(ordinal), 0) + 1 FROM note_items WHERE block_no = %s),
                %s, %s, '旁白', NULL, '[]', %s, NULL, NULL, NULL)
        """,
        (block, block, kind, content, [101 if block == 1 else 201]),
    )


def test_counts_only_new_setting_notes_and_needs_enough(conn) -> None:
    for _ in range(3):
        note(conn, 2, "道论说法", "北岸渡口之中不可久留")  # 新块、讲设定：算
    note(conn, 2, "情节事件", "他到达北岸渡口")  # 情节顺嘴一提：不算
    note(conn, 1, "道论说法", "北岸渡口设两座栈桥")  # 旧块、成稿时已看过：不算
    for _ in range(2):
        note(conn, 2, "世界设定", "巡检表需按时补齐")  # 只有两条：不够
    names = {"北岸渡口": ["北岸渡口"], "巡检表": ["巡检表"], "潮汐闸": ["潮汐闸"], "没写过": ["北岸渡口"]}
    assert stale(conn, "xuanli", names) == {"北岸渡口": 3}
    assert stale(conn, "xuanli", names, at_least=2) == {"北岸渡口": 3, "巡检表": 2}


def test_aliases_count_and_unlisted_entries_are_left_alone(conn) -> None:
    for _ in range(3):
        note(conn, 2, "世界设定", "水闸许可之人须得港务签字")
    assert stale(conn, "xuanli", {"潮汐闸": ["潮汐闸", "水闸许可"]}) == {"潮汐闸": 3}
    assert stale(conn, "xuanli", {}) == {}  # 名单里没有的稿子不动
