"""新章增量更新：只挑真正被新笔记影响的已有展示稿。"""

from __future__ import annotations

from datetime import UTC, datetime

import psycopg
import pytest
from psycopg.types.json import Jsonb

from inferagent.write.faction import FACTIONS
from inferagent.write.titles import TITLES

from inferagent.pipeline.derived import affected_factions, affected_people, plan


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
        yield conn
        conn.rollback()


def note(conn, block: int, content: str, person: str | None = None) -> None:
    pid = 101 if block == 1 else 201
    note_id = conn.execute(
        """
        INSERT INTO note_items
          (block_no, ordinal, kind, content, speaker_type, speaker_name, mentions, pids,
           state_person, state_attribute, state_value)
        VALUES (%s, 1, '情节事件', %s, '旁白', NULL, '[]', %s, NULL, NULL, NULL)
        RETURNING id
        """,
        (block, content, [pid]),
    ).fetchone()[0]
    if person:
        conn.execute(
            "INSERT INTO note_persons (note_id, person) VALUES (%s, %s)", (note_id, person)
        )


def writeup(conn, kind: str, name: str, upto: int = 1, year: int = 2026) -> None:
    conn.execute(
        """
        INSERT INTO writeups (kind, name, content, upto_block, model, created_at)
        VALUES (%s, %s, %s, %s, 'm', %s)
        """,
        (kind, name, Jsonb({}), upto, datetime(year, 1, 1, tzinfo=UTC)),
    )


def test_only_existing_writeups_touched_by_new_notes_are_selected(conn) -> None:
    writeup(conn, "person", "陈远")
    writeup(conn, "person", "林舟")
    writeup(conn, "faction", "北岸商会")
    writeup(conn, "faction", "南岸商会")
    note(conn, 2, "陈远与北岸商会议事", "陈远")

    pending = plan(conn)
    assert pending.people == ["陈远"]
    assert pending.factions == ["北岸商会"]


def test_person_title_is_mapped_back_to_source_name(conn, monkeypatch) -> None:
    monkeypatch.setitem(TITLES, "林舟", "巡检员林舟")
    writeup(conn, "person", "巡检员林舟")
    note(conn, 2, "巡检员林舟的旧事", "林舟")
    assert affected_people(conn) == ["林舟"]


def test_faction_alias_in_new_note_triggers_update(conn, monkeypatch) -> None:
    monkeypatch.setitem(FACTIONS, "北岸商会", ("组织", ["北岸商会", "港商会"]))
    writeup(conn, "faction", "北岸商会")
    note(conn, 2, "港商会召开会议")
    assert affected_factions(conn) == ["北岸商会"]


def test_successful_rewrite_clears_pending_state(conn) -> None:
    writeup(conn, "person", "陈远", upto=2, year=2027)
    writeup(conn, "faction", "北岸商会", upto=2, year=2027)
    note(conn, 2, "陈远与北岸商会议事", "陈远")
    assert plan(conn).people == []
    assert plan(conn).factions == []


def test_rewritten_old_block_is_detected_by_timestamp(conn) -> None:
    writeup(conn, "person", "陈远", upto=2, year=2025)
    writeup(conn, "faction", "北岸商会", upto=2, year=2025)
    note(conn, 1, "陈远提到北岸商会", "陈远")
    conn.execute("UPDATE block_notes SET created_at = '2026-01-02' WHERE block_no = 1")
    pending = plan(conn)
    assert pending.people == ["陈远"]
    assert pending.factions == ["北岸商会"]
