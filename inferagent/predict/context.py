"""Build cutoff-aware dossiers for characters named in a question."""

from __future__ import annotations

from dataclasses import dataclass, field

import psycopg
from pymilvus import MilvusClient

from inferagent.notes.persons import find_names, known_names
from inferagent.settings import get_settings
from inferagent.vectors import collection_name, search

DOSSIER_PERSONS = 3  # 问题里最多给几个人做专题卡
DOSSIER_ALL = 60  # 相关笔记不超过这么多条，就全部列出
DOSSIER_PROFILE = 15  # 笔记太多时，人物档案最多列几条（最早的几条）
DOSSIER_RELEVANT = 40  # 笔记太多时，按问题挑出最相关的几条


@dataclass
class Dossier:
    text: str = ""  # 给模型看的专题卡（可能有好几个人）
    note_ids: list[int] = field(default_factory=list)  # 卡里出现的笔记编号，可以当依据


def _cutoff_block(conn: psycopg.Connection, cutoff: int) -> int:
    """截断所在的块：known_names 按块算，用它之前那一块为止的已知人名。"""
    (block_no,) = conn.execute(
        "SELECT coalesce(min(block_no), (SELECT max(block_no) + 1 FROM blocks))"
        " FROM blocks WHERE last_pid >= %s",
        (cutoff,),
    ).fetchone() or (1,)
    return block_no


def persons_in_question(conn: psycopg.Connection, cutoff: int, question: str) -> list[str]:
    """问题里提到的已知人物（只认本名），按出现次数从多到少，最多 DOSSIER_PERSONS 个。"""
    names = known_names(conn, _cutoff_block(conn, cutoff) - 1)
    counts = find_names(question, names)
    return [n for n, _ in sorted(counts.items(), key=lambda kv: -kv[1])][:DOSSIER_PERSONS]


def _notes_of(conn: psycopg.Connection, person: str, cutoff: int) -> list[tuple]:
    """这个人截断以前的全部相关笔记：(id, 章节, 类型, 内容, 状态属性, 状态值)，按先后排好。"""
    return conn.execute(
        """
        SELECT i.id, c.chapter, i.kind, i.content, i.state_attribute, i.state_value
          FROM note_persons p
          JOIN note_items i ON i.id = p.note_id
          JOIN paragraphs c ON c.pid = i.pids[1]
         WHERE p.person = %s
           AND (SELECT max(x) FROM unnest(i.pids) x) < %s
         ORDER BY i.block_no, i.ordinal
        """,
        (person, cutoff),
    ).fetchall()


def _line(row: tuple) -> str:
    note_id, chapter, kind, content, _, _ = row
    return f"[笔记#{note_id} | {chapter}] {kind}：{content}"


def _relevant(mc: MilvusClient, question: str, ids: list[int], cutoff: int) -> set[int]:
    model = get_settings().embedding_model
    hits = search(
        mc,
        collection_name("notes", model),
        model,
        question,
        before_pid=cutoff,
        limit=DOSSIER_RELEVANT,
        only_ids=ids,
    )
    return {h.id for h in hits}


def person_dossier(
    conn: psycopg.Connection, mc: MilvusClient, person: str, cutoff: int, question: str
) -> tuple[list[str], list[int]]:
    """一个人的专题卡。返回 (各行, 用到的笔记编号)。"""
    rows = _notes_of(conn, person, cutoff)
    if not rows:
        return [], []
    if len(rows) <= DOSSIER_ALL:
        shown = rows
        head = f"【{person}】相关笔记共 {len(rows)} 条，全部按先后列出："
    else:
        latest = {r[4]: r[0] for r in rows if r[4]}  # 每项状态最后一条
        profile = [r[0] for r in rows if r[2] == "人物档案"][:DOSSIER_PROFILE]
        relevant = _relevant(mc, question, [r[0] for r in rows], cutoff)
        keep = set(latest.values()) | set(profile) | relevant
        shown = [r for r in rows if r[0] in keep]
        head = (
            f"【{person}】相关笔记共 {len(rows)} 条，太多了，只列出人物档案、各项最新状态和"
            f"与问题最相关的，共 {len(shown)} 条（其余的用 search_notes 查）："
        )
    return [head, *map(_line, shown)], [r[0] for r in shown]


def dossiers(conn: psycopg.Connection, mc: MilvusClient, cutoff: int, question: str) -> Dossier:
    result = Dossier()
    lines: list[str] = []
    for person in persons_in_question(conn, cutoff, question):
        card, ids = person_dossier(conn, mc, person, cutoff, question)
        lines += [*card, ""]
        result.note_ids += ids
    result.text = "\n".join(lines).strip()
    return result
