"""从数据库读出写一块笔记需要的材料。

给模型看的原文格式：每段前面是全书段落号，章节变化处插一行章节名：
    —— 第2章 ——
    [117] 某人物出现……
模型引用出处时写段落号；给读者看时再换成"第2章第1段"。

前文里出现的段落号、笔记编号也一起交给流程：模型判断称呼时可以拿它们当依据，
代码核对依据时，只认本块段落和这些"看到过的"编号。
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg

from inferagent.notes.persons import find_names, known_names, split_names

PREVIOUS_ITEMS = 5  # 前文带上一块的最后几条笔记
PREVIOUS_PARAGRAPHS = 3  # 前文带上一块的最后几段原文
CARD_PERSONS = 10  # 本块出场人物卡最多几个人（按出场次数取前几个）
CARD_PROFILE = 2  # 每人的档案最多几条（最早的几条，通常交代了他是谁）
CARD_RECENT = 2  # 每人的近况最多几条（最近的几条）
STATE_LABELS = {"修为": "修为", "身份称号": "身份", "生死": "生死", "所在势力": "所在势力"}


@dataclass(frozen=True)
class BlockMaterial:
    block_no: int
    first_pid: int  # 本块第一段；工具只能查这之前的内容
    last_pid: int
    text: str  # 本块原文（带段落号、章节名）
    previous: str  # 前文；第 1 块为空字符串
    previous_pids: list[int]  # 前文里出现的段落号
    previous_note_ids: list[int]  # 前文和人物卡里出现的笔记编号
    cards: str = ""  # 本块出场人物卡；没有出场的已知人物时为空字符串


def block_persons(text: str, names: set[str]) -> list[tuple[str, int]]:
    """本块原文里出现的已知人物，按出现次数从多到少；次数一样时先出场的在前。

    names 只能是本块之前的已知人名（见 known_names）。只认本名，"二哥""家主"这类称呼
    仍然交给模型判断；新出场的人不在 names 里，他的信息本来就在本块原文里。
    """
    counts = find_names(text, names)  # 键按第一次出现的顺序排列
    return sorted(counts.items(), key=lambda kv: -kv[1])  # 排序是稳定的：次数一样保持先后


def persons_in_block(conn: psycopg.Connection, block_no: int, text: str) -> list[tuple[str, int]]:
    """第 block_no 块原文里的出场人物：只用这块之前的笔记里出现过的人名。"""
    return block_persons(text, known_names(conn, block_no - 1))


def format_paragraphs(rows: list[tuple[int, str, str]]) -> str:
    """rows: (pid, chapter, text)。章节变化处插一行章节名。"""
    lines: list[str] = []
    chapter = None
    for pid, ch, text in rows:
        if ch != chapter:
            lines.append(f"—— {ch} ——")
            chapter = ch
        lines.append(f"[{pid}] {text}")
    return "\n".join(lines)


def _paragraphs(conn: psycopg.Connection, first: int, last: int) -> list[tuple[int, str, str]]:
    return conn.execute(
        "SELECT pid, chapter, text FROM paragraphs WHERE pid BETWEEN %s AND %s ORDER BY pid",
        (first, last),
    ).fetchall()


def _previous(
    conn: psycopg.Connection, block_no: int, first_pid: int
) -> tuple[str, list[int], list[int]]:
    """上一块的概述 + 最后几条笔记 + 最后几段原文。上一块还没写笔记时只给原文。

    返回 (前文文字, 出现的段落号, 出现的笔记编号)。
    """
    if block_no == 1:
        return "", [], []
    parts: list[str] = []
    note_ids: list[int] = []

    note = conn.execute(
        "SELECT summary FROM block_notes WHERE block_no = %s", (block_no - 1,)
    ).fetchone()
    if note:
        parts.append("上一块概述：\n" + "\n".join(s["text"] for s in note[0]))
        items = conn.execute(
            "SELECT id, kind, content FROM note_items WHERE block_no = %s"
            " ORDER BY ordinal DESC LIMIT %s",
            (block_no - 1, PREVIOUS_ITEMS),
        ).fetchall()
        if items:
            lines = [f"- [笔记#{i}] {kind}：{content}" for i, kind, content in reversed(items)]
            parts.append("上一块最后几条笔记：\n" + "\n".join(lines))
            note_ids = [i for i, _, _ in items]

    tail = _paragraphs(conn, first_pid - PREVIOUS_PARAGRAPHS, first_pid - 1)
    parts.append("上一块最后几段原文：\n" + format_paragraphs(tail))
    return "\n\n".join(parts), [pid for pid, _, _ in tail], note_ids


def _card(conn: psycopg.Connection, block_no: int, person: str) -> tuple[list[str], list[int]]:
    """一个人的卡片：只用第 block_no 块之前的笔记。返回 (卡片各行, 用到的笔记编号)。"""
    rows = conn.execute(
        """
        SELECT i.id, i.block_no, i.kind, i.content, i.state_person, i.state_attribute,
               i.state_value
          FROM note_persons p JOIN note_items i ON i.id = p.note_id
         WHERE p.person = %s AND i.block_no < %s
         ORDER BY i.block_no, i.ordinal
        """,
        (person, block_no),
    ).fetchall()
    if not rows:
        return [], []

    # 状态：每项取最后一条（往后的会覆盖往前的）；人名要确实是这个人
    states: dict[str, tuple[int, str]] = {}
    for note_id, _, _, _, state_person, attribute, value in rows:
        if attribute and person in split_names(state_person):
            states[attribute] = (note_id, value)
    used = {note_id for note_id, _ in states.values()}
    profile = [r for r in rows if r[2] == "人物档案" and r[0] not in used][:CARD_PROFILE]
    used |= {r[0] for r in profile}
    recent = [r for r in rows if r[0] not in used][-CARD_RECENT:]

    lines = [f"【{person}】首次出场：第 {rows[0][1]} 块"]
    if states:
        parts = [
            f"{STATE_LABELS[a]} {value}（#{note_id}）"
            for a in STATE_LABELS
            if a in states
            for note_id, value in [states[a]]
        ]
        lines.append("  状态：" + "｜".join(parts))
    if profile:
        lines.append("  档案：" + "；".join(f"{r[3]}（#{r[0]}）" for r in profile))
    if recent:
        lines.append("  近况：" + "；".join(f"{r[3]}（#{r[0]}）" for r in recent))
    note_ids = [note_id for note_id, _ in states.values()] + [r[0] for r in profile + recent]
    return lines, note_ids


def cards(conn: psycopg.Connection, block_no: int, text: str) -> tuple[str, list[int]]:
    """本块出场人物卡：本块原文里出现的已知人物（最多 CARD_PERSONS 个），每人一张卡。

    不存储，每块现拼；只用本块之前的笔记，不看后文；不调用模型。
    返回 (卡片文字, 卡片里出现的笔记编号)。
    """
    lines: list[str] = []
    note_ids: list[int] = []
    for person, _ in persons_in_block(conn, block_no, text)[:CARD_PERSONS]:
        card, ids = _card(conn, block_no, person)
        lines += card
        note_ids += ids
    return "\n".join(lines), note_ids


def load_block(conn: psycopg.Connection, block_no: int) -> BlockMaterial:
    row = conn.execute(
        "SELECT first_pid, last_pid FROM blocks WHERE block_no = %s", (block_no,)
    ).fetchone()
    if row is None:
        raise ValueError(f"没有第 {block_no} 块")
    first_pid, last_pid = row
    previous, previous_pids, previous_note_ids = _previous(conn, block_no, first_pid)
    paragraphs = _paragraphs(conn, first_pid, last_pid)
    card_text, card_note_ids = cards(conn, block_no, "\n".join(t for _, _, t in paragraphs))
    return BlockMaterial(
        block_no=block_no,
        first_pid=first_pid,
        last_pid=last_pid,
        text=format_paragraphs(paragraphs),
        previous=previous,
        previous_pids=previous_pids,
        # 卡片里的笔记编号也算"看到过"：模型拿卡片当依据时，依据检查能通过
        previous_note_ids=list(dict.fromkeys(previous_note_ids + card_note_ids)),
        cards=card_text,
    )
