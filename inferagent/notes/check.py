"""核对一块笔记，纯代码，不用模型。返回问题列表，空列表表示合格。

检查的内容：
- 概述的每句话、每个条目都至少引了一个段落，而且引的段落都在本块范围内
  （本块笔记只记本块原文写了什么，引用前文段落说明把查到的东西当成了本块的事实）
- 对话、心理要写明是谁说的、谁想的
- 判断出人物身份时必须写依据，而且依据只能是编号：本块的段落号，或者这一块里看到过的
  段落号、笔记编号（前文材料和查阅工具返回过的）。编号由代码核对，模型不能凭空编一个
- 一条一句话：超过 MAX_CONTENT 字算太长
- 状态：往事历史类不能记状态（回忆里的旧状态不是现在的状态）
"""

from __future__ import annotations

from collections.abc import Collection

from inferagent.notes.schema import BlockNotes

MAX_CONTENT = 80  # 一条笔记最多多少字；prompt 里要求 40 字左右，这里留出余量


def tidy_notes(notes: BlockNotes) -> BlockNotes:
    """不需要退回给模型的小问题，直接由代码修正：没判断出是谁的称呼，清空它的依据。"""
    for item in notes.items:
        for m in item.mentions:
            if m.identity is None:
                m.basis_pids, m.basis_note_ids = [], []
    return notes


def _bad_pids(pids: list[int], first_pid: int, last_pid: int) -> list[int]:
    return [p for p in pids if not first_pid <= p <= last_pid]


def check_notes(
    notes: BlockNotes,
    first_pid: int,
    last_pid: int,
    seen_pids: Collection[int] = (),
    seen_note_ids: Collection[int] = (),
) -> list[str]:
    """seen_pids / seen_note_ids：这一块里看到过的前文段落号和笔记编号。"""
    problems: list[str] = []

    if not notes.summary:
        problems.append("概述是空的")
    for n, sentence in enumerate(notes.summary, start=1):
        if not sentence.pids:
            problems.append(f"概述第 {n} 句没有引用段落")
        elif bad := _bad_pids(sentence.pids, first_pid, last_pid):
            problems.append(f"概述第 {n} 句引用了本块之外的段落 {bad}")

    for n, item in enumerate(notes.items, start=1):
        where = f"第 {n} 条（{item.kind}：{item.content[:20]}）"
        if not item.pids:
            problems.append(f"{where}没有引用段落")
        elif bad := _bad_pids(item.pids, first_pid, last_pid):
            problems.append(f"{where}引用了本块之外的段落 {bad}")
        if len(item.content) > MAX_CONTENT:
            problems.append(f"{where}有 {len(item.content)} 字，太长了，改成一句话")
        if item.speaker_type != "旁白" and not item.speaker_name:
            problems.append(f"{where}是{item.speaker_type}，但没写是谁")
        for m in item.mentions:
            if m.identity and not (m.basis_pids or m.basis_note_ids):
                problems.append(f"{where}把「{m.surface}」判断为{m.identity}，但没写依据")
            unseen = [
                p for p in m.basis_pids if not first_pid <= p <= last_pid and p not in seen_pids
            ]
            if unseen:
                problems.append(f"{where}的依据引用了没看到过的段落 {unseen}")
            unseen_notes = [n for n in m.basis_note_ids if n not in seen_note_ids]
            if unseen_notes:
                problems.append(f"{where}的依据引用了没看到过的笔记 {unseen_notes}")
        if item.kind == "往事历史" and item.state is not None:
            problems.append(f"{where}是往事历史，不能记状态（回忆里的旧状态不是现在的状态）")

    return problems
