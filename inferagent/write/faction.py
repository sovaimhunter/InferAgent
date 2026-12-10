"""撰写 Agent（势力志）：把提到某个势力的笔记交给模型，写成一篇带出处的势力志，存进 writeups 表。

    取材料（笔记正文里出现这个势力任一名字的，按书中先后）→ 模型提交 submit_faction
    → 模型可以再查笔记补材料（见 inferagent/write/agent.py）
    → 代码检查（条数、每句有依据、编号都在材料里、叙述中立）→ 不合格交回重写

和人物介绍的区别在取材料：人物有现成的「哪条笔记关联谁」（note_persons），势力没有，
只能按名字在笔记正文里找，所以每个势力要列出它在书里的几种叫法（FACTIONS）。
材料太多时，先保留设定、往事、地点这几类，情节事件均匀抽一部分。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.faction 示例组织
    uv run python -m inferagent.write.faction 示例组织一 示例组织二
"""

from __future__ import annotations

import argparse
from functools import partial

import psycopg
from psycopg.types.json import Jsonb

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE
from inferagent.prompts import render
from inferagent.settings import get_settings
from inferagent.write.agent import notes_tool, paragraph_texts, text_tools
from inferagent.write.graph import write_until_valid
from inferagent.write.schema import Faction, check_faction
from inferagent.write.style import choose_style, mark_style

# 势力 → (类型, 书里的几种叫法)。类型决定「传承」「主事」这几栏怎么写。
FACTIONS: dict[str, tuple[str, list[str]]] = {}
MAX_NOTES = 900  # 一次给模型的笔记上限（约 6 万字）
KEEP_FIRST = ("世界设定", "往事历史", "重要地点", "人物档案", "法宝功法", "道论说法")


def material(
    conn: psycopg.Connection, aliases: list[str]
) -> tuple[str, dict[int, str], dict[int, int]]:
    """提到任一叫法的笔记，一条一行：#编号 第几章｜类别｜谁说的｜内容。
    返回 (文字, 编号 → 旁白/对话/心理, 编号 → 章)。"""
    rows = conn.execute(
        """
        SELECT i.id, (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1]),
               i.kind, i.speaker_type, i.speaker_name, i.content
          FROM note_items i
         WHERE i.content LIKE ANY(%s)
         ORDER BY i.block_no, i.ordinal
        """,
        ([f"%{a}%" for a in aliases],),
    ).fetchall()
    if len(rows) > MAX_NOTES:
        first = [r for r in rows if r[2] in KEEP_FIRST][:MAX_NOTES]
        rest = [r for r in rows if r[2] not in KEEP_FIRST]
        room = MAX_NOTES - len(first)
        picked = {r[0] for r in first}
        if room > 0 and rest:
            step = len(rest) / room
            picked |= {rest[int(k * step)][0] for k in range(min(room, len(rest)))}
        rows = [r for r in rows if r[0] in picked]
    lines = []
    for note_id, chapter, kind, speaker_type, speaker_name, content in rows:
        who = (
            "旁白"
            if speaker_type == "旁白"
            else f"{speaker_name or '某人'}{'说' if speaker_type == '对话' else '心想'}"
        )
        lines.append(f"#{note_id} 第{chapter}章｜{kind}｜{who}｜{content}")
    return "\n".join(lines), {r[0]: r[3] for r in rows}, {r[0]: r[1] for r in rows}


def write_faction(
    conn: psycopg.Connection, name: str, model: str | None = None
) -> tuple[Faction, dict[int, int]]:
    kind, aliases = FACTIONS.get(name, ("组织", [name]))
    text, ids, chapters = material(conn, aliases)
    if not ids:
        raise ValueError(f"没有提到「{name}」的笔记")
    print(f"【{name}】材料 {len(ids)} 条", flush=True)
    faction = write_until_valid(
        schema=Faction,
        check=partial(check_faction, style=choose_style("faction")[0]),
        material=ids,
        tools=[notes_tool(conn, ids), *text_tools(conn)],
        originals=paragraph_texts(conn),
        chapters=chapters,
        submit="submit_faction",
        description="提交势力志（完整的一份）。",
        system=render("write/faction_system"),
        task=render(
            "write/faction",
            faction=name,
            kind=kind,
            aliases="、".join(aliases),
            count=len(ids),
            material=text,
        ),
        trace=f"势力志 {name}",
        model=model,
    )
    return faction, chapters


def save(
    conn: psycopg.Connection, name: str, f: Faction, chapters: dict[int, int], model: str
) -> None:
    """存的时候给每个时期补上起止章节（按这一时期引用的笔记算，不让模型填）。"""
    content = f.model_dump()
    content["type"] = FACTIONS.get(name, ("组织", [name]))[0]
    for period in content["periods"]:
        cited = [chapters[i] for s in period["sentences"] for i in s["note_ids"] if chapters.get(i)]
        period["chapters"] = [min(cited), max(cited)] if cited else None
    upto = conn.execute("SELECT max(block_no) FROM block_notes").fetchone()
    conn.execute(
        """
        INSERT INTO writeups (kind, name, content, upto_block, model)
        VALUES ('faction', %s, %s, %s, %s)
        ON CONFLICT (kind, name) DO UPDATE
          SET content = EXCLUDED.content, upto_block = EXCLUDED.upto_block,
              model = EXCLUDED.model, created_at = now()
        """,
        (name, Jsonb(content), upto[0] if upto else 0, model),
    )


def show(name: str, f: Faction) -> None:
    def line(sentences: list) -> str:
        return "".join(f"{s.text}{s.note_ids}" for s in sentences)

    print(f"\n【{name}】{f.epithet}")
    print("概述：" + line(f.summary))
    for p in f.periods:
        print(f"\n〔{p.title}〕" + line(p.sentences))
    for title, part in (("根基", f.base), ("传承", f.legacy), ("门规家训", f.rules)):
        if part:
            print(f"\n{title}：" + line(part))
    if f.leaders:
        print("\n历代主事：" + "；".join(f"{x.name}（{x.role}）" for x in f.leaders))
    if f.relations:
        print("与其他势力：" + "；".join(f"{x.name}（{x.relation}）" for x in f.relations))
    for a in f.appraisals:
        print(f"评价·{a.who}：{a.text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="给势力写势力志，存进 writeups 表")
    parser.add_argument("names", nargs="+", help="势力名")
    parser.add_argument("--model", help="默认用 NOTES_MODEL")
    args = parser.parse_args()
    model = args.model or get_settings().notes_model
    try:
        with connect() as conn:
            for name in args.names:
                faction, chapters = write_faction(conn, name, model)
                save(conn, name, faction, chapters, model)
                mark_style(conn, "faction", name, choose_style("faction")[0])
                conn.commit()
                show(name, faction)
    finally:
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
