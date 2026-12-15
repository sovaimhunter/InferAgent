"""撰写 Agent（势力志）：把提到某个势力的笔记交给模型，写成一篇带出处的势力志，存进 writeups 表。

    取材料（笔记正文里出现这个势力任一名字的，按书中先后）→ 模型提交 submit_faction
    → 模型可以再查笔记补材料（见 inferagent/write/agent.py）
    → 代码检查（条数、每句有依据、编号都在材料里、叙述中立）→ 不合格交回重写

和人物介绍的区别在取材料：人物有现成的「哪条笔记关联谁」（note_persons），势力没有，
只能按名字在笔记正文里找，所以每个势力要列出它在书里的几种叫法（FACTIONS）。
材料太多时，先保留设定、往事、地点这几类，情节事件均匀抽一部分。

批量写是一条并行的 LangGraph 流水线：

    start ─(Send，每篇一份)→ one × N ─全部做完→ report → END    （外壳见 inferagent/write/batch.py）

同时写好几篇（压力交给 DeepSeek），每篇写完立刻存库、一篇一篇存；查向量库全进程限流。
一篇写不成只记进报告。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.faction 示例组织 萧家        指定几篇（会重写）
    uv run python -m inferagent.write.faction --all              名单里还没写的全部
"""

from __future__ import annotations

from functools import partial

import psycopg
from psycopg.types.json import Jsonb

from inferagent.db import connect
from inferagent.prompts import render
from inferagent.write.agent import notes_tool, paragraph_texts, text_tools
from inferagent.write.batch import STORE, build_batch, run_cli
from inferagent.write.daotong import apply as apply_tree
from inferagent.write.graph import write_until_valid
from inferagent.write.schema import Faction, check_faction
from inferagent.write.style import choose_style, mark_style

# 势力 → (类型, 书里的几种叫法)。类型决定「传承」「主事」这几栏怎么写：
# 家族 / 宗门 / 道统 / 国朝（王朝、国家：传承写国统，主事写历代君主）。
FACTIONS: dict[str, tuple[str, list[str]]] = {}
MAX_NOTES = 900  # 一次给模型的笔记上限（约 6 万字）
KEEP_FIRST = ("世界设定", "往事历史", "重要地点", "人物档案", "法宝功法", "道论说法")


def _spread(rows: list, n: int) -> list:
    """从按书中先后排好的 rows 里均匀取 n 条（不只取前面的）。"""
    if n <= 0:
        return []
    if len(rows) <= n:
        return rows
    step = len(rows) / n
    return [rows[int(k * step)] for k in range(n)]


def material(
    conn: psycopg.Connection, aliases: list[str], first: tuple[str, ...] = KEEP_FIRST
) -> tuple[str, dict[int, str], dict[int, int]]:
    """提到任一叫法的笔记，一条一行：#编号 第几章｜类别｜谁说的｜内容。
    超过 MAX_NOTES 条时，first 这几类先收，其余均匀抽。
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
        kept = _spread([r for r in rows if r[2] in first], MAX_NOTES)
        rest = [r for r in rows if r[2] not in first]
        picked = {r[0] for r in kept} | {r[0] for r in _spread(rest, MAX_NOTES - len(kept))}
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


# ---------------------------------------------------------------------------
# 批量：并行外壳见 inferagent/write/batch.py
# ---------------------------------------------------------------------------


def plan(names: list[str], everything: bool) -> list[str]:
    queue = list(names)
    with connect() as conn:
        apply_tree(conn)  # 手工定的树、别名每次先写进词头表（重跑词头流水线后不会丢）
        conn.commit()
        if everything:
            rows = conn.execute("SELECT name FROM writeups WHERE kind = 'faction'").fetchall()
            written = {r[0] for r in rows}
            queue += [n for n in FACTIONS if n not in written and n not in queue]
    return queue


def work(name: str, model: str) -> str:
    """写一篇、存一篇，返回一句话定位。"""
    with connect() as conn:
        faction, chapters = write_faction(conn, name, model)
        with STORE:
            save(conn, name, faction, chapters, model)
            mark_style(conn, "faction", name, choose_style("faction")[0])
            conn.commit()
    return faction.epithet


# LangGraph Studio 读取的就是这个对象（见 langgraph.json）
graph = build_batch(title="势力志流水线报告", prefix="势力志", plan=plan, work=work)


def main() -> None:
    run_cli(graph, prefix="势力志", description="势力志流水线：挑势力 → 并行写 → 存 → 报告")


if __name__ == "__main__":
    main()
