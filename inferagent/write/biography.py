"""撰写 Agent（人物介绍）：把一个人的全部笔记交给模型，写成几段带出处的人物介绍，存进 writeups 表。

    取材料（这个人的全部笔记，按书中先后）→ 模型可以再查笔记补材料 → 模型提交 submit_biography
    → 代码检查（条数、每句有依据、编号都在材料里）→ 不合格把问题交回重写，最多 MAX_ATTEMPTS 次

需要控制每次送入模型的材料长度；没写名字的笔记（只写了称呼的）
会漏，所以模型还可以自己查（见 inferagent/write/agent.py）。
写出来的列传只给网站展示，不进笔记、不给问答 Agent 引用（见 migrations/0008_writeups.sql）。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.biography 示例人物
    uv run python -m inferagent.write.biography 示例人物 --model deepseek-v4-pro
批量写（按笔记数取前 N 位、长的分期写）用 LangGraph 流水线：inferagent/write/persons.py
"""

from __future__ import annotations

import argparse

import psycopg
from psycopg.types.json import Jsonb

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE
from inferagent.prompts import render
from inferagent.settings import get_settings
from inferagent.write.agent import USAGE, Usage, notes_tool, paragraph_texts, text_tools
from inferagent.write.graph import write_until_valid
from inferagent.write.schema import Biography, check_biography

Row = tuple[int, int | None, str, str, str | None, str]  # 编号, 章, 类别, 谁说的, 说话人, 内容


def person_rows(
    conn: psycopg.Connection, name: str, chapters: tuple[int, int] | None = None
) -> list[Row]:
    """这个人的笔记（按书中先后）；给了 chapters 就只取这几章的。"""
    rows = conn.execute(
        """
        SELECT i.id, c.chapter_no, i.kind, i.speaker_type, i.speaker_name, i.content
          FROM note_persons p
          JOIN note_items i ON i.id = p.note_id
          JOIN LATERAL (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1]) c ON true
         WHERE p.person = %s
         ORDER BY i.block_no, i.ordinal
        """,
        (name,),
    ).fetchall()
    if chapters is None:
        return rows
    lo, hi = chapters
    return [r for r in rows if r[1] is not None and lo <= r[1] <= hi]


def lines(rows: list[Row]) -> str:
    """一条一行：#编号 第几章｜类别｜谁说的｜内容。"""
    out = []
    for note_id, chapter, kind, speaker_type, speaker_name, content in rows:
        who = (
            "旁白"
            if speaker_type == "旁白"
            else f"{speaker_name or '某人'}{'说' if speaker_type == '对话' else '心想'}"
        )
        out.append(f"#{note_id} 第{chapter}章｜{kind}｜{who}｜{content}")
    return "\n".join(out)


def material(conn: psycopg.Connection, name: str) -> tuple[str, dict[int, str]]:
    """这个人的全部笔记：(文字, 编号 → 旁白/对话/心理)。"""
    rows = person_rows(conn, name)
    return lines(rows), {r[0]: r[3] for r in rows}


def write_biography(conn: psycopg.Connection, name: str, model: str | None = None) -> Biography:
    text, ids = material(conn, name)
    if not ids:
        raise ValueError(f"没有「{name}」的笔记")
    return write_until_valid(
        schema=Biography,
        check=check_biography,
        material=ids,
        tools=[notes_tool(conn, ids), *text_tools(conn)],
        originals=paragraph_texts(conn),
        submit="submit_biography",
        description="提交人物介绍（完整的一份）。",
        system=render("write/system"),
        task=render("write/person", person=name, count=len(ids), material=text),
        trace=f"列传 {name}",
        model=model,
    )


def save(conn: psycopg.Connection, name: str, bio: Biography, model: str) -> None:
    upto = conn.execute("SELECT max(block_no) FROM block_notes").fetchone()
    conn.execute(
        """
        INSERT INTO writeups (kind, name, content, upto_block, model)
        VALUES ('person', %s, %s, %s, %s)
        ON CONFLICT (kind, name) DO UPDATE
          SET content = EXCLUDED.content, upto_block = EXCLUDED.upto_block,
              model = EXCLUDED.model, created_at = now()
        """,
        (name, Jsonb(bio.model_dump()), upto[0] if upto else 0, model),
    )


def show(name: str, bio: Biography) -> None:
    print(f"【{name}】{bio.epithet}")
    print("概述：" + "".join(s.text for s in bio.summary))
    for p in bio.life:
        print("\n" + "".join(f"{s.text}{s.note_ids}" for s in p.sentences))
    for a in bio.appraisals:
        print(f"评价·{a.who}：{a.text}")
    print("\n关系：" + "；".join(f"{r.name}（{r.relation}）" for r in bio.relations))


def top_persons(conn: psycopg.Connection, n: int) -> list[str]:
    """笔记最多的前 n 位，去掉已经按最新笔记写过的（断了再跑接着写）。"""
    upto = conn.execute("SELECT max(block_no) FROM block_notes").fetchone()[0]
    rows = conn.execute(
        """
        SELECT p.person FROM note_persons p
         GROUP BY p.person ORDER BY count(*) DESC LIMIT %s
        """,
        (n,),
    ).fetchall()
    done = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM writeups WHERE kind = 'person' AND upto_block >= %s", (upto,)
        )
    }
    return [r[0] for r in rows if r[0] not in done]


def main() -> None:
    parser = argparse.ArgumentParser(description="给一个人写人物介绍，存进 writeups 表")
    parser.add_argument("name", help="人物本名，例如 示例人物")
    parser.add_argument("--model", help="默认用 NOTES_MODEL")
    args = parser.parse_args()
    model = args.model or get_settings().notes_model
    total = Usage()
    token = USAGE.set(total)
    try:
        with connect() as conn:
            bio = write_biography(conn, args.name, model)
            save(conn, args.name, bio, model)
        show(args.name, bio)
    finally:
        print(f"\n用量：{total.text()}", flush=True)
        USAGE.reset(token)
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
