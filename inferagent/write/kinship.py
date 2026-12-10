"""世系的两个 Agent 步骤：从笔记里抽亲属关系、按对照清单逐条核实。
编排见 inferagent/write/lineage.py。

    抽：和目标家族有关、写到亲属的新笔记，按书序分批 → 模型提交 submit_kinship → 检查 → 存 kinship 表
    核实：对照清单里还没有的关系，几条一组 → 模型查笔记、搜原文、读原文（不限次数）→ 检查 → 存表

只收写明了的关系，不按字辈推断。依据是笔记编号或原文段落号（原文只给模型看，网站只显示章节）。
抽出来的只给网站展示，不写回笔记、问答 Agent 不用（见 migrations/0009_kinship.sql）。
已有的关系再抽到只补依据，核对过的状态不变。

用法：整条流水线 uv run python -m inferagent.write.lineage；
     只看现有关系和冲突 uv run python -m inferagent.write.kinship
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Literal

import psycopg
from pydantic import BaseModel, Field

from inferagent.db import connect
from inferagent.settings import get_settings
from inferagent.prompts import render
from inferagent.write.agent import notes_tool, text_tools
from inferagent.write.graph import write_until_valid
from inferagent.write.schema import id_problems

KINDS = ("人物档案", "人物变化", "往事历史", "情节事件")
KIN_WORDS = (
    "之子|之女|长子|次子|三子|四子|幼子|独子|嫡子|庶子|儿子|女儿|长女|次女|幼女|父亲|生父|母亲|生母|"
    "之父|之母|兄长|胞弟|胞兄|弟弟|哥哥|姐姐|妹妹|兄弟|姐妹|妻|夫君|丈夫|娶|嫁|入赘|赘婿|孙|侄|外甥|"
    "舅|叔|伯|姑|姨|降世|出生|诞下|生下|血脉|嫡系|子嗣|祖父|曾祖|族兄|族弟|堂兄|堂弟|过继|承嗣"
)
BATCH = 450  # 抽的时候每批多少条笔记
VERIFY_GROUP = 4  # 核实时一次交给模型几条（小任务，对话短，查多少次都行）
_NAME = re.compile(r"^[一-鿿㐀-䶿]{2,5}$")

_EVIDENCE = (
    "依据：笔记编号（材料里或查到的「笔记#编号」）和原文段落号（查到的「段落 编号」），至少一样"
)


class ParentChild(BaseModel):
    parent: str = Field(description="父亲或母亲（本名）")
    child: str = Field(description="子女（本名）")
    parent_role: Literal["父亲", "母亲"]
    child_sex: Literal["儿子", "女儿", "不明"]
    note_ids: list[int] = Field(description="写明这层关系的笔记编号；没有就填空列表")
    pids: list[int] = Field(description="写明这层关系的原文段落号；没有就填空列表")


class Adoption(BaseModel):
    adoptive_parent: str = Field(description="过继到谁名下（嗣父，本名）")
    child: str = Field(description="被过继的人（本名）")
    note_ids: list[int] = Field(description="写明过继的笔记编号；没有就填空列表")
    pids: list[int] = Field(description="写明过继的原文段落号；没有就填空列表")


class Marriage(BaseModel):
    husband: str = Field(description="丈夫（本名）")
    wife: str = Field(description="妻子（本名）")
    form: Literal["正妻", "妾室", "入赘", "不明"] = Field(
        description="正妻、妾室；男方入赘到女方家写入赘；没写明写不明"
    )
    note_ids: list[int] = Field(description="写明这段婚姻的笔记编号；没有就填空列表")
    pids: list[int] = Field(description="写明这段婚姻的原文段落号；没有就填空列表")


class Sibling(BaseModel):
    a: str = Field(description="一方（本名）")
    b: str = Field(description="另一方（本名）")
    note_ids: list[int] = Field(description="写明二人是兄弟姐妹的笔记编号；没有就填空列表")
    pids: list[int] = Field(description="写明二人是兄弟姐妹的原文段落号；没有就填空列表")


class Descent(BaseModel):
    ancestor: str = Field(description="祖先（本名）：书里写明这个人是他这一脉的后人")
    descendant: str = Field(description="后人（本名）")
    generations: int | None = Field(description="隔了几代：儿子是 1、孙子是 2；书里没写明就填 null")
    note_ids: list[int] = Field(description="写明这层渊源的笔记编号；没有就填空列表")
    pids: list[int] = Field(description="写明这层渊源的原文段落号；没有就填空列表")


class Kinship(BaseModel):
    parents: list[ParentChild] = Field(description="亲生父母和子女；没有就填空列表")
    adoptions: list[Adoption] = Field(
        description="过继：过继到别的长辈名下承嗣（亲生父母照样记在 parents 里）；没有就填空列表"
    )
    marriages: list[Marriage] = Field(description="婚姻；没有就填空列表")
    siblings: list[Sibling] = Field(
        description="兄弟姐妹：只记父母不知道是谁、但写明是兄弟姐妹的；父母已知的不用记"
    )
    descents: list[Descent] = Field(
        description="远支：父母不知道是谁，但书里写明是某位祖先这一脉的后人（「渊笃一脉」"
        "「玄宣之孙」「某某之后」）；父母已知的不用记；没有就填空列表"
    )


Rel = tuple[
    str, str, str, str, str | None, list[int], list[int]
]  # 种类, a, b, 角色, 子女性别, 笔记, 段落


def _gap(generations: int | None) -> str:
    return f"中间 {generations - 1} 代未载" if generations and generations > 1 else "代数不明"


def relations(k: Kinship) -> list[Rel]:
    return (
        [("parent", p.parent, p.child, p.parent_role, p.child_sex, p.note_ids, p.pids)
         for p in k.parents]
        + [("parent", x.adoptive_parent, x.child, "嗣父", None, x.note_ids, x.pids)
           for x in k.adoptions]
        + [("marriage", m.husband, m.wife, m.form, None, m.note_ids, m.pids) for m in k.marriages]
        + [("sibling", *sorted((s.a, s.b)), "兄弟姐妹", None, s.note_ids, s.pids)
           for s in k.siblings]
        + [("descent", d.ancestor, d.descendant,
            _gap(d.generations), None, d.note_ids, d.pids)
           for d in k.descents if d.generations != 1]
    )  # fmt: skip


def check_kinship(k: Kinship, material: dict[int, str], seen_pids: set[int]) -> list[str]:
    """名字像本名、不是自己和自己、每条都有依据、依据都是看到过的。"""
    problems: list[str] = []
    for _, a, b, _, _, ids, pids in relations(k):
        for name in (a, b):
            if not _NAME.match(name):
                problems.append(f"「{name}」不像一个本名：只写人名，不写称号、描述或「某某」")
        if a == b:
            problems.append(f"「{a}」和自己有关系，写错了")
        if not ids and not pids:
            problems.append(f"「{a}—{b}」没有依据：{_EVIDENCE}")
        unseen = sorted(set(pids) - seen_pids)
        if unseen:
            problems.append(f"「{a}—{b}」的段落 {unseen} 没有查到过，只能填查到过的段落号")
    rels = relations(k)
    problems += id_problems([(f"{r[1]}—{r[2]}", r[5]) for r in rels if r[5]], material)
    return problems[:20]


# ---------------------------------------------------------------------------
# 抽：从新笔记里抽
# ---------------------------------------------------------------------------


def material(conn: psycopg.Connection, after_block: int) -> list[tuple]:
    """和目标家族有关、写到亲属的笔记：(编号, 章, 类别, 谁说的, 说话人, 内容)，按书中先后。"""
    return conn.execute(
        f"""
        SELECT i.id, (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1]),
               i.kind, i.speaker_type, i.speaker_name, i.content
          FROM note_items i
         WHERE i.block_no > %s
           AND i.kind = ANY(%s)
           AND i.content ~ '({KIN_WORDS})'
           AND (i.content LIKE %s OR EXISTS (
                 SELECT 1 FROM note_persons p WHERE p.note_id = i.id AND p.person LIKE %s))
         ORDER BY i.block_no, i.ordinal
        """,
        (after_block, list(KINDS), f"%{get_settings().lineage_surname}%",
         f"{get_settings().lineage_surname}%"),
    ).fetchall()


def lines(rows: list[tuple]) -> str:
    out = []
    for note_id, chapter, kind, speaker_type, speaker_name, content in rows:
        who = (
            "旁白"
            if speaker_type == "旁白"
            else f"{speaker_name or '某人'}{'说' if speaker_type == '对话' else '心想'}"
        )
        out.append(f"#{note_id} 第{chapter}章｜{kind}｜{who}｜{content}")
    return "\n".join(out)


def known_names(conn: psycopg.Connection) -> list[str]:
    """已知的目标姓氏人物（note_persons 里的本名），给模型统一名字用。"""
    rows = conn.execute(
        "SELECT person FROM note_persons WHERE person LIKE %s"
        " GROUP BY person ORDER BY count(*) DESC",
        (f"{get_settings().lineage_surname}%",),
    ).fetchall()
    return [r[0] for r in rows]


def extract_batch(
    conn: psycopg.Connection, batch: list[tuple], names: str, model: str | None
) -> Kinship:
    chapters = f"第{batch[0][1]}–{batch[-1][1]}章"
    seen = {r[0]: r[3] for r in batch}
    pids: set[int] = set()
    return write_until_valid(
        schema=Kinship,
        check=check_kinship,
        material=seen,
        seen_pids=pids,
        tools=[notes_tool(conn, seen), *text_tools(conn)],
        submit="submit_kinship",
        description="提交这批笔记里写明的亲属关系（完整的一份）。",
        system=render("write/kinship_system"),
        task=render(
            "write/kinship", chapters=chapters, names=names, count=len(batch), material=lines(batch)
        ),
        trace=f"世系·抽 {chapters}",
        model=model,
    )


# ---------------------------------------------------------------------------
# 核实：对照清单里还没有的
# ---------------------------------------------------------------------------


FAN_NOTE = "书里查不到写明的句子，据书友整理的世系表补上"

# 对照清单里的一条：(核实用的一句话, 种类, 甲, 乙, 角色)
RefItem = tuple[str, str, str, str, str]


def reference_items(ref_path: Path) -> list[RefItem]:
    """书友世系表（对照清单）里的每一条关系。"""
    if not ref_path.exists():
        return []
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    items: list[RefItem] = [
        (f"{a} 是不是 {b} 的父亲", "parent", a, b, "父亲") for a, b in ref["parents"]
    ]
    items += [(f"{a} 是不是 {b} 的母亲", "parent", a, b, "母亲") for a, b in ref["mothers"]]
    items += [
        (f"{b} 是不是过继到 {a} 名下（{note}）", "parent", a, b, "嗣父")
        for a, b, note in ref["adoptions"]
        if a
    ]
    items += [
        (
            f"{m[0]} 和 {m[1]} 是不是夫妻" + (f"（{m[2]}）" if len(m) > 2 else ""),
            "marriage",
            m[0],
            m[1],
            m[2] if len(m) > 2 else "不明",
        )
        for m in ref["marriages"]
    ]
    items += [
        (f"{b} 是不是 {a} 这一脉的后人（{note}）", "descent", a, b, "代数不明")
        for a, b, note in ref.get("descents", [])
    ]
    return items


def missing_items(conn: psycopg.Connection, ref_path: Path) -> list[RefItem]:
    """对照清单里有、kinship 表里还没有的关系。远支：已经有父母记载的不用再查。"""
    have = {(k, a, b) for k, a, b in conn.execute("SELECT kind, a, b FROM kinship")}
    has_parent = {b for k, _, b in have if k == "parent"}
    return [
        item
        for item in reference_items(ref_path)
        if (item[1], item[2], item[3]) not in have
        and not (item[1] == "descent" and item[3] in has_parent)
    ]


def missing(conn: psycopg.Connection, ref_path: Path) -> list[str]:
    """对照清单里有、kinship 表里还没有的关系，一句一条。"""
    return [item[0] for item in missing_items(conn, ref_path)]


def fill_from_reference(conn: psycopg.Connection, ref_path: Path, upto: int) -> list[str]:
    """书里查过、确实没找到写明句子的，照书友表补上，来源记「书友」（网页标「据书友整理」）。
    只补核实记录里 found=false 的——没核实过的不补。返回补了哪些。"""
    unfound = {c for (c,) in conn.execute("SELECT claim FROM kinship_checks WHERE NOT found")}
    added = []
    for claim, kind, a, b, role in missing_items(conn, ref_path):
        if claim not in unfound:
            continue
        conn.execute(
            """
            INSERT INTO kinship (kind, a, b, role, note_ids, upto_block, source, review)
            VALUES (%s, %s, %s, %s, '{}', %s, '书友', %s)
            ON CONFLICT (kind, a, b) DO NOTHING
            """,
            (kind, a, b, role, upto, FAN_NOTE),
        )
        added.append(claim)
    return added


def claims(conn: psycopg.Connection, ref_path: Path, upto: int) -> list[str]:
    """要核实的：表里还没有，而且没核实过（或者核实之后又有了新章）。"""
    done = {
        c
        for (c,) in conn.execute("SELECT claim FROM kinship_checks WHERE upto_block >= %s", (upto,))
    }
    return [c for c in missing(conn, ref_path) if c not in done]


def verify_group(conn: psycopg.Connection, group: list[str], model: str | None) -> Kinship:
    seen: dict[int, str] = {}
    pids: set[int] = set()
    return write_until_valid(
        schema=Kinship,
        check=check_kinship,
        material=seen,
        seen_pids=pids,
        tools=[notes_tool(conn, seen), *text_tools(conn)],
        submit="submit_kinship",
        description="提交查到的、写明了的亲属关系（完整的一份）。",
        system=render("write/kinship_system"),
        task=render("write/kinship_verify", claims="\n".join(f"- {c}" for c in group)),
        trace=f"世系·核实 {group[0][:14]}",
        model=model,
    )


def mark_checked(conn: psycopg.Connection, group: list[str], ref_path: Path, upto: int) -> int:
    """记下这组核实过了；查到的（已经进了表、不在待核实里了）found=true。返回查到几条。"""
    still = set(missing(conn, ref_path))
    for c in group:
        conn.execute(
            """
            INSERT INTO kinship_checks (claim, found, upto_block) VALUES (%s, %s, %s)
            ON CONFLICT (claim) DO UPDATE
              SET found = EXCLUDED.found, upto_block = EXCLUDED.upto_block, checked_at = now()
            """,
            (c, c not in still, upto),
        )
    return sum(c not in still for c in group)


# ---------------------------------------------------------------------------
# 存表、冲突
# ---------------------------------------------------------------------------


def save(conn: psycopg.Connection, k: Kinship, upto: int) -> int:
    """合并进 kinship 表：已有的只补依据，状态不变。返回新加了几条。"""
    added = 0
    for kind, a, b, role, sex, ids, pids in relations(k):
        cur = conn.execute(
            """
            INSERT INTO kinship (kind, a, b, role, b_sex, note_ids, pids, upto_block)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (kind, a, b) DO UPDATE
              SET note_ids = ARRAY(SELECT DISTINCT unnest(kinship.note_ids || EXCLUDED.note_ids)),
                  pids = ARRAY(SELECT DISTINCT unnest(kinship.pids || EXCLUDED.pids)),
                  upto_block = GREATEST(kinship.upto_block, EXCLUDED.upto_block)
            RETURNING (xmax = 0)
            """,
            (kind, a, b, role, sex, ids, pids, upto),
        )
        added += bool(cur.fetchone()[0])
    return added


def conflicts(conn: psycopg.Connection) -> list[str]:
    """一个人两个父亲（或两个母亲）、互为父子。"""
    found = []
    parents: dict[tuple[str, str], list[str]] = defaultdict(list)
    edges = conn.execute(
        "SELECT a, b, role FROM kinship WHERE kind = 'parent' AND role <> '嗣父'"
        " AND status <> 'rejected'"
    ).fetchall()
    pairs = {(a, b) for a, b, _ in edges}
    for a, b, role in edges:
        parents[(b, role)].append(a)
        if (b, a) in pairs and a < b:
            found.append(f"{a} 和 {b} 互为父子")
    for (child, role), who in parents.items():
        if len(who) > 1:
            found.append(f"{child} 有 {len(who)} 个{role}：{'、'.join(who)}")
    return found


def main() -> None:
    with connect() as conn:
        counts = conn.execute(
            "SELECT kind, status, count(*) FROM kinship GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall()
        print("关系：" + "；".join(f"{k}/{s} {n}" for k, s, n in counts))
        problems = conflicts(conn)
        print(f"冲突 {len(problems)} 处" + ("：" if problems else ""))
        for p in problems:
            print("  - " + p)


if __name__ == "__main__":
    main()
