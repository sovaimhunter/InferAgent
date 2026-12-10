"""人物信息核实：给世系树上的人逐个核实境界、生死、身份，核实到最新章节，存进 person_facts 表。

    列出要核实的人 → 算出网页现在显示的值（现值卡）
    → Agent 从最新章节往前查笔记、原文（不限次数）→ 提交核实卡
    → 代码检查依据（要更新的必须有依据、依据是看到过的、不能拿旧说法推翻新的）→ 存表

关系（谁是谁的儿子）不在这里找：骨架用书友整理的世系表，见 inferagent/write/lineage.py。
出场章节不用核实：笔记是一块块写的，最后一次出现在哪章，库里直接算得出。
身份只取最新、最主要的那一个称号。

核实结果只给网站展示，不写回笔记、问答 Agent 不用（见 migrations/0015_person_facts.sql）。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.facts 示例人物甲 示例人物乙      核实这几个人
    uv run python -m inferagent.write.facts --all             核实所有还没核实、或之后有新笔记的人
    uv run python -m inferagent.write.facts --all --workers 4 同时核实 4 个人
    uv run python -m inferagent.write.facts 示例人物甲 --dry-run   只看现值卡和最近的笔记，不调用模型
"""

from __future__ import annotations

import argparse
import contextvars
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Literal

import psycopg
from pydantic import BaseModel, Field

from inferagent.api.lineage import lineage
from inferagent.api.queries import person
from inferagent.api.realm import death_state, level_of, stage_name
from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE
from inferagent.prompts import render
from inferagent.settings import get_settings
from inferagent.write.agent import USAGE, Usage, notes_tool, text_tools
from inferagent.write.graph import write_until_valid

RECENT = 40  # 给模型的起步材料：这个人最近的几条笔记（从新到旧），不够它自己再查
FIELDS = ("境界", "生死", "身份")


# ---------------------------------------------------------------------------
# 现值卡：网页现在给这个人显示什么（从笔记的状态记录算）
# ---------------------------------------------------------------------------


@dataclass
class Current:
    value: str | None
    chapter: int | None


@dataclass
class Card:
    name: str
    realm: Current  # 最高到过的境界
    life: Current  # 在世 / 陨落
    title: Current  # 最近一次记下的身份称号
    first_chapter: int | None
    last_chapter: int | None

    def get(self, field: str) -> Current:
        return {"境界": self.realm, "生死": self.life, "身份": self.title}[field]

    def text(self) -> str:
        def show(c: Current) -> str:
            if not c.value:
                return "笔记里没记"
            return f"{c.value}（第 {c.chapter} 章）" if c.chapter else c.value

        return (
            f"境界：{show(self.realm)}\n生死：{show(self.life)}\n身份：{show(self.title)}\n"
            f"出场：第 {self.first_chapter}–{self.last_chapter} 章"
        )


def current_card(conn: psycopg.Connection, name: str) -> Card | None:
    p = person(conn, name)
    if p is None:
        return None
    realm = Current(None, None)
    top = 0
    for s in p.states.get("修为", []):
        level = level_of(s.value)
        if level is not None and level > top:
            top, realm = level, Current(stage_name(level), s.chapter)
    steps = p.states.get("生死", [])
    i = death_state([s.value for s in steps])
    life = Current("陨落", steps[i].chapter) if i is not None else Current("在世", None)
    titles = p.states.get("身份", [])
    title = Current(titles[-1].value, titles[-1].chapter) if titles else Current(None, None)
    return Card(name, realm, life, title, p.first_chapter, p.last_chapter)


def recent_notes(conn: psycopg.Connection, name: str) -> tuple[str, dict[int, str]]:
    """这个人最近的 RECENT 条笔记，从新到旧：#编号 第几章｜类别｜谁说的｜内容。"""
    rows = conn.execute(
        """
        SELECT i.id, (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1]),
               i.kind, i.speaker_type, i.speaker_name, i.content
          FROM note_persons p JOIN note_items i ON i.id = p.note_id
         WHERE p.person = %s
         ORDER BY i.block_no DESC, i.ordinal DESC
         LIMIT %s
        """,
        (name, RECENT),
    ).fetchall()
    lines = []
    for note_id, chapter, kind, speaker_type, speaker_name, content in rows:
        who = (
            "旁白"
            if speaker_type == "旁白"
            else f"{speaker_name or '某人'}{'说' if speaker_type == '对话' else '心想'}"
        )
        lines.append(f"#{note_id} 第{chapter}章｜{kind}｜{who}｜{content}")
    return "\n".join(lines), {r[0]: r[3] for r in rows}


# ---------------------------------------------------------------------------
# 要核实的人
# ---------------------------------------------------------------------------


def people_to_check(conn: psycopg.Connection) -> list[str]:
    """世系树上的人（含待核的关系），只留「还没核实过，或核实之后又有新笔记」的。"""
    tree = lineage(conn, review=True)
    names: list[str] = []

    def walk(m) -> None:  # noqa: ANN001  Member，避免为了类型再导入
        names.append(m.name)
        for c in m.children:
            walk(c)

    for root in tree.roots:
        walk(root)
    done = dict(
        conn.execute("SELECT name, min(upto_block) FROM person_facts GROUP BY name").fetchall()
    )
    latest = dict(
        conn.execute(
            "SELECT p.person, max(i.block_no) FROM note_persons p"
            " JOIN note_items i ON i.id = p.note_id WHERE p.person = ANY(%s) GROUP BY p.person",
            (names,),
        ).fetchall()
    )
    # 存下的值写法不合格的（比如身份存成了一句处境），也重新核实
    bad = {
        name
        for name, field, value, previous in conn.execute(
            "SELECT name, field, value, previous FROM person_facts WHERE value IS NOT NULL"
        )
        if value_problems(field, value) or regresses(field, previous, value)
    }
    return [n for n in names if n in latest and (n not in done or latest[n] > done[n] or n in bad)]


# ---------------------------------------------------------------------------
# 核实卡：模型提交的结构，和代码检查
# ---------------------------------------------------------------------------


class FactItem(BaseModel):
    value: str | None = Field(description="核实后的值；查不到就填 null")
    chapter: int | None = Field(description="依据的最新章节；查不到填 null")
    verdict: Literal["一致", "更新", "查不到"] = Field(
        description="一致：和现值一样；更新：书里有更新的说法；查不到：查了也找不到写明的"
    )
    reason: str = Field(description="一句话，四十字以内：哪条笔记或哪段原文怎么写的")
    note_ids: list[int] = Field(description="依据的笔记编号（看到过的「#编号」「笔记#编号」）")
    pids: list[int] = Field(description="依据的原文段落号（查到过的「段落 编号」）")


class FactCheck(BaseModel):
    realm: FactItem = Field(
        description="境界：按证据写成「等级 N」"
    )
    life: FactItem = Field(description="生死：只填「在世」或「陨落」；陨落必须是书里明说死了")
    title: FactItem = Field(
        description="身份：最新、最主要的一个称号，例如「馆长」"
    )

    def item(self, field: str) -> FactItem:
        return {"境界": self.realm, "生死": self.life, "身份": self.title}[field]


def evidence_chapters(conn: psycopg.Connection, note_ids: list[int], pids: list[int]) -> set[int]:
    rows = conn.execute(
        """
        SELECT (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1])
          FROM note_items i WHERE i.id = ANY(%s)
        UNION
        SELECT chapter_no FROM paragraphs WHERE pid = ANY(%s)
        """,
        (note_ids, pids),
    ).fetchall()
    return {r[0] for r in rows if r[0] is not None}


_PUNCT = re.compile(r"[，,、；;。（）()「」『』：:]")
_GENERIC_TITLE = re.compile(
    r"(?:之子|之女|之妻|之夫|长子|长女|次子|次女|幼子|幼女|继子|继女|嫡系|族人|门人|弟子|领头羊|始祖)$"
    # 晚辈对长辈的叫法（「二伯公」「五叔公」）、泛泛的敬称（「老大人」）也不是称号
    r"|^.?[伯叔]公$|^.?[伯叔]祖$|^老大人$"
)


def value_problems(field: str, value: str) -> list[str]:
    """值本身的写法对不对（存下的旧值也用这个查，不合格的下次重新核实）。"""
    if field == "境界":
        if level_of(value) is None:
            return [f"境界「{value}」认不出，请用「等级 N」"]
        if _PUNCT.search(value) or len(value) > 6:
            return [f"境界「{value}」只写境界本身（「等级 N」），不加括号和说明"]
    if field == "生死" and value not in ("在世", "陨落"):
        return [f"生死只能填「在世」或「陨落」，现在是「{value}」"]
    if field == "身份":
        if _PUNCT.search(value) or not 2 <= len(value) <= 8:
            return [
                f"身份「{value}」不像一个称号：只写一个称号，2 到 8 个字，不带标点和说明"
                "；处境、经历不是称号"
            ]
        if _GENERIC_TITLE.search(value):
            return [
                f"身份「{value}」不是称号：姓名或别名、亲属关系、所属血脉或门派、"
                "泛称和描述都不能拿来凑称号；没有正式称号就选「查不到」"
            ]
    return []


def regresses(field: str, previous: str | None, value: str | None) -> bool:
    """现值卡记的是一生最高境界，所以核实结果不能比它更低。"""
    if field != "境界" or not previous or not value:
        return False
    before, after = level_of(previous), level_of(value)
    return before is not None and after is not None and after < before


def same(field: str, a: str | None, b: str | None) -> bool:
    """境界按等级比，其他按字比。"""
    if field == "境界" and a and b:
        return level_of(a) == level_of(b)
    return a == b


def check_facts(
    f: FactCheck,
    card: Card,
    material: dict[int, str],
    seen_pids: set[int],
    chapters_of: Callable[[list[int], list[int]], set[int]],  # (笔记, 段落) → 依据所在的章节
) -> list[str]:
    problems: list[str] = []
    for field in FIELDS:
        x, now = f.item(field), card.get(field)
        if x.verdict == "查不到":
            continue
        if not x.value:
            problems.append(f"{field}：「{x.verdict}」要写出值；查不到就选「查不到」")
            continue
        problems += value_problems(field, x.value)
        if regresses(field, now.value, x.value):
            problems.append(
                f"{field}：现值卡记录的是最高境界，不能从「{now.value}」降成「{x.value}」；"
                "如果旧笔记认错了人物或写错了，请选「查不到」，不要用较低境界覆盖"
            )
        if x.verdict == "一致" and not same(field, x.value, now.value):
            problems.append(f"{field}：值「{x.value}」和现值「{now.value}」不一样，应选「更新」")
        if x.verdict == "更新" and same(field, x.value, now.value):
            problems.append(f"{field}：「{x.value}」和现值「{now.value}」是同一个，应选「一致」")
        if x.verdict != "更新":
            continue
        if not (x.note_ids or x.pids):
            problems.append(f"{field}：要更新就必须有依据（笔记编号或段落号）")
            continue
        unknown = sorted(set(x.note_ids) - material.keys())
        unseen = sorted(set(x.pids) - seen_pids)
        if unknown or unseen:
            problems.append(f"{field}：依据 {unknown + unseen} 没有看到过，只能填看到过的编号")
            continue
        cited = chapters_of(x.note_ids, x.pids)
        if x.chapter not in cited:
            problems.append(f"{field}：章节填的是 {x.chapter}，但依据在第 {sorted(cited)} 章")
        elif now.chapter and x.chapter < now.chapter:
            problems.append(
                f"{field}：依据在第 {x.chapter} 章，比现值的第 {now.chapter} 章还早，"
                "不能拿旧的说法推翻新的"
            )
    return problems


# ---------------------------------------------------------------------------
# 核实一个人、存表
# ---------------------------------------------------------------------------


def verify_person(conn: psycopg.Connection, card: Card, model: str | None) -> FactCheck:
    text, material = recent_notes(conn, card.name)
    return write_until_valid(
        schema=FactCheck,
        check=lambda f, m, pids: check_facts(
            f, card, m, pids, lambda n, p: evidence_chapters(conn, n, p)
        ),
        material=material,
        seen_pids=set(),
        tools=[notes_tool(conn, material), *text_tools(conn)],
        submit="submit_facts",
        description="提交这个人三项信息的核实结果（完整的一份）。",
        system=render("write/facts_system"),
        task=render(
            "write/facts", person=card.name, card=card.text(), count=len(material), material=text
        ),
        trace=f"人物核实 {card.name}",
        model=model,
    )


def save_facts(conn: psycopg.Connection, card: Card, f: FactCheck, upto: int) -> list[str]:
    """存进 person_facts，返回有变化的项（报告用）。"""
    changed = []
    for field in FIELDS:
        x, now = f.item(field), card.get(field)
        conn.execute(
            """
            INSERT INTO person_facts
              (name, field, value, chapter, verdict, previous, reason, note_ids, pids, upto_block)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (name, field) DO UPDATE SET
              value = EXCLUDED.value, chapter = EXCLUDED.chapter, verdict = EXCLUDED.verdict,
              previous = EXCLUDED.previous, reason = EXCLUDED.reason,
              note_ids = EXCLUDED.note_ids, pids = EXCLUDED.pids,
              upto_block = EXCLUDED.upto_block, checked_at = now()
            """,
            (card.name, field, x.value, x.chapter, x.verdict, now.value, x.reason,
             x.note_ids, x.pids, upto),
        )  # fmt: skip
        if x.verdict == "更新":
            changed.append(f"{field}：{now.value or '（没记）'} → {x.value}（第 {x.chapter} 章）")
    return changed


def check_one(name: str, upto: int, model: str | None) -> tuple[list[str], Usage, str | None]:
    """核实一个人（自己开数据库连接，可以并行）。返回 (要打印的几行, 这个人的用量, 跳过的原因)。"""
    mine = Usage()
    USAGE.set(mine)  # 在这个任务自己的上下文里记，不和别的任务混在一起
    with connect() as conn:
        card = current_card(conn, name)
        if card is None:
            return [f"【{name}】笔记里没有这个人"], mine, None
        lines = [f"【{name}】现值卡", card.text()]
        try:
            f = verify_person(conn, card, model)
        except Exception as exc:  # noqa: BLE001  交不出合格的、库连不上……：跳过这个人，下次再跑会重试
            return [*lines, f"  跳过：{exc}"], mine, str(exc)
        changed = save_facts(conn, card, f, upto)
        conn.commit()
    for field in FIELDS:
        x = f.item(field)
        lines.append(f"  {field}：{x.verdict} {x.value}（第 {x.chapter} 章）——{x.reason}")
    lines.append("  改动：" + ("；".join(changed) if changed else "无"))
    lines.append(f"  用量：{mine.text()}")
    return lines, mine, None


def main() -> None:
    parser = argparse.ArgumentParser(description="核实人物的境界、生死、身份，存进 person_facts")
    parser.add_argument("names", nargs="*", help="人名；不填就配合 --all")
    parser.add_argument(
        "--all", action="store_true", help="核实世系树上还没核实过、或核实后又有新笔记的所有人"
    )
    parser.add_argument("--workers", type=int, default=1, help="同时核实几个人（默认 1）")
    parser.add_argument("--dry-run", action="store_true", help="只看现值卡和最近的笔记")
    parser.add_argument("--model", help="默认用 NOTES_MODEL")
    args = parser.parse_args()
    model = args.model or get_settings().notes_model
    with connect() as conn:
        row = conn.execute("SELECT max(block_no) FROM block_notes").fetchone()
        if row is None or row[0] is None:
            parser.error("还没有笔记可核实")
        upto = row[0]
        names = args.names or (people_to_check(conn) if args.all else [])
        if not names:
            parser.error("给出人名，或者用 --all")
        if args.dry_run:
            for name in names:
                card = current_card(conn, name)
                print(f"【{name}】" + (card.text() if card else "笔记里没有这个人"))
                print(recent_notes(conn, name)[0][:1500])
            return
    total = Usage()
    failed: list[str] = []
    print(f"要核实 {len(names)} 人，同时 {args.workers} 个", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            # 每个任务一份独立的上下文（Langfuse session、用量各记各的），做完合到总数里
            jobs = {
                pool.submit(contextvars.copy_context().run, check_one, n, upto, model): n
                for n in names
            }
            for done, job in enumerate(as_completed(jobs), 1):
                lines, mine, skipped = job.result()
                total.merge(mine)
                print(f"\n({done}/{len(names)}) " + "\n".join(lines), flush=True)
                if skipped:
                    failed.append(f"{jobs[job]}：{skipped}")
    finally:
        print(f"\n合计：{total.text()}")
        if failed:
            print(f"跳过 {len(failed)} 人（下次再跑会重试）：" + "；".join(failed))
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
