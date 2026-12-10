"""世系复核：代码挑出可疑的关系，交给 Agent 查笔记下结论，再按结论改 kinship 表。

    挑疑点（代码）→ 每组几个疑点交给模型，查笔记不限次数 → 提交结论 → 代码检查 → 改表

疑点四类：
    同人异名   同一人的两个配偶名字很像，或两个名字只差一两个字
    同名异人   「某氏」这种泛称同时是两个人的妻子，可能是两个人
    父母冲突   一个人有两个父亲（或两个母亲）
    对照不符   和书友世系表对不上：表上的父亲不是这个人，或表上这人的子女里没有他

结论四种：同一人（合并成笔记里的写法）、关系有误（这条不采用）、没问题、查不清（留给用户）。
合并和不采用都要有笔记依据。改表只改 kinship（只给网站展示），不碰笔记。

用法（在项目根目录运行）：
    整条流水线：uv run python -m inferagent.write.lineage
    只列疑点：  uv run python -m inferagent.write.kinship_review <对照清单.json>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import combinations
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

GROUP = 3  # 一次交给模型几个疑点

Row = tuple[str, str, str, str]  # (kind, a, b, role)


@dataclass
class Issue:
    no: int
    kind: str  # 同人异名 / 同名异人 / 父母冲突 / 对照不符
    question: str
    names: list[str]  # 涉及的名字（同人异名时从里面选保留哪个）
    rows: list[Row]  # 涉及的关系，编号 R1、R2… 按这个顺序

    def text(self) -> str:
        rels = "；".join(f"R{i + 1}：{describe(r)}" for i, r in enumerate(self.rows))
        return f"疑点{self.no}（{self.kind}）：{self.question}。涉及的关系：{rels}"


def describe(r: Row) -> str:
    kind, a, b, role = r
    if kind == "parent":
        return f"{a} 是 {b} 的{role}"
    if kind == "marriage":
        return f"{a} 娶 {b}（{role}）"
    return f"{a} 与 {b} 是兄弟姐妹"


def _similar(x: str, y: str) -> bool:
    """短的名字是长的去掉一两个字，首尾字相同。"""
    if len(x) > len(y):
        x, y = y, x
    if not 0 < len(y) - len(x) <= 2 or x[0] != y[0] or x[-1] != y[-1]:
        return False
    it = iter(y)
    return all(ch in it for ch in x)


def suspects(conn: psycopg.Connection, ref_path: Path) -> list[Issue]:
    rows: list[Row] = conn.execute(
        "SELECT kind, a, b, role FROM kinship WHERE status <> 'rejected' AND review IS NULL"
        " ORDER BY kind, a, b"
    ).fetchall()
    ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else {"parents": []}
    ref_father = {b: a for a, b in ref["parents"]}
    ref_children: dict[str, set[str]] = {}
    for a, b in ref["parents"]:
        ref_children.setdefault(a, set()).add(b)
    ref_names = {x for pair in ref["parents"] for x in pair}

    issues: list[Issue] = []

    def add(kind: str, question: str, names: list[str], involved: list[Row]) -> None:
        issues.append(Issue(len(issues) + 1, kind, question, names, involved))

    # 同一人的两个配偶名字很像
    spouses: dict[str, list[Row]] = {}
    for r in rows:
        if r[0] == "marriage":
            spouses.setdefault(r[1], []).append(r)
    for husband, ms in spouses.items():
        for m1, m2 in combinations(ms, 2):
            w1, w2 = m1[2], m2[2]
            if w1[0] == w2[0] and (w1 in w2 or w2 in w1 or "氏" in w1 + w2 or "夫人" in w1 + w2):
                add(
                    "同人异名",
                    f"{husband} 的配偶「{w1}」和「{w2}」是不是同一个人",
                    [w1, w2],
                    [m1, m2],
                )

    # 泛称（某氏）同时是两个人的妻子
    wives: dict[str, list[Row]] = {}
    for r in rows:
        if r[0] == "marriage" and len(r[2]) <= 3 and r[2].endswith(("氏", "夫人")):
            wives.setdefault(r[2], []).append(r)
    for wife, ms in wives.items():
        if len({m[1] for m in ms}) > 1:
            who = "、".join(m[1] for m in ms)
            add("同名异人", f"「{wife}」同时记为 {who} 的妻子，是不是不同的人", [wife], ms)

    # 名字只差一两个字的两个人
    names = sorted({x for r in rows for x in r[1:3] if x.startswith(get_settings().lineage_surname)})
    for x, y in combinations(names, 2):
        if _similar(x, y):
            involved = [r for r in rows if {x, y} & {r[1], r[2]}][:6]
            add("同人异名", f"「{x}」和「{y}」是不是同一个人（名字只差一两个字）", [x, y], involved)

    # 一个人两个父亲 / 两个母亲
    by_child: dict[tuple[str, str], list[Row]] = {}
    for r in rows:
        if r[0] == "parent" and r[3] in ("父亲", "母亲"):
            by_child.setdefault((r[2], r[3]), []).append(r)
    for (child, role), ps in by_child.items():
        if len(ps) > 1:
            who = "、".join(p[1] for p in ps)
            add("父母冲突", f"{child} 记了 {len(ps)} 个{role}（{who}），哪个对", [], ps)

    # 和书友世系表对不上（只看父亲：表上母亲记得不全）
    for r in rows:
        if r[0] != "parent" or r[3] != "父亲":
            continue
        _, a, b, _ = r
        if b in ref_father and ref_father[b] != a:
            add("对照不符", f"书友的表上 {b} 的父亲是 {ref_father[b]}，这里记的是 {a}", [], [r])
        elif a in ref_names and b not in ref_children.get(a, set()) and b not in ref_father:
            add("对照不符", f"书友的表上 {a} 的子女里没有 {b}", [], [r])
    return issues


class Ruling(BaseModel):
    issue: int = Field(description="疑点编号")
    verdict: Literal["同一人", "关系有误", "没问题", "查不清"] = Field(
        description="同一人：两个名字是同一个人；关系有误：某几条关系笔记不支持或写错了人；"
        "没问题：关系都对；查不清：查了也弄不明白"
    )
    keep_name: str | None = Field(description="同一人时，保留笔记里正式的那个写法；其他情况填 null")
    drop_name: str | None = Field(description="同一人时，被合并掉的那个写法；其他情况填 null")
    wrong: list[str] = Field(
        description="关系有误时，哪几条不对（填 R1、R2 这样的编号）；否则空列表"
    )
    reason: str = Field(description="一句话说明根据，四十字以内")
    note_ids: list[int] = Field(description="支持结论的笔记编号（查到过的「笔记#编号」）")
    pids: list[int] = Field(description="支持结论的原文段落号（查到过的「段落 编号」）")


class Rulings(BaseModel):
    rulings: list[Ruling] = Field(description="每个疑点一条结论，不能漏")


def check_rulings(
    r: Rulings, material: dict[int, str], seen_pids: set[int], issues: list[Issue]
) -> list[str]:
    problems: list[str] = []
    by_no = {i.no: i for i in issues}
    answered = [x.issue for x in r.rulings]
    missing = sorted(set(by_no) - set(answered))
    if missing:
        problems.append(f"疑点 {missing} 没有给结论")
    if len(answered) != len(set(answered)) or set(answered) - set(by_no):
        problems.append("每个疑点只给一条结论，编号要是这次给你的疑点编号")
    for x in r.rulings:
        issue = by_no.get(x.issue)
        if issue is None:
            continue
        if x.verdict in ("同一人", "关系有误") and not (x.note_ids or x.pids):
            problems.append(f"疑点{x.issue}：「{x.verdict}」要有依据（笔记编号或段落号）")
        unseen = sorted(set(x.pids) - seen_pids)
        if unseen:
            problems.append(f"疑点{x.issue}：段落 {unseen} 没有查到过")
        if x.verdict == "同一人":
            names = {n for r in issue.rows for n in r[1:3]} | set(issue.names)
            if not (x.keep_name and x.drop_name) or x.drop_name not in names:
                problems.append(
                    f"疑点{x.issue}：同一人要写明保留哪个名字、合并掉哪个（合并掉的要是疑点里的名字）"
                )
        if x.verdict == "关系有误":
            valid = {f"R{i + 1}" for i in range(len(issue.rows))}
            if not x.wrong or set(x.wrong) - valid:
                problems.append(f"疑点{x.issue}：关系有误要写明是 {sorted(valid)} 里的哪几条")
    problems += id_problems(
        [(f"疑点{x.issue}", x.note_ids) for x in r.rulings if x.note_ids], material
    )
    return problems[:20]


def rename(conn: psycopg.Connection, old: str, new: str, why: str) -> int:
    """把 old 合并成 new：涉及 old 的每条关系换成 new，和已有的同一条关系合并依据。"""
    rows = conn.execute(
        "SELECT kind, a, b, role, b_sex, note_ids, status, upto_block FROM kinship"
        " WHERE a = %s OR b = %s",
        (old, old),
    ).fetchall()
    for kind, a, b, role, sex, ids, status, upto in rows:
        na, nb = (new if a == old else a), (new if b == old else b)
        if kind == "sibling":
            na, nb = sorted((na, nb))
        conn.execute("DELETE FROM kinship WHERE kind = %s AND a = %s AND b = %s", (kind, a, b))
        if na == nb:
            continue
        conn.execute(
            """
            INSERT INTO kinship (kind, a, b, role, b_sex, note_ids, status, upto_block, review)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (kind, a, b) DO UPDATE
              SET note_ids = ARRAY(SELECT DISTINCT unnest(kinship.note_ids || EXCLUDED.note_ids))
            """,
            (kind, na, nb, role, sex, ids, status, upto, f"由「{old}」合并：{why}"),
        )
    return len(rows)


def apply(conn: psycopg.Connection, issue: Issue, x: Ruling) -> str:
    if x.verdict == "同一人" and x.keep_name and x.drop_name:
        n = rename(conn, x.drop_name, x.keep_name, x.reason)
        return f"合并 {x.drop_name} → {x.keep_name}（{n} 条关系）"
    if x.verdict == "关系有误":
        for label in x.wrong:
            kind, a, b, _ = issue.rows[int(label[1:]) - 1]
            conn.execute(
                "UPDATE kinship SET status = 'rejected', review = %s"
                " WHERE kind = %s AND a = %s AND b = %s",
                (f"复核不采用：{x.reason}", kind, a, b),
            )
        return "不采用 " + "、".join(describe(issue.rows[int(w[1:]) - 1]) for w in x.wrong)
    if x.verdict == "没问题":
        for kind, a, b, _ in issue.rows:
            conn.execute(
                "UPDATE kinship SET review = %s WHERE kind = %s AND a = %s AND b = %s"
                " AND review IS NULL",
                (f"复核没问题：{x.reason}", kind, a, b),
            )
        return "没问题"
    for kind, a, b, _ in issue.rows:
        conn.execute(
            "UPDATE kinship SET review = %s WHERE kind = %s AND a = %s AND b = %s"
            " AND review IS NULL",
            (f"复核查不清：{x.reason}", kind, a, b),
        )
    return "查不清，留给人看"


def review_group(conn: psycopg.Connection, group: list[Issue], model: str | None) -> Rulings:
    seen: dict[int, str] = {}
    pids: set[int] = set()
    return write_until_valid(
        schema=Rulings,
        check=lambda r, m, p: check_rulings(r, m, p, group),
        material=seen,
        seen_pids=pids,
        tools=[notes_tool(conn, seen), *text_tools(conn)],
        submit="submit_rulings",
        description="提交每个疑点的结论（完整的一份）。",
        system=render("write/kinship_review"),
        task="\n".join(i.text() for i in group),
        trace=f"世系·复核 疑点{group[0].no}",
        model=model,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="只列出世系的疑点，不调用模型（复核在流水线里跑）")
    parser.add_argument("reference", help="书友世系表转成的对照清单（json）")
    args = parser.parse_args()
    with connect() as conn:
        issues = suspects(conn, Path(args.reference))
    print(f"疑点 {len(issues)} 个")
    for i in issues:
        print("  " + i.text())


if __name__ == "__main__":
    main()
