"""大事件线（LangGraph）：从笔记里抽改变格局的大事，按先后排成一条线，交给用户审。

    start ─(Send，每份一个)→ extract × N ─全部抽完→ merge_and_order（代码合并）
        ─(Send，每件还没坐标的往事一个)→ anchor × A（查时间坐标）→ anchored
        → pair_up ─(Send)→ same × K（模型判断疑似重复是不是同一件）→ apply_same（再合并、排序）
        ─(Send)→ rank × R（模型分主线 / 次要）→ ranked
        ─有冲突→ (Send) verify × M → report → END
        └没冲突→ report

以事件为单位：书里没有统一纪年，讲述的先后也不是发生的先后（往事多是人物回忆讲出来的）。
先后不让模型拿一句话去比，而是每件往事查出自己的时间坐标，由代码排序：
- extract：笔记按书中先后每 CHUNK 条切一份，并行让模型抽大事（证道、陨落、立国灭国、灭门、大战、
  道统断绝……），每件带依据、涉及谁、在本份哪几件之后、书里给的年数；拿不准先查原文。
- dedupe：同一件事被讲多遍、跨份重复，代码合并（一句话相似或依据重合），依据和关系取并集；
  措辞不同的代码认不出：章节相近、涉及的人重合的几条挑出来，交模型判断。
- anchor：每件往事派一个 Agent，读它自己的依据、搜笔记和原文，查出时间坐标：属于时代框架里
  哪个时代（inferagent/write/chrono.py，用户审定）、书里给的距今年数、书里写明在哪几件往事之后。
  其实是正文里的事的，移进正文线。坐标查一次就存着，增量时只查新来的。
- order：代码排序。「A 在 B 之后」一定照办；其余往事按时代顺序、同时代里按年数（越久越前），
  正文按章节。成环的、写明的先后和时代顺序相反的、年数和排出的先后反了 YEARS_GAP 年以上的、
  正文里关系和章节差得太远的，列为冲突。
- verify：每个冲突派一个 Agent 查这两件事各自的原文出处，查清了定先后，查不清标存疑。
- rank：每件分「主线」「次要」，网页默认只显示主线。
- report：出报告和草稿 JSON。整条跑默认不存库，用户审过再 --store 定稿（或跑时加 --save）。

初次和新章增量走同一条路（--new）：存着的线整条读出来当「旧事件」，只抽存线以后的新笔记；
旧事件之间不再合并（上次判过），新事件并进旧的以旧的为准；已有坐标的不重查，排序每次按坐标
重算；疑似重复、冲突核对只看牵涉新事件的；分档只分新的。跑完存回数据库（旧的备份到
data/backup/），新加的事件带 added（session 名），方便审。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.events --source 情节      只抽「情节事件」笔记（正文里的大事）
    uv run python -m inferagent.write.events --source 往事      只抽「往事历史」笔记（正文以前的事）
    uv run python -m inferagent.write.events                    两类都抽
    uv run python -m inferagent.write.events --resume data/reports/大事件线-….json
                                                                从草稿接着跑（不重抽，只合并、分档、核对）
    uv run python -m inferagent.write.events --store data/reports/大事件线-….json
                                                                审过的草稿存成定稿（不调模型）
    uv run python -m inferagent.write.events --new              新章增量：只处理新笔记、补查没坐标的
                                                                往事，重新排序，存回数据库
"""

from __future__ import annotations

import argparse
import datetime as dt
import heapq
import json
import operator
import pathlib
from collections import defaultdict
from functools import partial
from typing import Annotated, Any, Literal, NotRequired, TypedDict

import psycopg
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE
from inferagent.prompts import render
from inferagent.settings import PROJECT_ROOT, get_settings
from inferagent.write.agent import SESSION, USAGE, Usage, notes_tool, paragraph_texts, text_tools
from inferagent.write.biography import lines
from inferagent.write.chrono import PRESENT, SEQ, UNKNOWN, era_names, framework_text
from inferagent.write.graph import Job, run_writer
from inferagent.write.schema import _similar, evidence_problems, id_problems

REPORTS = PROJECT_ROOT / "data" / "reports"
CHUNK = 700  # 每份多少条笔记
WORKERS = 10  # 同时抽几份
SOURCES = {"往事": "往事历史", "情节": "情节事件"}
SAME = 0.6  # 两件事一句话相似到这个程度算同一件
NEAR = 40  # 疑似重复：章节相差不超过这么多
CLUSTER = 8  # 一组疑似重复最多几条交给模型
RANK_BATCH = 60  # 分档时一次给模型几件
YEARS_GAP = 100  # 两件往事书里给的年数，和排出来的先后反了这么多年以上：交核对
CHECK_MAX = 40  # 一次最多核对多少处冲突（多了只列进报告）
LINE = ("timeline", "大事件线")  # 存在 writeups 里的 (kind, name)：整条线一行
BACKUP = PROJECT_ROOT / "data" / "backup"
FAR = 80  # 「A 在 B 之后」但 A 讲在 B 之前这么多章以上：可疑，交给核对（情节事件里讲述≈发生）

Update = dict[str, Any]
Kind = Literal["证道", "陨落", "立国", "灭国", "灭门", "大战", "道统", "其他"]


# ---------------------------------------------------------------------------
# 结构和检查
# ---------------------------------------------------------------------------


class Event(BaseModel):
    key: str = Field(description="本份里的短编号，如 E1、E2，用来写先后关系")
    text: str = Field(description="一句话，十到四十字，用自己的话写")
    kind: Kind = Field(
        description="证道 / 陨落 / 立国 / 灭国 / 灭门 / 大战 / 道统（断绝、易主）/ 其他"
    )
    who: list[str] = Field(description="涉及的人物、势力、道统（本名），一到六个")
    note_ids: list[int] = Field(description="依据的笔记编号，至少一个")
    pids: list[int] = Field(default_factory=list, description="依据的原文段落号；没有就填空列表")
    after: list[str] = Field(
        default_factory=list,
        description="书里写明它发生在本份哪几件事之后（填那几件的 key）；没有就填空列表",
    )
    after_text: str = Field(
        default="", description="书里写明它在某件**不在本份**的事之后的，用一句话写；没有就填空"
    )
    ago: str = Field(
        default="", description="书里给的年数，如「一千六百多年前」「三年后」；没有就填空"
    )


class Batch(BaseModel):
    events: list[Event] = Field(description="这份笔记里的大事，按发生先后，零到三十件")


def check_batch(b: Batch, material: dict[int, str], seen: set[int]) -> list[str]:
    problems: list[str] = []
    keys = [e.key for e in b.events]
    if len(set(keys)) != len(keys):
        problems.append("key 有重复，每件事一个不同的 key")
    if len(b.events) > 30:
        problems.append(f"最多三十件，现在 {len(b.events)} 件：只收改变格局的大事")
    for e in b.events:
        if not 8 <= len(e.text) <= 40:
            problems.append(f"「{e.text[:20]}」一句话要八到四十字，现在 {len(e.text)} 字")
        if not 1 <= len(e.who) <= 6:
            problems.append(f"「{e.text[:20]}」涉及谁要一到六个，现在 {len(e.who)} 个")
        bad = [k for k in e.after if k not in keys or k == e.key]
        if bad:
            problems.append(f"「{e.text[:20]}」的 after 里 {bad} 不是本份别的事件的 key")
        unseen = sorted(set(e.pids) - seen)
        if unseen:
            problems.append(f"「{e.text[:20]}」的段落 {unseen} 没有查到过")
    problems += id_problems([(e.text, e.note_ids) for e in b.events], material)
    return problems[:20]


class Verdict(BaseModel):
    first: str = Field(description="先发生的那件事的编号（从给的两件里选）")
    second: str = Field(description="后发生的那件事的编号")
    sure: bool = Field(description="原文里查清楚了填 true；查不清、书里说法不一填 false")
    reason: str = Field(description="依据什么判断，一两句话，用自己的话写")
    note_ids: list[int] = Field(default_factory=list, description="依据的笔记编号")
    pids: list[int] = Field(default_factory=list, description="依据的原文段落号（要查过的）")


def check_verdict(
    v: Verdict, material: dict[int, str], seen: set[int], *, pair: set[str]
) -> list[str]:
    problems = []
    if {v.first, v.second} != pair:
        problems.append(f"first、second 只能是 {sorted(pair)} 这两个，且不能相同")
    if v.sure and not v.pids and not v.note_ids:
        problems.append("说查清了，就要给出原文段落号或笔记编号作依据")
    unseen = sorted(set(v.pids) - seen)
    if unseen:
        problems.append(f"段落 {unseen} 没有查到过")
    return problems


class Same(BaseModel):
    groups: list[list[str]] = Field(
        description="同一件事的几组编号，每组两个以上；不是同一件事的不要列；都不是就填空列表"
    )


def check_same(x: Same, material: dict[int, str], seen: set[int], *, ids: set[str]) -> list[str]:
    problems = []
    used: list[str] = [k for g in x.groups for k in g]
    if bad := sorted(set(used) - ids):
        problems.append(f"编号 {bad} 不在这一组里")
    if len(used) != len(set(used)):
        problems.append("同一个编号只能出现在一组里")
    if any(len(g) < 2 for g in x.groups):
        problems.append("每组至少两个编号；单独一件的不用列")
    return problems


Tier = Literal["主线", "次要"]


class Rank(BaseModel):
    id: str = Field(description="事件编号")
    tier: Tier = Field(description="主线 / 次要")


class Ranks(BaseModel):
    items: list[Rank] = Field(description="给的每件事一条，不多不少")


def check_ranks(x: Ranks, material: dict[int, str], seen: set[int], *, ids: set[str]) -> list[str]:
    got = [r.id for r in x.items]
    problems = []
    if missing := sorted(ids - set(got)):
        problems.append(f"漏了 {missing[:10]}{'……' if len(missing) > 10 else ''}，每件都要分档")
    if extra := sorted(set(got) - ids):
        problems.append(f"{extra[:10]} 不在给的事件里")
    if len(got) != len(set(got)):
        problems.append("有编号出现了两次")
    return problems


class Coord(BaseModel):
    era: str = Field(
        description="属于哪个时代：只能从时代框架里选名字；其实是正文里发生的事（"
        "正文已经写到的）填「正文」；哪个时代都放不进填「待定」"
    )
    years: int | None = Field(
        default=None,
        description="书里给了距今年数的，折成整数年（取下限，如「一千六百多年前」填 1600）；"
        "书里没给填 null，不要自己推算",
    )
    ago: str = Field(default="", description="书里年数的原意，如「一千六百多年前」；没有填空")
    after: list[str] = Field(
        default_factory=list,
        description="书里写明它在哪几件往事之后（只能从给的往事编号里选）；没有填空列表",
    )
    note_ids: list[int] = Field(description="坐标的依据笔记编号；没有就填空列表")
    pids: list[int] = Field(
        default_factory=list, description="依据的原文段落号（要查过的）；笔记编号和段落号至少一样"
    )
    why: str = Field(description="坐标的依据，一句话，四十字以内")
    doubt: str = Field(default="", description="拿不准的地方，一句话；没有填空")


WHY_CHARS = 40


def check_coord(
    x: Coord, material: dict[int, str], seen: set[int], *, me: str, others: set[str]
) -> list[str]:
    problems = []
    allowed = {*era_names(), PRESENT, UNKNOWN}
    if x.era not in allowed:
        problems.append(f"era「{x.era}」不在时代框架里；只能填：{'、'.join(sorted(allowed))}")
    if x.years is not None and not 0 <= x.years <= 100_000:
        problems.append(f"years 填的是距今多少年，{x.years} 不对")
    if x.years is not None and not x.ago:
        problems.append("填了 years，就要在 ago 里写明书里的原意（如「一千六百多年前」）")
    if bad := sorted(set(x.after) - others):
        problems.append(f"after 里的 {bad[:8]} 不是给的往事编号")
    if me in x.after:
        problems.append("after 不能写它自己")
    if not x.why.strip() or len(x.why) > WHY_CHARS:
        problems.append(f"why 要写，四十字以内，现在 {len(x.why)} 字")
    problems += evidence_problems([(f"坐标「{x.why[:12]}」", x.note_ids, x.pids)], material, seen)
    return problems[:12]


def apply_coord(e: dict, coord: dict) -> bool:
    """坐标写进事件；era 是「正文」的移进正文线（返回 True）。"""
    e["coord"] = coord
    if coord.get("doubt"):
        e["doubt"] = (e.get("doubt") or "") + coord["doubt"]
    if coord.get("ago") and not e.get("ago"):
        e["ago"] = coord["ago"]
    if coord["era"] == PRESENT:
        e.update(source="情节", recalled=True, after=[])
        return True
    e["after"] = sorted({*e.get("after", []), *coord.get("after", [])})
    return False


# ---------------------------------------------------------------------------
# 合并和排序（纯代码）
# ---------------------------------------------------------------------------


def dedupe(events: list[dict], same: list[list[str]] | None = None) -> list[dict]:
    """同一件事合成一条：一句话相似（SAME）、依据笔记有重合、或模型判定是同一件（same），并到一组。
    合成后的一句话取依据最多的那条；依据、涉及谁、先后关系取并集；merged 记几条合成。
    已经合过的事件可以再合（ids、merged 累加）。
    增量更新时，已存的线上的事件带 old：两件 old 之间不再合（上次已经判过不是同一件），
    新事件并进 old 的，以 old 那条为准（编号、位置不变）。"""
    parent = list(range(len(events)))
    # 含 old 事件的组（按根）；这次重查了坐标的（fresh）可能移进了正文，要和正文事件再判一次
    old = {i for i, e in enumerate(events) if e.get("old") and not e.get("fresh")}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a == b or (a in old and b in old):
            return
        parent[a] = b
        if a in old:
            old.add(b)

    index = {e["id"]: i for i, e in enumerate(events)}
    for group in same or []:
        members = [index[k] for k in group if k in index]
        for a in members[1:]:
            union(a, members[0])
    by_note: dict[int, int] = {}
    for i, e in enumerate(events):
        for n in e["note_ids"]:
            if n in by_note:
                union(i, by_note[n])
            else:
                by_note[n] = i
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            if find(i) != find(j) and _similar(events[i]["text"], events[j]["text"]) >= SAME:
                union(i, j)
    groups: dict[int, list[dict]] = defaultdict(list)
    for i, e in enumerate(events):
        groups[find(i)].append(e)
    out = []
    for members in groups.values():
        head = max(members, key=lambda e: (bool(e.get("old")), len(e["note_ids"])))
        merged = dict(head)
        merged["note_ids"] = sorted({n for e in members for n in e["note_ids"]})
        merged["pids"] = sorted({p for e in members for p in e["pids"]})
        merged["who"] = list(dict.fromkeys(w for e in members for w in e["who"]))
        merged["after"] = sorted({a for e in members for a in e["after"]})
        merged["after_text"] = "；".join(
            dict.fromkeys(e["after_text"] for e in members if e["after_text"])
        )
        merged["ago"] = "；".join(dict.fromkeys(e["ago"] for e in members if e["ago"]))
        merged["ids"] = sorted({k for e in members for k in [e["id"], *e.get("ids", [])]})
        merged["merged"] = sum(e.get("merged", 1) for e in members)  # 几条原始记录合成
        # 正文里发生的事以正文那条为准（回忆里讲到的章节比发生晚）
        body = [e for e in members if e.get("source") == "情节" and not e.get("recalled")]
        if body and not head.get("old"):
            merged["chapter"] = min(e["chapter"] for e in body)
            merged["source"] = "情节"
            merged.pop("recalled", None)
        if not merged.get("coord"):  # 时间坐标：取查过的那条（旧事件优先，head 已是旧的）
            merged["coord"] = next((e["coord"] for e in members if e.get("coord")), None)
        if any(e.get("tier") == "主线" for e in members):
            merged["tier"] = "主线"
        out.append(merged)
    # 先后关系改指向合并后的事件
    owner = {old: m["id"] for m in out for old in m["ids"]}
    for m in out:
        m["after"] = sorted({owner[a] for a in m["after"] if a in owner} - {m["id"]})
    return out


def candidates(events: list[dict]) -> list[list[str]]:
    """疑似重复的几组：章节相差不超过 NEAR、涉及的人有重合（太常见的名字不算），
    而且类别相同或一句话有几分像。每组最多 CLUSTER 条，交模型判断。"""
    counts: dict[str, int] = defaultdict(int)
    for e in events:
        for w in set(e["who"]):
            counts[w] += 1
    common = {w for w, n in counts.items() if n > max(len(events) * 0.1, 15)}
    parent = list(range(len(events)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(events):
        for j in range(i + 1, len(events)):
            b = events[j]
            recalled = a.get("recalled") or b.get("recalled")  # 回忆里讲的，讲到的章节不准
            if not recalled and abs(a["chapter"] - b["chapter"]) > NEAR:
                continue
            if not (set(a["who"]) & set(b["who"])) - common:
                continue
            if a["kind"] == b["kind"] or _similar(a["text"], b["text"]) >= 0.35:
                parent[find(i)] = find(j)
    groups: dict[int, list[str]] = defaultdict(list)
    for i, e in sorted(enumerate(events), key=lambda x: x[1]["chapter"]):
        groups[find(i)].append(e["id"])
    out = []
    for ids in groups.values():
        out += [
            ids[k : k + CLUSTER]
            for k in range(0, len(ids), CLUSTER)
            if len(ids[k : k + CLUSTER]) > 1
        ]
    return out


def order(events: list[dict], verdicts: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """拓扑排序：「A 在 B 之后」= 边 B → A，一定照办；没有先后关系的按坐标排：
    往事在前，按时代框架的顺序（chrono.SEQ），同一时代里书里给了年数的按年数（越久越前）、
    没给的放在后面按讲到的章节；时代待定或没查到坐标的排在往事最后。正文按章节。
    返回（排好的事件, 冲突）。冲突：成环的；正文里关系和章节反差超过 FAR 章的；
    往事里写明的先后和时代顺序相反的；书里年数和排出来的先后反了 YEARS_GAP 年以上的。
    verdicts 是核对结果：查清的按它定先后（去掉相反的边），查不清的那一对去掉关系、标存疑。"""
    by_id = {e["id"]: e for e in events}
    # 核对结果里的编号可能已被合并（旧线上的裁定、上一轮的裁定）：换成合并后的，找不到的不用
    owner = {k: e["id"] for e in events for k in [e["id"], *e.get("ids", [])]}
    verdicts = [
        v | {"first": owner[v["first"]], "second": owner[v["second"]]}
        for v in verdicts or []
        if v["first"] in owner and v["second"] in owner
        and owner[v["first"]] != owner[v["second"]]
    ]  # fmt: skip
    edges = {(b, e["id"]) for e in events for b in e["after"] if b in by_id}
    for v in verdicts:
        pair = {(v["first"], v["second"]), (v["second"], v["first"])}
        edges -= pair
        if v["sure"]:
            edges.add((v["first"], v["second"]))
        else:
            for k in (v["first"], v["second"]):
                if k in by_id:
                    by_id[k]["doubt"] = by_id[k].get("doubt", "") + v["reason"]
    checked = {frozenset((v["first"], v["second"])) for v in verdicts}
    conflicts = [
        {"before": b, "after": a, "why": "讲述的章节和先后差得太远"}
        for b, a in edges
        if frozenset((b, a)) not in checked
        # 往事是回忆，讲述的先后本来就不是发生的先后，只对正文（情节）查
        and by_id[a].get("source") == by_id[b].get("source") == "情节"
        and by_id[a]["chapter"] + FAR < by_id[b]["chapter"]
    ]
    succ: dict[str, list[str]] = defaultdict(list)
    indeg = dict.fromkeys(by_id, 0)
    for b, a in edges:
        succ[b].append(a)
        indeg[a] += 1

    def seq(e: dict) -> int:
        return SEQ.get((e.get("coord") or {}).get("era", ""), len(SEQ))

    def key(k: str) -> tuple:
        e = by_id[k]
        if e.get("source") != "往事":
            return (1, 0, 0, e["chapter"], k)
        years = (e.get("coord") or {}).get("years")
        return (0, seq(e), -years if years is not None else 1, e["chapter"], k)

    past = [k for k in by_id if by_id[k].get("source") == "往事"]
    conflicts += [
        {"before": b, "after": a, "why": "写明的先后和时代框架的顺序相反"}
        for b, a in edges
        if frozenset((b, a)) not in checked
        and by_id[a].get("source") == by_id[b].get("source") == "往事"
        and seq(by_id[a]) < seq(by_id[b]) < len(SEQ)
    ]

    heap = [key(k) for k, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        *_, k = heapq.heappop(heap)
        out.append(by_id[k])
        for a in succ[k]:
            indeg[a] -= 1
            if indeg[a] == 0:
                heapq.heappush(heap, key(a))
    stuck = [k for k, d in indeg.items() if d > 0]  # 成环的
    if stuck:
        ring = {(b, a) for b, a in edges if b in stuck and a in stuck}
        conflicts += [
            {"before": b, "after": a, "why": "先后关系成环"}
            for b, a in ring
            if frozenset((b, a)) not in checked
        ]
        out += sorted((by_id[k] for k in stuck), key=lambda e: e["chapter"])
    # 书里年数和排出来的先后对不上：a 排在 b 前面，b 却说得更久远
    rank = {e["id"]: i for i, e in enumerate(out)}
    dated = [k for k in past if (by_id[k].get("coord") or {}).get("years") is not None]
    for a in dated:
        for b in dated:
            ya, yb = by_id[a]["coord"]["years"], by_id[b]["coord"]["years"]
            if (
                rank[a] < rank[b]
                and yb - ya > YEARS_GAP
                and frozenset((a, b)) not in checked
                and (a, b) not in edges  # 书里写明 a 在 b 之前的，以写明的为准
            ):
                conflicts.append({"before": b, "after": a, "why": "书里年数和时代顺序矛盾"})
    return out, conflicts


# ---------------------------------------------------------------------------
# 流水线
# ---------------------------------------------------------------------------


def _rows(
    conn: psycopg.Connection, kinds: list[str] | None = None, ids: list[int] | None = None
) -> list:
    where, args = ("i.kind = ANY(%s)", (kinds,)) if ids is None else ("i.id = ANY(%s)", (ids,))
    return conn.execute(
        f"""
        SELECT i.id, (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1]),
               i.kind, i.speaker_type, i.speaker_name, i.content
          FROM note_items i WHERE {where}
         ORDER BY i.block_no, i.ordinal
        """,
        args,
    ).fetchall()


def load_line(conn: psycopg.Connection) -> tuple[dict, int, Any] | None:
    """存着的线：(内容 {events, verdicts}, 读到第几块, 存的时间)；还没存过返回 None。"""
    row = conn.execute(
        "SELECT content, upto_block, created_at FROM writeups WHERE kind = %s AND name = %s", LINE
    ).fetchone()
    return (row[0], row[1], row[2]) if row else None


def save_line(
    conn: psycopg.Connection, events: list[dict], verdicts: list[dict], upto: int, model: str
) -> pathlib.Path | None:
    """整条线存进 writeups（覆盖）；覆盖前把旧的备份到 data/backup/，返回备份路径。"""
    backup = None
    if old := load_line(conn):
        BACKUP.mkdir(parents=True, exist_ok=True)
        backup = BACKUP / dt.datetime.now().strftime("大事件线-%Y%m%d-%H%M%S.json")
        backup.write_text(
            json.dumps(old[0] | {"upto": old[1]}, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    clean = [{k: v for k, v in e.items() if k not in ("old", "fresh")} for e in events]
    conn.execute(
        """
        INSERT INTO writeups (kind, name, content, upto_block, model)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (kind, name) DO UPDATE
          SET content = EXCLUDED.content, upto_block = EXCLUDED.upto_block,
              model = EXCLUDED.model, created_at = now()
        """,
        (*LINE, Jsonb({"events": clean, "verdicts": verdicts}), upto, model),
    )
    return backup


def save_coords(conn: psycopg.Connection, coords: dict[str, dict]) -> int:
    """只把查到的时间坐标写进存着的线（按编号对上，排序和别的都不动），返回写了几件。"""
    stored = load_line(conn)
    if stored is None:
        return 0
    content = stored[0]
    n = 0
    for e in content["events"]:
        for k in [e["id"], *e.get("ids", [])]:
            if k in coords:
                e["coord"] = coords[k]
                n += 1
                break
    conn.execute(
        "UPDATE writeups SET content = %s WHERE kind = %s AND name = %s", (Jsonb(content), *LINE)
    )
    return n


def _new_ids(conn: psycopg.Connection, upto: int, since: Any) -> dict[str, list[int]]:
    """存线以后的新笔记（块号更大，或旧块重写过），按来源分。"""
    out: dict[str, list[int]] = {}
    for s, kind in SOURCES.items():
        rows = conn.execute(
            """
            SELECT i.id FROM note_items i JOIN block_notes b ON b.block_no = i.block_no
             WHERE i.kind = %s AND (i.block_no > %s OR b.created_at > %s)
             ORDER BY i.block_no, i.ordinal
            """,
            (kind, upto, since),
        ).fetchall()
        out[s] = [r[0] for r in rows]
    return out


def _upto(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT coalesce(max(block_no), 0) FROM block_notes").fetchone()
    return row[0] if row else 0


class EventInput(TypedDict):
    sources: NotRequired[list[str]]  # 往事 / 情节
    resume: NotRequired[list[str]]  # 从这几份草稿 JSON 接着跑（不重抽）
    incremental: NotRequired[bool]  # 只抽存线以后的新笔记，并进存着的线，再存回去
    save: NotRequired[bool]  # 整条跑完存进数据库（增量模式总是存）
    model: NotRequired[str]
    session_id: NotRequired[str]


class EventState(EventInput):
    chunks: list[dict]  # {kind, ids}
    raw: Annotated[list[dict], operator.add]  # 抽出来的事件（带全局编号 id、章节）
    failed: Annotated[list[str], operator.add]
    events: list[dict]
    clusters: list[list[str]]  # 疑似重复，交模型判断
    same: Annotated[list[list[str]], operator.add]  # 模型判定的同一件事
    tiers: Annotated[list[dict], operator.add]  # {id, tier}
    conflicts: list[dict]
    dropped: list[dict]  # 往事里其实是正文的事，移进正文线（报告里列出）
    coords: Annotated[list[dict], operator.add]  # 查到的时间坐标：{id, coord | None, failed}
    verdicts: Annotated[list[dict], operator.add]
    upto: int  # 这次读到第几块


class ChunkTask(TypedDict):
    no: int
    total: int
    kind: str
    ids: list[int]
    model: str
    tag: str  # 编号前缀：增量时加「新<块号>·」，不和存着的编号撞


class ListTask(TypedDict):
    events: list[dict]
    model: str


class AnchorTask(TypedDict):
    event: dict
    others: str  # 别的往事：「编号｜一句话」，一行一件（写 after 用）
    ids: list[str]
    model: str


class VerifyTask(TypedDict):
    conflict: dict
    a: dict
    b: dict
    model: str


def _model(state: Any) -> str:
    return state.get("model") or get_settings().notes_model


def _own_usage(fn):
    """每个并行任务单独记用量，做完合到总数里。"""

    def wrapped(task: Any) -> Update:
        total = USAGE.get()
        mine = Usage()
        token = USAGE.set(mine)
        try:
            return fn(task, mine)
        finally:
            USAGE.reset(token)
            if total is not None:
                total.merge(mine)

    return wrapped


def start(state: EventState) -> Update:
    if state.get("incremental"):
        return _start_incremental(state)
    if resume := state.get("resume"):
        raw = []
        for path in resume:
            raw += json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["events"]
        for e in raw:  # 旧草稿里的排序结果不要
            e.pop("pos", None)
        print(f"从草稿接着跑：{len(raw)} 件", flush=True)
        with connect() as conn:
            upto = _upto(conn)  # 草稿里没记，按现在的算（存之前要确认草稿是按全部笔记抽的）
        return {
            "chunks": [],
            "raw": raw,
            "events": [],
            "conflicts": [],
            "dropped": [],
            "upto": upto,
        }
    sources = state.get("sources") or list(SOURCES)
    chunks = []
    with connect() as conn:
        upto = _upto(conn)
        for s in sources:
            ids = [r[0] for r in _rows(conn, [SOURCES[s]])]
            chunks += [{"kind": s, "ids": ids[i : i + CHUNK]} for i in range(0, len(ids), CHUNK)]
    print(f"{'、'.join(sources)}：分 {len(chunks)} 份并行抽", flush=True)
    return {"chunks": chunks, "events": [], "conflicts": [], "dropped": [], "upto": upto}


def _start_incremental(state: EventState) -> Update:
    """存着的线当 old 事件，原样进合并；只抽新笔记。旧的核对结果照用（report 里排序用）。"""
    with connect() as conn:
        stored = load_line(conn)
        if stored is None:
            raise RuntimeError("还没存过大事件线：先整条跑一遍并 --save（或 --store 草稿）")
        content, upto, since = stored
        new = _new_ids(conn, upto, since)
        now = _upto(conn)
    old = [e | {"old": True} for e in content["events"]]
    for e in old:  # 上次查坐标判成「其实是正文」、还没移的：移进正文线，再和正文事件判重
        if e.get("source") == "往事" and (e.get("coord") or {}).get("era") == PRESENT:
            e.update(source="情节", recalled=True, after=[], fresh=True)
    chunks = [
        {"kind": s, "ids": ids[i : i + CHUNK]}
        for s, ids in new.items()
        for i in range(0, len(ids), CHUNK)
    ]
    count = "、".join(f"{s} {len(ids)} 条" for s, ids in new.items())
    print(f"存着的线 {len(old)} 件（读到第 {upto} 块）；新笔记：{count}", flush=True)
    return {
        "chunks": chunks,
        "raw": old,
        "events": [],
        "conflicts": [],
        "dropped": [],
        "verdicts": content.get("verdicts") or [],
        "upto": now,
    }


def fan_extract(state: EventState) -> list[Send] | str:
    if not state["chunks"]:
        return "merge_and_order"  # 从草稿接着跑
    total = len(state["chunks"])
    return [
        Send(
            "extract",
            {
                "no": i + 1,
                "total": total,
                "kind": c["kind"],
                "ids": c["ids"],
                "model": _model(state),
                "tag": f"新{state['upto']}·" if state.get("incremental") else "",
            },
        )
        for i, c in enumerate(state["chunks"])
    ]


@_own_usage
def extract(task: ChunkTask, mine: Usage) -> Update:
    with connect() as conn:
        rows = _rows(conn, ids=task["ids"])
        material = {r[0]: r[3] for r in rows}
        chapters = {r[0]: r[1] for r in rows}
        job = Job(
            schema=Batch,
            check=check_batch,
            submit="submit_events",
            description="提交这份笔记里的大事。",
            tools=[notes_tool(conn, material), *text_tools(conn)],
            model=task["model"],
            originals=paragraph_texts(conn),
        )
        known = [c for c in chapters.values() if c]
        out = run_writer(
            job,
            system=render("write/events_system"),
            task=render(
                "write/events_chunk",
                no=task["no"],
                total=task["total"],
                source=SOURCES[task["kind"]],
                hint="正文里发生的事，讲到的章节大体就是发生的先后"
                if task["kind"] == "情节"
                else "人物回忆的旧事，讲到的章节不是发生的先后，先后要看书里怎么说",
                first=min(known),
                last=max(known),
                count=len(rows),
                material=lines(rows),
            ),
            trace=f"大事件 {task['kind']} 第{task['no']}份",
            material=material,
            chapters=chapters,
        )
    if out.result is None:
        print(f"  ✗ 第 {task['no']} 份没抽成：{out.failed}", flush=True)
        return {"failed": [f"第 {task['no']} 份（{task['kind']}）：{out.failed}"]}
    batch = Batch.model_validate(out.result.model_dump())
    prefix = f"{task.get('tag', '')}{task['kind']}{task['no']}-"
    raw = []
    for e in batch.events:
        d = e.model_dump()
        d["id"] = prefix + e.key
        d["after"] = [prefix + k for k in e.after]
        d["source"] = task["kind"]
        d["chapter"] = min((out.chapters.get(n) or 10**6) for n in e.note_ids)
        raw.append(d)
    print(f"  ✓ 第 {task['no']} 份（{task['kind']}）：{len(raw)} 件。{mine.text()}", flush=True)
    return {"raw": raw}


def merge_and_order(state: EventState) -> Update:
    events = dedupe(state["raw"])
    print(f"  代码合并：{len(state['raw'])} 条 → {len(events)} 件", flush=True)
    return {"events": events}


def fan_anchor(state: EventState) -> list[Send] | str:
    """还没有时间坐标的往事，每件派一个 Agent 去查坐标（初次是全部，增量时只有新来的）。"""
    past = [e for e in state["events"] if e.get("source") == "往事"]
    todo = [e for e in past if not e.get("coord")]
    if not todo:
        return "anchored"
    others = "\n".join(f"{e['id']}｜{e['text']}" for e in past)
    ids = [e["id"] for e in past]
    return [
        Send("anchor", {"event": e, "others": others, "ids": ids, "model": _model(state)})
        for e in todo
    ]


@_own_usage
def anchor(task: AnchorTask, mine: Usage) -> Update:
    e = task["event"]
    with connect() as conn:
        rows = _rows(conn, ids=e["note_ids"])
        material = {r[0]: r[3] for r in rows}
        job = Job(
            schema=Coord,
            check=partial(check_coord, me=e["id"], others=set(task["ids"]) - {e["id"]}),
            submit="submit_coord",
            description="提交这件往事的时间坐标。",
            tools=[notes_tool(conn, material), *text_tools(conn)],
            model=task["model"],
        )
        out = run_writer(
            job,
            system=render("write/events_system"),
            task=render(
                "write/events_anchor",
                id=e["id"],
                text=e["text"],
                kind=e["kind"],
                who="、".join(e["who"]),
                ago=e.get("ago") or "（无）",
                after_text=e.get("after_text") or "（无）",
                framework=framework_text(),
                others=task["others"],
                material=lines(rows),
            ),
            trace=f"大事件 坐标 {e['id']}",
            material=material,
        )
    if out.result is None:
        print(f"  ✗ {e['text'][:14]} 坐标没查成：{out.failed}", flush=True)
        return {"coords": [{"id": e["id"], "coord": None, "failed": out.failed}]}
    coord = Coord.model_validate(out.result.model_dump()).model_dump()
    years = f"，约 {coord['years']} 年前" if coord["years"] is not None else ""
    print(f"  ✓ {e['text'][:14]}：{coord['era']}{years}。{mine.text()}", flush=True)
    return {"coords": [{"id": e["id"], "coord": coord}]}


def anchored(state: EventState) -> Update:
    """坐标写进事件：era 是「正文」的移进正文线（下一步和正文事件一起判重）；
    没查成的记为待定、标存疑，排在往事最后，下次再跑还会重查。"""
    by_id = {e["id"]: e for e in state["events"]}
    moved = []
    for c in state.get("coords") or []:
        e = by_id.get(c["id"])
        if e is None:
            continue
        if c["coord"] is None:
            e["doubt"] = (e.get("doubt") or "") + "时间坐标没查成。"
            continue
        e["fresh"] = True  # 这次查了坐标：判重、核对冲突都要算上它
        if apply_coord(e, c["coord"]):
            moved.append(e)
    eras = defaultdict(int)
    for e in state["events"]:
        if e.get("source") == "往事":
            eras[(e.get("coord") or {}).get("era", UNKNOWN)] += 1
    shown = "、".join(f"{k} {v}" for k, v in sorted(eras.items(), key=lambda x: SEQ.get(x[0], 99)))
    print(f"  坐标：往事 {sum(eras.values())} 件（{shown}），移进正文 {len(moved)} 件", flush=True)
    found = {c["id"]: c["coord"] for c in state.get("coords") or [] if c["coord"]}
    if found and state.get("incremental"):  # 当场存回库里：后面哪步崩了，重跑也不用再花钱重查
        with connect() as conn:
            n = save_coords(conn, found)
            conn.commit()
        print(f"  坐标已存进数据库：{n} 件", flush=True)
    return {"events": state["events"], "dropped": moved}


def pair_up(state: EventState) -> Update:
    clusters = candidates(state["events"])
    if state.get("incremental"):  # 只判断有新事件的组；两件旧的上次判过了
        old = {e["id"] for e in state["events"] if e.get("old") and not e.get("fresh")}
        clusters = [c for c in clusters if set(c) - old]
    print(f"  疑似重复 {len(clusters)} 组交模型判断", flush=True)
    return {"clusters": clusters}


def _brief(events: list[dict]) -> str:
    return "\n".join(
        f"{e['id']}｜第{e['chapter']}章｜{e['kind']}｜{e['text']}｜{'、'.join(e['who'])}"
        for e in events
    )


def fan_same(state: EventState) -> list[Send] | str:
    if not state["clusters"]:
        return "apply_same"
    by_id = {e["id"]: e for e in state["events"]}
    return [
        Send("same", {"events": [by_id[k] for k in c], "model": _model(state)})
        for c in state["clusters"]
    ]


@_own_usage
def same(task: ListTask, mine: Usage) -> Update:
    events = task["events"]
    ids = {e["id"] for e in events}
    with connect() as conn:
        rows = _rows(conn, ids=sorted({n for e in events for n in e["note_ids"]}))
        material = {r[0]: r[3] for r in rows}
        job = Job(
            schema=Same,
            check=partial(check_same, ids=ids),
            submit="submit_same",
            description="提交哪几件是同一件事。",
            tools=[notes_tool(conn, material), *text_tools(conn)],
            model=task["model"],
        )
        out = run_writer(
            job,
            system=render("write/events_system"),
            task=render("write/events_same", events=_brief(events), material=lines(rows)),
            trace="大事件 合并判断",
            material=material,
        )
    if out.result is None:
        return {"same": []}
    groups = Same.model_validate(out.result.model_dump()).groups
    return {"same": groups}


def apply_same(state: EventState) -> Update:
    events = dedupe(state["events"], state.get("same") or [])
    ordered, conflicts = order(events)
    if state.get("incremental"):  # 只核对牵涉新事件的；旧的上次核对过
        old = {e["id"] for e in events if e.get("old") and not e.get("fresh")}
        conflicts = [c for c in conflicts if {c["before"], c["after"]} - old]
    conflicts = conflicts[:CHECK_MAX]
    print(
        f"  模型合并：{len(state['events'])} → {len(events)} 件；冲突 {len(conflicts)} 处",
        flush=True,
    )
    return {"events": ordered, "conflicts": conflicts}


def fan_rank(state: EventState) -> list[Send] | str:
    ev = [e for e in state["events"] if not e.get("tier")]  # 草稿里分过档的不再分
    if not ev:
        return "ranked"
    return [
        Send("rank", {"events": ev[k : k + RANK_BATCH], "model": _model(state)})
        for k in range(0, len(ev), RANK_BATCH)
    ]


@_own_usage
def rank(task: ListTask, mine: Usage) -> Update:
    events = task["events"]
    job = Job(
        schema=Ranks,
        check=partial(check_ranks, ids={e["id"] for e in events}),
        submit="submit_ranks",
        description="提交每件事的分档。",
        model=task["model"],
    )
    out = run_writer(
        job,
        system=render("write/events_system"),
        task=render("write/events_rank", events=_brief(events)),
        trace="大事件 分档",
        material={},
    )
    if out.result is None:
        return {"tiers": []}
    return {"tiers": [r.model_dump() for r in Ranks.model_validate(out.result.model_dump()).items]}


def ranked(state: EventState) -> Update:
    tiers = {t["id"]: t["tier"] for t in state.get("tiers") or []}
    events = [e | {"tier": tiers.get(e["id"]) or e.get("tier") or "次要"} for e in state["events"]]
    main = sum(e["tier"] == "主线" for e in events)
    print(f"  分档：主线 {main} 件，次要 {len(events) - main} 件", flush=True)
    return {"events": events}


def fan_verify(state: EventState) -> list[Send] | str:
    if not state["conflicts"]:
        return "report"
    by_id = {e["id"]: e for e in state["events"]}
    return [
        Send(
            "verify",
            {
                "conflict": c,
                "a": by_id[c["before"]],
                "b": by_id[c["after"]],
                "model": _model(state),
            },
        )
        for c in state["conflicts"]
    ]


@_own_usage
def verify(task: VerifyTask, mine: Usage) -> Update:
    a, b = task["a"], task["b"]
    with connect() as conn:
        rows = _rows(conn, ids=sorted({*a["note_ids"], *b["note_ids"]}))
        material = {r[0]: r[3] for r in rows}

        def check(v: Verdict, m: dict[int, str], seen: set[int]) -> list[str]:
            return check_verdict(v, m, seen, pair={a["id"], b["id"]})

        job = Job(
            schema=Verdict,
            check=check,
            submit="submit_verdict",
            description="提交核对结果。",
            tools=[notes_tool(conn, material), *text_tools(conn)],
            model=task["model"],
        )
        out = run_writer(
            job,
            system=render("write/events_system"),
            task=render(
                "write/events_verify",
                a_id=a["id"],
                a_text=a["text"],
                a_chapter=a["chapter"],
                b_id=b["id"],
                b_text=b["text"],
                b_chapter=b["chapter"],
                why=task["conflict"]["why"],
                material=lines(rows),
            ),
            trace=f"大事件 核对 {a['id']} {b['id']}",
            material=material,
        )
    if out.result is None:
        verdict = {
            "first": a["id"],
            "second": b["id"],
            "sure": False,
            "reason": f"核对没成：{out.failed}",
        }
    else:
        verdict = Verdict.model_validate(out.result.model_dump()).model_dump()
    mark = "✓" if verdict["sure"] else "?"
    print(
        f"  {mark} 核对 {a['text'][:12]} / {b['text'][:12]}：{verdict['reason'][:40]}。"
        f"{mine.text()}",
        flush=True,
    )
    return {"verdicts": [verdict]}


def report(state: EventState) -> Update:
    events, _ = order(state["events"], state.get("verdicts") or [])
    session = state.get("session_id") or "大事件线"
    parts = [
        f"# 大事件线（草稿，待审）{session}",
        "",
        f"抽出 {len(state['raw'])} 条，合并成 {len(events)} 件"
        f"（★ 主线 {sum(e.get('tier') == '主线' for e in events)} 件）；"
        f"核对冲突 {len(state.get('verdicts') or [])} 处。",
        *(f"- 没抽成：{f}" for f in state.get("failed") or []),
        "",
    ]
    if state.get("dropped"):
        parts += [
            f"往事里其实是正文的事 {len(state['dropped'])} 件，移进正文线（和正文事件一起判重）："
            + "；".join(e["text"][:16] for e in state["dropped"]),
            "",
        ]
    if state.get("incremental"):
        for e in events:
            if not e.get("old"):
                e.setdefault("added", session)  # 这次新加的：网页和下次审稿时能挑出来
        added = [e for e in events if e.get("added") == session]
        parts += [f"## 这次新加 {len(added)} 件", "", *(f"- {e['text']}" for e in added), ""]
    source, era = None, None
    for k, e in enumerate(events, 1):
        if e.get("source") != source:
            source = e.get("source")
            parts += ["", f"## {'正文以前（往事）' if source == '往事' else '正文'}", ""]
        coord = e.get("coord") or {}
        if source == "往事" and coord.get("era", UNKNOWN) != era:
            era = coord.get("era", UNKNOWN)
            parts += ["", f"### {era}", ""]
        extra = []
        if e["merged"] > 1:
            extra.append(f"{e['merged']} 条合成")
        if e["ago"]:
            extra.append(e["ago"])
        tail = f"（{'；'.join(extra)}）" if extra else ""
        parts.append(
            f"{k}. 【{e['kind']}】{e['text']}{tail} — 第{e['chapter']}章；{'、'.join(e['who'])}"
        )
        if e["after_text"]:
            parts.append(f"   - 书里说在其后：{e['after_text']}")
        if source == "往事" and coord.get("why"):
            parts.append(f"   - 坐标依据：{coord['why']}")
        if e.get("doubt"):
            parts.append(f"   - 存疑：{e['doubt']}")
        if e.get("added"):
            parts.append(f"   - 新加：{e['added']}")
    if state.get("verdicts"):
        parts += ["", "## 核对结果", ""]
        by_id = {e["id"]: e for e in events}
        for v in state["verdicts"]:
            f, s = by_id.get(v["first"], {}), by_id.get(v["second"], {})
            mark = "查清" if v["sure"] else "存疑"
            parts.append(
                f"- 【{mark}】{f.get('text', v['first'])} → {s.get('text', v['second'])}："
                f"{v['reason']}"
            )
    u = USAGE.get()
    parts += ["", f"用量：{(u or Usage()).text()}"]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{session}.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    (REPORTS / f"{session}.json").write_text(
        json.dumps(
            {"events": events, "verdicts": state.get("verdicts") or []},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"\n报告：data/reports/{session}.md", flush=True)
    if state.get("incremental") or state.get("save"):
        if state.get("failed"):
            print("有份没抽成，不存库（修好再跑）", flush=True)
            return {}
        with connect() as conn:
            backup = save_line(
                conn, events, state.get("verdicts") or [], state["upto"], _model(state)
            )
            conn.commit()
        print(
            f"已存进数据库：{len(events)} 件，读到第 {state['upto']} 块"
            + (f"；旧的备份在 {backup}" if backup else ""),
            flush=True,
        )
    return {}


def build_events():
    g = StateGraph(EventState, input_schema=EventInput)
    g.add_node("start", start)
    g.add_node("extract", extract)  # type: ignore[arg-type]  # Send 传的是 ChunkTask
    g.add_node("merge_and_order", merge_and_order)
    g.add_node("same", same)  # type: ignore[arg-type]  # Send 传的是 ListTask
    g.add_node("apply_same", apply_same)
    g.add_node("rank", rank)  # type: ignore[arg-type]  # Send 传的是 ListTask
    g.add_node("ranked", ranked)
    g.add_node("anchor", anchor)  # type: ignore[arg-type]  # Send 传的是 AnchorTask
    g.add_node("anchored", anchored)
    g.add_node("pair_up", pair_up)
    g.add_node("verify", verify)  # type: ignore[arg-type]  # Send 传的是 VerifyTask
    g.add_node("report", report)
    g.add_edge(START, "start")
    g.add_conditional_edges("start", fan_extract, ["extract", "merge_and_order"])
    g.add_edge("extract", "merge_and_order")  # 全部抽完才合并
    # 往事先查时间坐标（只查还没有坐标的），移进正文的再一起判重
    g.add_conditional_edges("merge_and_order", fan_anchor, ["anchor", "anchored"])
    g.add_edge("anchor", "anchored")  # 全部查完才写回
    g.add_edge("anchored", "pair_up")
    g.add_conditional_edges("pair_up", fan_same, ["same", "apply_same"])
    g.add_edge("same", "apply_same")  # 几组都判断完才再合并
    g.add_conditional_edges("apply_same", fan_rank, ["rank", "ranked"])
    g.add_edge("rank", "ranked")
    g.add_conditional_edges("ranked", fan_verify, ["verify", "report"])
    g.add_edge("verify", "report")
    g.add_edge("report", END)
    return g.compile()


# LangGraph Studio 读取的就是这个对象（见 langgraph.json）
graph = build_events()


def store(path: str) -> None:
    """审过的草稿存成定稿。草稿里没记读到第几块，按现在的算：要确认草稿是按全部笔记抽的。"""
    draft = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    with connect() as conn:
        upto = _upto(conn)
        backup = save_line(conn, draft["events"], draft.get("verdicts") or [], upto, "草稿")
        conn.commit()
    print(
        f"已存进数据库：{len(draft['events'])} 件，读到第 {upto} 块"
        + (f"；旧的备份在 {backup}" if backup else "")
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="大事件线：并行抽大事 → 合并 → 排序 → 核对冲突 → 报告"
    )
    parser.add_argument(
        "--source", choices=list(SOURCES), action="append", help="只抽哪类笔记（可给多次）"
    )
    parser.add_argument(
        "--workers", type=int, default=WORKERS, help=f"同时抽几份（默认 {WORKERS}）"
    )
    parser.add_argument("--model", help="默认用 NOTES_MODEL")
    parser.add_argument(
        "--resume", action="append", help="从这份草稿 JSON 接着跑（不重抽；可给多份，合成一条线）"
    )
    parser.add_argument(
        "--new", action="store_true", help="增量：只抽存线以后的新笔记，并进存着的线，存回去"
    )
    parser.add_argument("--save", action="store_true", help="跑完把整条线存进数据库（覆盖）")
    parser.add_argument("--store", help="不调模型，直接把这份审过的草稿 JSON 存进数据库")
    args = parser.parse_args()
    if args.store:
        store(args.store)
        return
    session = dt.datetime.now().strftime("大事件线-%Y%m%d-%H%M%S")
    state: EventInput = {"session_id": session, "sources": args.source or list(SOURCES)}
    if args.new:
        state["incremental"] = True
    if args.save:
        state["save"] = True
    if args.resume:
        state["resume"] = args.resume
    if args.model:
        state["model"] = args.model
    total = Usage()
    tokens = (SESSION.set(session), USAGE.set(total))
    print(f"开始（Langfuse session：{session}，同时 {args.workers} 份）", flush=True)
    try:
        graph.invoke(state, {"recursion_limit": 1_000, "max_concurrency": args.workers})
    finally:
        print(f"合计：{total.text()}", flush=True)
        USAGE.reset(tokens[1])
        SESSION.reset(tokens[0])
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
