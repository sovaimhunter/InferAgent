"""词头表流水线（LangGraph）：收集候选词头 → 模型几十个一组判断类型、认别名 → 合并 → 存表 → 报告。

    start → collect → classify → merge → save → report → END

词头是书里值得单独写一页的东西（人物、势力、道统、神通……）。列传、势力志、道论讲解以后都从这张表
取名单，正文里出现词头或别名就自动加链接。候选按规则收集（人物表、『』【】括起来的词、像势力名的词），
判断交给撰写子图（可以查笔记、搜原文），代码检查依据、合并同名。判断过的名字记在 headword_names 里，
再跑只处理新候选；一组判断不成只记进报告，下次再跑会重新收集到它们。
存进去的都是 pending（待核），用户看过报告后用 --approve / --reject 改状态。
流程图：docs/流水线.drawio 的「词头表」页。整次运行是 Langfuse 的一个 session。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.headwords                 整条跑一遍
    uv run python -m inferagent.write.headwords --groups 2      只判断前 2 组（试跑）
    uv run python -m inferagent.write.headwords --approve-type 人物 势力
    uv run python -m inferagent.write.headwords --reject 一道 两家
"""

from __future__ import annotations

import argparse
import contextvars
import datetime as dt
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from typing import Any, Literal, NotRequired, TypedDict

import psycopg
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE
from inferagent.prompts import render
from inferagent.settings import PROJECT_ROOT, get_settings
from inferagent.write.agent import SESSION, USAGE, Usage, notes_tool, text_tools
from inferagent.write.faction import FACTIONS
from inferagent.write.graph import Job, run_writer

PERSON_MIN = 20  # 人物表里笔记至少这么多条才收
MARK_MIN = 10  # 『』【】括起来的词，至少出现在这么多条笔记里
LINEAGE_MIN = 2  # 道统名（某玄、某道轨），至少出现在这么多条笔记里
LINEAGE_ROOTS: tuple[str, ...] = ()
FACTION_MIN = 20  # 像势力名的词，至少出现在这么多条笔记里
GROUP = 30  # 一组交给模型判断几个
SAMPLES = 3  # 每个候选附几条样例笔记
REASON_CHARS = 40
REPORTS = PROJECT_ROOT / "data" / "reports"

Type = Literal["人物", "势力", "道统", "德", "神通", "法宝", "地点", "概念", "不收"]
TYPES: tuple[str, ...] = ("人物", "势力", "道统", "德", "神通", "法宝", "地点", "概念", "不收")
SHOWN = {
    "道统": "道统（传承）",
    "德": "德（设定分类）",
    "神通": "神通·仙基·功法",
    "法宝": "法宝·丹药·灵物",
    "概念": "境界·概念",
}

# 道统名：「某玄」后面跟着道统、一脉、一道这类字的，和「某某道轨」
_LINEAGE_LIKE = r"([一-龥]玄)(?=道统|一脉|一道|之道|道藏)|([一-龥]{2}道轨)"

# 像势力名：以这些字结尾的 2–5 字词。开头是数量词、代词的（一道、两家、自家、诸家）直接丢掉。
_FACTION_LIKE = r"[一-龥]{1,4}(?:宗|门|家|观|寺|宫|府|殿|谷|道|派|阁|楼|国|朝)"
_NOT_NAME = r"^[一二三四五六七八九十两诸此是的自那这各其本该万百千几数众某全]|突破|之"

Update = dict[str, Any]


# ---------------------------------------------------------------------------
# 模型提交的结构，和代码检查
# ---------------------------------------------------------------------------


class Judgment(BaseModel):
    name: str = Field(description="候选原样")
    type: Type = Field(description="类型，只能选一个")
    canonical: str = Field(description="正名；候选本身就是正名时填它自己")
    aliases: list[str] = Field(description="别名（不含正名）；没有就空列表")
    lineage: str | None = Field(
        description="势力修哪一德、承哪一道统（笔记写明了才填），其余类型填 null"
    )
    reason: str = Field(description=f"一句话理由，{REASON_CHARS} 字以内")
    note_ids: list[int] = Field(description="依据的笔记编号（样例或查到的「#编号」）")
    pids: list[int] = Field(description="依据的原文段落号（查到过的「段落 编号」）")


class Judgments(BaseModel):
    items: list[Judgment] = Field(description="这一组每个候选一条，不多不少")


def check_judgments(
    j: Judgments,
    material: dict[int, str],
    seen_pids: set[int],
    *,
    names: list[str],
    texts: Any,  # (笔记编号, 段落号) → 这些笔记和段落的文字
) -> list[str]:
    problems: list[str] = []
    got = Counter(x.name for x in j.items)
    missing = [n for n in names if n not in got]
    extra = [n for n in got if n not in names]
    twice = [n for n, c in got.items() if c > 1]
    if missing:
        problems.append(f"这些候选没有判断：{'、'.join(missing)}")
    if extra:
        problems.append(f"这些不是这一组的候选，name 要照抄候选原样：{'、'.join(extra)}")
    if twice:
        problems.append(f"这些候选判断了不止一次：{'、'.join(twice)}")
    for x in j.items:
        who = f"「{x.name}」"
        if len(x.reason) > REASON_CHARS:
            problems.append(f"{who}理由要在 {REASON_CHARS} 字以内，现在 {len(x.reason)} 字")
        if x.lineage and x.type != "势力":
            problems.append(f"{who}只有势力才填 lineage（修哪一德、承哪一道统）")
        if x.type == "不收":
            continue
        if not (x.note_ids or x.pids):
            problems.append(f"{who}判成{x.type}要有依据（笔记编号或原文段落号）")
            continue
        unseen = sorted(set(x.note_ids) - material.keys()) + sorted(set(x.pids) - seen_pids)
        if unseen:
            problems.append(f"{who}依据 {unseen} 没有看到过，只能填样例或查到的编号")
            continue
        cited = texts(x.note_ids, x.pids)
        others = [a for a in x.aliases if a != x.name]
        if x.canonical != x.name:
            others.append(x.canonical)
        for other in others:
            together = any(other in t and (x.name in t or x.canonical in t) for t in cited)
            if not together:
                problems.append(
                    f"{who}说它和「{other}」是同一个，但依据里没有哪条同时写到两者；"
                    "请补查写明的笔记或原文，查不到就去掉这个别名"
                )
    return problems


def cited_texts(conn: psycopg.Connection, note_ids: list[int], pids: list[int]) -> list[str]:
    notes = conn.execute("SELECT content FROM note_items WHERE id = ANY(%s)", (note_ids,))
    paras = conn.execute("SELECT text FROM paragraphs WHERE pid = ANY(%s)", (pids,))
    return [r[0] for r in notes] + [r[0] for r in paras]


# ---------------------------------------------------------------------------
# 收集候选（不调用模型）
# ---------------------------------------------------------------------------


def collect_candidates(conn: psycopg.Connection) -> list[dict]:
    """四个来源，合并同名，去掉判断过的。每个：name、sources、count、first_chapter、samples。"""
    found: dict[str, dict] = {}

    def add(name: str, source: str, count: int, ids: list[int]) -> None:
        c = found.setdefault(name, {"name": name, "sources": [], "count": 0, "ids": []})
        c["sources"].append(source)
        if count > c["count"]:
            c["count"], c["ids"] = count, ids

    rows = conn.execute(
        """
        SELECT p.person, count(*), array_agg(i.id ORDER BY i.block_no, i.ordinal)
          FROM note_persons p JOIN note_items i ON i.id = p.note_id
         GROUP BY 1 HAVING count(*) >= %s
        """,
        (PERSON_MIN,),
    )
    for name, count, ids in rows:
        add(name, "人物表", count, ids)

    for source, pattern in (("『』", "『([^』]{2,12})』"), ("【】", "【([^】]{2,12})】")):
        rows = conn.execute(
            """
            SELECT term, count(*), array_agg(id ORDER BY block_no, ordinal) FROM (
              SELECT DISTINCT m[1] AS term, i.id, i.block_no, i.ordinal
                FROM note_items i, regexp_matches(i.content, %s, 'g') m) x
             GROUP BY 1 HAVING count(*) >= %s
            """,
            (pattern, MARK_MIN),
        )
        for name, count, ids in rows:
            add(name, source, count, ids)

    rows = conn.execute(
        """
        SELECT term, count(*), array_agg(id ORDER BY block_no, ordinal) FROM (
          SELECT DISTINCT m[1] AS term, i.id, i.block_no, i.ordinal
            FROM note_items i, regexp_matches(i.content, %s, 'g') m) x
         WHERE term !~ %s OR term = ANY(%s)
         GROUP BY 1 HAVING count(*) >= %s OR term = ANY(%s)
        """,
        (f"({_FACTION_LIKE})", _NOT_NAME, list(FACTIONS), FACTION_MIN, list(FACTIONS)),
    )
    for name, count, ids in rows:
        add(name, "像势力名", count, ids)

    rows = conn.execute(
        """
        SELECT term, count(*), array_agg(id ORDER BY block_no, ordinal) FROM (
          SELECT DISTINCT coalesce(m[1], m[2]) AS term, i.id, i.block_no, i.ordinal
            FROM note_items i, regexp_matches(i.content, %s, 'g') m) x
         WHERE term !~ %s
         GROUP BY 1 HAVING count(*) >= %s
        """,
        (_LINEAGE_LIKE, _NOT_NAME, LINEAGE_MIN),
    )
    for name, count, ids in rows:
        add(name, "道统名", count, ids)
    for name in LINEAGE_ROOTS:
        ids = [
            r[0]
            for r in conn.execute(
                "SELECT id FROM note_items WHERE content LIKE %s ORDER BY block_no, ordinal",
                (f"%{name}%",),
            )
        ]
        add(name, "传承根节点", len(ids), ids)

    judged = {r[0] for r in conn.execute("SELECT name FROM headword_names")}
    out = []
    for c in found.values():
        if c["name"] in judged:
            continue
        ids = c.pop("ids")
        picks = sorted({ids[0], ids[len(ids) // 2], ids[-1]})[:SAMPLES] if ids else []
        c["samples"] = picks
        c["first_note"] = ids[0] if ids else None
        out.append(c)
    chapters = _chapters(conn, [c["first_note"] for c in out if c["first_note"]])
    for c in out:
        c["first_chapter"] = chapters.get(c.pop("first_note"))
    return sorted(out, key=lambda c: -c["count"])


def _chapters(conn: psycopg.Connection, note_ids: list[int]) -> dict[int, int]:
    rows = conn.execute(
        "SELECT i.id, p.chapter_no FROM note_items i JOIN paragraphs p ON p.pid = i.pids[1]"
        " WHERE i.id = ANY(%s)",
        (note_ids,),
    )
    return dict(rows.fetchall())


def candidate_lines(conn: psycopg.Connection, group: list[dict]) -> tuple[str, dict[int, str]]:
    """给模型看的候选清单，和样例笔记的「编号 → 谁说的」（检查依据时当作看到过）。"""
    ids = [i for c in group for i in c["samples"]]
    rows = conn.execute(
        """
        SELECT i.id, (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1]),
               i.kind, i.speaker_type, i.speaker_name, i.content
          FROM note_items i WHERE i.id = ANY(%s)
        """,
        (ids,),
    ).fetchall()
    by_id = {r[0]: r for r in rows}
    parts = []
    for n, c in enumerate(group, 1):
        first = f"第 {c['first_chapter']} 章" if c["first_chapter"] else "章节不明"
        sources = "、".join(c["sources"])
        head = f"{n}. 「{c['name']}」 出现 {c['count']} 次，首见{first}（来源：{sources}）"
        samples = []
        for i in c["samples"]:
            if r := by_id.get(i):
                verb = "说" if r[3] == "对话" else "想"
                who = "旁白" if r[3] == "旁白" else f"{r[4] or '某人'}{verb}"
                samples.append(f"   #{r[0]} 第{r[1]}章｜{r[2]}｜{who}｜{r[5][:120]}")
        parts.append("\n".join([head, *samples]))
    return "\n\n".join(parts), {r[0]: r[3] for r in rows}


# ---------------------------------------------------------------------------
# 判断一组（自己开数据库连接，可以并行）
# ---------------------------------------------------------------------------


def judge_group(group: list[dict], model: str) -> tuple[list[dict] | None, Usage, str | None]:
    """返回 (判断结果, 这一组的用量, 失败原因)。失败不抛错。"""
    mine = Usage()
    USAGE.set(mine)  # 在这个任务自己的上下文里记，不和别的组混在一起
    names = [c["name"] for c in group]
    with connect() as conn:
        text, material = candidate_lines(conn, group)
        job = Job(
            schema=Judgments,
            check=partial(check_judgments, names=names, texts=lambda n, p: cited_texts(conn, n, p)),
            submit="submit_headwords",
            description="提交这一组每个候选的判断（完整的一份）。",
            tools=[notes_tool(conn, material), *text_tools(conn)],
            model=model,
        )
        out = run_writer(
            job,
            system=render("write/headwords_system"),
            task=render("write/headwords", count=len(group), candidates=text),
            trace=f"词头 {names[0]} 等 {len(names)} 个",
            material=material,
        )
    if out.result is None:
        return None, mine, out.failed
    assert isinstance(out.result, Judgments)
    by_name = {c["name"]: c for c in group}
    judged = [
        {**x.model_dump(), "count": by_name[x.name]["count"],
         "first_chapter": by_name[x.name]["first_chapter"]}
        for x in out.result.items
    ]  # fmt: skip
    return judged, mine, None


# ---------------------------------------------------------------------------
# 合并（不调用模型）
# ---------------------------------------------------------------------------


def merge(judgments: list[dict], existing: dict[str, str]) -> list[dict]:
    """把判断合成词头。只按「候选 → 正名」合并；别名挂在词头下面，不拿来合并
    （防止一个称号把两个人连成一个）。

    existing：已经存过的名字 → 它的词头。新候选的正名是已有词头（或它的别名）时并进去。
    同一个别名被两个词头认领、或者合在一起的几个判断类型不一样，都记进 conflict。
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for x in judgments:
        canonical: str = existing.get(x["canonical"]) or x["canonical"]
        union(x["name"], canonical)
    for name, head in existing.items():
        if name in parent:
            union(name, head)

    clusters: dict[str, list[dict]] = defaultdict(list)
    for x in judgments:
        clusters[find(x["name"])].append(x)

    heads = []
    for members in clusters.values():
        known = {existing[m["name"]] for m in members if m["name"] in existing}
        known |= {existing[m["canonical"]] for m in members if m["canonical"] in existing}
        votes = Counter()
        for m in members:
            votes[m["canonical"]] += m["count"]
        name = next(iter(known)) if known else votes.most_common(1)[0][0]
        types = Counter()
        for m in members:
            types[m["type"]] += m["count"]
        conflicts = []
        if len(types) > 1:
            shown = "、".join(f"{m['name']}判成{m['type']}" for m in members)
            conflicts.append(f"类型不一致：{shown}")
        names = {m["name"] for m in members} | {m["canonical"] for m in members}
        aliases = {a for m in members if m["type"] != "不收" for a in m["aliases"]}
        main = next((m for m in members if m["name"] == name), members[0])
        heads.append({
            "name": name,
            "type": types.most_common(1)[0][0],
            "aliases": sorted((names | aliases) - {name}),
            "lineage": next((m["lineage"] for m in members if m["lineage"]), None),
            "reason": main["reason"],
            "note_ids": sorted({i for m in members for i in m["note_ids"]})[:20],
            "pids": sorted({p for m in members for p in m["pids"]})[:20],
            "note_count": sum(m["count"] for m in members),
            "first_chapter": min((m["first_chapter"] for m in members if m["first_chapter"]),
                                 default=None),
            "conflict": "；".join(conflicts) or None,
        })  # fmt: skip

    # 一个别名只能属于一个词头：被好几个词头认领的，都不要，记冲突
    owners: dict[str, list[dict]] = defaultdict(list)
    for h in heads:
        for a in h["aliases"]:
            owners[a].append(h)
    for alias, hs in owners.items():
        if len(hs) < 2:
            continue
        who = "、".join(h["name"] for h in hs)
        for h in hs:
            h["aliases"].remove(alias)
            note = f"别名「{alias}」同时被 {who} 认领，没有收"
            h["conflict"] = f"{h['conflict']}；{note}" if h["conflict"] else note
    return heads


# ---------------------------------------------------------------------------
# 存表
# ---------------------------------------------------------------------------


def save(conn: psycopg.Connection, heads: list[dict], upto: int) -> tuple[int, int]:
    """新词头存成 pending；已有的只补别名、笔记数和冲突，类型和状态不动。返回 (新加, 补充)。"""
    added = updated = 0
    for h in heads:
        row = conn.execute(
            """
            INSERT INTO headwords (name, type, aliases, lineage, reason, note_ids, pids,
                                   note_count, first_chapter, conflict, upto_block)
            VALUES (%(name)s, %(type)s, %(aliases)s, %(lineage)s, %(reason)s, %(note_ids)s,
                    %(pids)s, %(note_count)s, %(first_chapter)s, %(conflict)s, %(upto)s)
            ON CONFLICT (name) DO UPDATE SET
              aliases = ARRAY(SELECT DISTINCT unnest(headwords.aliases || EXCLUDED.aliases)),
              note_count = headwords.note_count + EXCLUDED.note_count,
              conflict = concat_ws('；', headwords.conflict, EXCLUDED.conflict),
              upto_block = EXCLUDED.upto_block
            RETURNING (xmax = 0)
            """,
            {**h, "upto": upto},
        ).fetchone()
        if row and row[0]:
            added += 1
        else:
            updated += 1
        for name in [h["name"], *h["aliases"]]:
            conn.execute(
                "INSERT INTO headword_names (name, headword) VALUES (%s, %s)"
                " ON CONFLICT (name) DO NOTHING",
                (name, h["name"]),
            )
    return added, updated


# ---------------------------------------------------------------------------
# 流程
# ---------------------------------------------------------------------------


class HeadwordsInput(TypedDict):
    groups: NotRequired[int]  # 只判断前几组（试跑）
    workers: NotRequired[int]  # 同时判断几组
    model: NotRequired[str]
    session_id: NotRequired[str]


class HeadwordsState(HeadwordsInput):
    upto: int  # 笔记读到第几块
    candidates: list[dict]
    judgments: list[dict]
    heads: list[dict]
    failed: list[str]  # 判断不成的组
    report: list[str]


def _model(state: HeadwordsState) -> str:
    return state.get("model") or get_settings().notes_model


def _usage() -> Usage:
    u = USAGE.get()
    return Usage(**vars(u)) if u else Usage()


def start(state: HeadwordsState) -> Update:
    with connect() as conn:
        row = conn.execute("SELECT max(block_no) FROM block_notes").fetchone()
    if row is None or row[0] is None:
        raise RuntimeError("还没有笔记，不能收集词头")
    session = state.get("session_id") or dt.datetime.now().strftime("词头-%Y%m%d-%H%M%S")
    return {"session_id": session, "upto": row[0], "failed": [], "report": []}


def collect(state: HeadwordsState) -> Update:
    with connect() as conn:
        candidates = collect_candidates(conn)
    by_source = Counter(s for c in candidates for s in c["sources"])
    shown = "、".join(f"{s} {n}" for s, n in by_source.items())
    line = f"【收集】新候选 {len(candidates)} 个（{shown}；一个词可能有几个来源）"
    return {"candidates": candidates, "report": [*state["report"], line]}


def classify(state: HeadwordsState) -> Update:
    cands = state["candidates"]
    groups = [cands[i : i + GROUP] for i in range(0, len(cands), GROUP)]
    if limit := state.get("groups"):
        groups = groups[:limit]
    workers = max(1, state.get("workers", 4))
    judgments: list[dict] = []
    failed = list(state["failed"])
    before = _usage()
    print(f"【判断】{len(groups)} 组，同时 {workers} 组", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(contextvars.copy_context().run, judge_group, g, _model(state)): g
            for g in groups
        }
        for done, job in enumerate(as_completed(jobs), 1):
            judged, mine, why = job.result()
            if total := USAGE.get():
                total.merge(mine)
            first = jobs[job][0]["name"]
            if judged is None:
                failed.append(f"「{first}」等 {len(jobs[job])} 个：{why}")
                print(f"  ({done}/{len(groups)}) 「{first}」这组没判断成：{why}", flush=True)
                continue
            judgments += judged
            kinds = Counter(x["type"] for x in judged)
            shown = "、".join(f"{t} {n}" for t, n in kinds.most_common())
            print(f"  ({done}/{len(groups)}) 「{first}」这组：{shown}。{mine.text()}", flush=True)
    line = f"【判断】{len(groups)} 组，判断了 {len(judgments)} 个，没判断成 {len(failed)} 组。"
    line += f"用量：{_usage().since(before).text()}"
    return {"judgments": judgments, "failed": failed, "report": [*state["report"], line]}


def merge_node(state: HeadwordsState) -> Update:
    with connect() as conn:
        existing = dict(conn.execute("SELECT name, headword FROM headword_names").fetchall())
    heads = merge(state["judgments"], existing)
    clashes = sum(1 for h in heads if h["conflict"])
    n = len(state["judgments"])
    line = f"【合并】{n} 个判断合成 {len(heads)} 个词头，有冲突的 {clashes} 个"
    return {"heads": heads, "report": [*state["report"], line]}


def save_node(state: HeadwordsState) -> Update:
    with connect() as conn:
        added, updated = save(conn, state["heads"], state["upto"])
        conn.commit()
    line = f"【存表】新加 {added} 个词头，给已有词头补充 {updated} 个"
    return {"report": [*state["report"], line]}


def report(state: HeadwordsState) -> Update:
    """写一份 Markdown 报告（data/reports/，不进 git），按类型分组；要先看的放最前。"""
    session = state.get("session_id") or "词头"
    with connect() as conn:
        rows = conn.execute(
            "SELECT name, type, aliases, lineage, reason, note_count, first_chapter, conflict,"
            " status FROM headwords ORDER BY note_count DESC"
        ).fetchall()
        written = conn.execute("SELECT kind, name FROM writeups").fetchall()
    heads = {r[0]: r for r in rows}
    should = {"person": "人物", "faction": "势力"}
    mismatched = [
        f"- 「{name}」已经写成{'列传' if kind == 'person' else '势力志'}，词头类型却是"
        f"{heads[name][1]}"
        for kind, name in written
        if name in heads and heads[name][1] != should.get(kind)
    ]

    def line(r: tuple) -> str:
        name, _, aliases, lineage, reason, count, first, conflict, status = r
        alias = f"（又名 {'、'.join(aliases)}）" if aliases else ""
        extra = f"｜承{lineage}" if lineage else ""
        flag = "" if status == "pending" else f"｜{status}"
        warn = f"\n  - ⚠ {conflict}" if conflict else ""
        return f"- **{name}**{alias}｜{count} 条｜首见第 {first} 章{extra}{flag}：{reason}{warn}"

    parts = [
        f"# 词头表报告（{session}）",
        "",
        *state["report"],
        "",
        "## 先看：判断冲突的",
        *([line(r) for r in rows if r[7]] or ["（无）"]),
        "",
        "## 先看：和已写的列传 / 势力志对不上的",
        *(mismatched or ["（无）"]),
        "",
        "## 没判断成的组（再跑一次会重试）",
        *([f"- {f}" for f in state["failed"]] or ["（无）"]),
    ]
    for t in TYPES:
        group = [r for r in rows if r[1] == t]
        parts += ["", f"## {SHOWN.get(t, t)}（{len(group)} 个）", *[line(r) for r in group]]
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{session}.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    msg = f"【报告】{path.relative_to(PROJECT_ROOT)}"
    return {"report": [*state["report"], msg]}


def build_headwords():
    g = StateGraph(HeadwordsState, input_schema=HeadwordsInput)
    for name, fn in (
        ("start", start),
        ("collect", collect),
        ("classify", classify),
        ("merge", merge_node),
        ("save", save_node),
        ("report", report),
    ):
        g.add_node(name, fn)
    g.add_edge(START, "start")
    g.add_edge("start", "collect")
    g.add_edge("collect", "classify")
    g.add_edge("classify", "merge")
    g.add_edge("merge", "save")
    g.add_edge("save", "report")
    g.add_edge("report", END)
    return g.compile()


# LangGraph Studio 读取的就是这个对象（见 langgraph.json）
headwords = build_headwords()


def set_status(names: list[str], types: list[str], status: str) -> int:
    with connect() as conn:
        cur = conn.execute(
            "UPDATE headwords SET status = %s WHERE name = ANY(%s) OR type = ANY(%s)",
            (status, names, types),
        )
        conn.commit()
        return cur.rowcount


def main() -> None:
    parser = argparse.ArgumentParser(description="词头表：收集候选 → 判断类型、认别名 → 存表")
    parser.add_argument("--groups", type=int, help="只判断前几组（试跑）")
    parser.add_argument("--workers", type=int, default=4, help="同时判断几组（默认 4）")
    parser.add_argument("--model", help="默认用 NOTES_MODEL")
    parser.add_argument("--approve", nargs="+", default=[], metavar="名字", help="标成已核")
    parser.add_argument("--approve-type", nargs="+", default=[], metavar="类型", choices=TYPES)
    parser.add_argument("--reject", nargs="+", default=[], metavar="名字", help="标成不收")
    args = parser.parse_args()
    if args.approve or args.approve_type or args.reject:
        n = set_status(args.approve, args.approve_type, "approved")
        n += set_status(args.reject, [], "rejected")
        print(f"改了 {n} 个词头的状态")
        return

    session = dt.datetime.now().strftime("词头-%Y%m%d-%H%M%S")
    state: HeadwordsInput = {"session_id": session, "workers": max(1, args.workers)}
    if args.groups:
        state["groups"] = args.groups
    if args.model:
        state["model"] = args.model
    token = SESSION.set(session)
    total = Usage()
    usage_token = USAGE.set(total)
    print(f"开始（Langfuse session：{session}）", flush=True)
    try:
        for update in headwords.stream(state, stream_mode="updates"):
            for step in update.values():
                if step and step.get("report"):
                    print(step["report"][-1] + "\n", flush=True)
    finally:
        print(f"合计：{total.text()}", flush=True)
        USAGE.reset(usage_token)
        SESSION.reset(token)
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
