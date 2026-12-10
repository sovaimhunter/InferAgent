"""人物介绍流水线（LangGraph）：挑人 → 取笔记 → 短的一次写完 / 长的分期写小传再合成 → 存 → 报告。

    start → pick ─还有人→ load ─≤ LIMIT 字→ single ─────────────→ save → pick
                 │              └> LIMIT 字→ split → period(逐期) → compose → save → pick
                 └没人了→ report → END
    任何一步失败 → fail（记进报告）→ pick

写介绍、写小传、合成都走共用的撰写子图（inferagent/write/graph.py），查笔记、搜原文、读原文，
不限次数，公开稿子有防照抄检查。一个人写不成只跳过他，不让整批停；断了再跑接着写
（已按最新笔记写过的人跳过）。流程状态里只放名单、分期的章节范围、各期小传这些小东西，
笔记每一步现从数据库取，所以名单里有再大的人物也不会把状态撑大。
一次运行是 Langfuse 的一个 session。流程图：docs/流水线.drawio 的「人物介绍」页。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.persons --top 50          笔记最多的前 50 位
    uv run python -m inferagent.write.persons 示例人物甲 示例人物乙     指定几个人（会重写）
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
from functools import partial
from typing import Any, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE
from inferagent.prompts import render
from inferagent.settings import PROJECT_ROOT, get_settings
from inferagent.write.agent import (
    SESSION,
    USAGE,
    Usage,
    notes_tool,
    paragraph_texts,
    text_tools,
)
from inferagent.write.biography import lines, person_rows, save, top_persons
from inferagent.write.graph import Job, run_writer
from inferagent.write.schema import Biography, PeriodBio, check_biography, check_period
from inferagent.write.style import choose_style, mark_style, person_sources

LIMIT = 80_000  # 材料超过这么多字就分期写；每期也不超过这么多
MIN_PERIODS = 3
KEY_LIMIT = 400  # 合成时附上的关键笔记最多几条
REPORTS = PROJECT_ROOT / "data" / "reports"

Update = dict[str, Any]


class PersonsInput(TypedDict):
    names: NotRequired[list[str]]  # 指定的人（会重写）
    top: NotRequired[int]  # 笔记最多的前 N 位（已按最新笔记写过的跳过）
    model: NotRequired[str]
    session_id: NotRequired[str]
    research: NotRequired[bool]  # 强制考证写法（不给就按来源自动选，见 inferagent/write/style.py）


class PersonsState(PersonsInput):
    queue: list[str]  # 还没写的人
    current: str | None
    chars: int  # 当前这个人的笔记字数
    periods: list[list[int]]  # 当前这个人的分期：[起章, 止章]
    done_periods: list[dict]  # 写好的分期小传：{chapters, sentences, speakers, pids}
    bio: dict | None  # 写好的介绍
    error: str | None
    style: str  # 当前这个人的写法：角标交代 / 考证
    style_reason: str
    spent_before: dict  # 开始写当前这个人时的累计用量（算这个人花了多少）
    results: list[dict]  # 每个人：{name, route, ok, note, usage}


def _model(state: PersonsState) -> str:
    return state.get("model") or get_settings().notes_model


def _usage() -> Usage:
    u = USAGE.get()
    return Usage(**vars(u)) if u else Usage()


def _job(
    conn: Any, material: dict[int, str], schema: Any, check: Any, submit: str, what: str, model: str
) -> Job:
    """公开展示的稿子：查笔记（跳过材料里已有的）+ 搜原文 + 读原文，打开防照抄。"""
    return Job(
        schema=schema,
        check=check,
        submit=submit,
        description=f"提交{what}（完整的一份）。",
        tools=[notes_tool(conn, material), *text_tools(conn)],
        model=model,
        originals=paragraph_texts(conn),
    )


# ---------------------------------------------------------------------------
# 节点
# ---------------------------------------------------------------------------


def start(state: PersonsState) -> Update:
    session = state.get("session_id") or dt.datetime.now().strftime("人物-%Y%m%d-%H%M%S")
    with connect() as conn:
        queue = list(state.get("names") or []) or top_persons(conn, state.get("top") or 50)
    print(f"要写 {len(queue)} 位：{'、'.join(queue)}", flush=True)
    return {"session_id": session, "queue": queue, "results": []}


def pick(state: PersonsState) -> Update:
    queue = state["queue"]
    current = queue[0] if queue else None
    style, reason = "史笔", ""
    if current:
        done = len(state["results"])
        print(f"\n[{done + 1}/{done + len(queue)}] {current}", flush=True)
        if state.get("research"):
            style, reason = "考证", "指定 --research"
        else:
            with connect() as conn:
                style, reason = choose_style("person", person_sources(conn, current))
        print(f"  写法：{style}（{reason}）", flush=True)
    return {
        "style": style,
        "style_reason": reason,
        "queue": queue[1:],
        "current": current,
        "periods": [],
        "done_periods": [],
        "bio": None,
        "error": None,
        "spent_before": vars(_usage()),
    }


def load(state: PersonsState) -> Update:
    with connect() as conn:
        rows = person_rows(conn, state["current"])
    if not rows:
        return {"error": "没有这个人的笔记", "chars": 0}
    chars = len(lines(rows))
    print(f"  笔记 {len(rows)} 条，约 {chars // 10000} 万字", flush=True)
    return {"chars": chars}


def single(state: PersonsState) -> Update:
    """材料不长：全部笔记一次交给撰写子图写介绍。"""
    name = state["current"]
    with connect() as conn:
        rows = person_rows(conn, name)
        material = {r[0]: r[3] for r in rows}
        job = _job(
            conn,
            material,
            Biography,
            partial(check_biography, style=state["style"]),
            "submit_biography",
            "人物介绍",
            _model(state),
        )
        out = run_writer(
            job,
            system=render("write/system"),
            task=render("write/person", person=name, count=len(rows), material=lines(rows)),
            trace=f"人物介绍 {name}",
            material=material,
        )
    if out.result is None:
        return {"error": out.failed}
    return {"bio": out.result.model_dump()}


def research(state: PersonsState) -> Update:
    """让撰写 Agent 从称号和事件起查，再按查证结果重建生平。"""
    name = state["current"]
    with connect() as conn:
        material: dict[int, str] = {}
        job = _job(
            conn,
            material,
            Biography,
            partial(check_biography, style="考证"),
            "submit_biography",
            "考证列传",
            _model(state),
        )
        out = run_writer(
            job,
            system=render("write/research_system"),
            task=f"请查证并撰写「{name}」的条目。",
            trace=f"人物介绍 {name} 考证",
        )
    if out.result is None:
        return {"error": out.failed}
    return {"bio": out.result.model_dump()}


def split(state: PersonsState) -> Update:
    """按字数分期：每期不超过 LIMIT 字、最少 MIN_PERIODS 期，条数大致相等，同一章不拆开。"""
    with connect() as conn:
        rows = person_rows(conn, state["current"])
    periods = cut_periods(rows, state["chars"])
    shown = "、".join(f"第{a}–{b}章" for a, b in periods)
    print(f"  分 {len(periods)} 期：{shown}", flush=True)
    return {"periods": periods}


def cut_periods(rows: list, chars: int) -> list[list[int]]:
    """把按书序排好的笔记切成若干期，返回每期的 [起章, 止章]。

    期数 = 总字数 ÷ LIMIT 向上取整，最少 MIN_PERIODS；按字数等分，切口落在章节之后（同一章不拆开），
    所以每期大约 总字数 ÷ 期数，最多比 LIMIT 多出一章的量。
    """
    k = max(MIN_PERIODS, math.ceil(chars / LIMIT))
    per_chapter: dict[int, int] = {}  # 每章的笔记字数
    for r in rows:
        if r[1] is not None:
            per_chapter[r[1]] = per_chapter.get(r[1], 0) + len(lines([r])) + 1
    chapters = sorted(per_chapter)
    total = sum(per_chapter.values())
    periods: list[list[int]] = []
    first: int | None = None
    count = 0
    for ch in chapters:
        if first is None:
            first = ch
        count += per_chapter[ch]
        if len(periods) < k - 1 and count >= total * (len(periods) + 1) / k:
            periods.append([first, ch])
            first = None
    if first is not None:
        periods.append([first, chapters[-1]])
    return periods


def period(state: PersonsState) -> Update:
    """写下一期的分期小传（每次只写一期，写完回到这里，直到各期都写完）。"""
    name = state["current"]
    no = len(state["done_periods"]) + 1
    lo, hi = state["periods"][no - 1]
    with connect() as conn:
        rows = person_rows(conn, name, (lo, hi))
        material = {r[0]: r[3] for r in rows}
        job = _job(
            conn, material, PeriodBio, check_period, "submit_period", "分期小传", _model(state)
        )
        out = run_writer(
            job,
            system=render("write/period_system"),
            task=render(
                "write/period",
                person=name,
                no=no,
                total=len(state["periods"]),
                first=lo,
                last=hi,
                count=len(rows),
                material=lines(rows),
            ),
            trace=f"人物介绍 {name} 第{lo}–{hi}章",
            material=material,
        )
    if out.result is None:
        return {"error": f"第 {lo}–{hi} 章这一期没写成：{out.failed}"}
    sentences = [s.model_dump() for s in out.result.sentences]
    cited = {i for s in sentences for i in s["note_ids"]}
    print(f"  第 {lo}–{hi} 章：{len(sentences)} 句", flush=True)
    return {
        "done_periods": [
            *state["done_periods"],
            {
                "chapters": [lo, hi],
                "sentences": sentences,
                # 合成时检查依据要用：小传引用到的笔记是谁说的、引用到的原文段落
                "speakers": {str(i): out.material[i] for i in cited if i in out.material},
                "pids": sorted({p for s in sentences for p in s["pids"]}),
            },
        ]
    }


def _periods_text(done: list[dict]) -> str:
    parts = []
    for k, p in enumerate(done, 1):
        a, b = p["chapters"]
        body = "\n".join(
            f"- {s['text']}（依据：笔记 {s['note_ids'] or '无'}；段落 {s['pids'] or '无'}）"
            for s in p["sentences"]
        )
        parts.append(f"## 第 {k} 期（第 {a}–{b} 章）\n{body}")
    return "\n\n".join(parts)


def key_rows(conn: Any, name: str) -> list:
    """合成时附上的关键笔记：人物档案、他本人的修为 / 身份 / 生死变化，
    以及涉及所配置重点人物的笔记。"""
    focus = get_settings().focus_character
    ids = {
        r[0]
        for r in conn.execute(
            """
            SELECT i.id FROM note_persons p JOIN note_items i ON i.id = p.note_id
             WHERE p.person = %s
               AND (i.kind = '人物档案'
                    OR (i.state_attribute IN ('修为', '身份称号', '生死')
                        AND i.state_person LIKE '%%' || %s || '%%')
                    OR EXISTS (SELECT 1 FROM note_persons q
                                WHERE q.note_id = i.id AND q.person = %s))
            """,
            # 生成重点人物自己的词条时，不额外匹配其全部笔记
            (name, name, focus if focus and name != focus else ""),
        )
    }
    return [r for r in person_rows(conn, name) if r[0] in ids][:KEY_LIMIT]


def compose(state: PersonsState) -> Update:
    """拿各期小传 + 关键笔记，写成最终介绍。"""
    name = state["current"]
    done = state["done_periods"]
    with connect() as conn:
        keys = key_rows(conn, name)
        material = {r[0]: r[3] for r in keys}
        for p in done:
            material.update({int(k): v for k, v in p["speakers"].items()})
        pids = {pid for p in done for pid in p["pids"]}
        job = _job(
            conn,
            material,
            Biography,
            partial(check_biography, style=state["style"]),
            "submit_biography",
            "人物介绍",
            _model(state),
        )
        out = run_writer(
            job,
            system=render("write/system"),
            task=render(
                "write/compose",
                person=name,
                total=len(done),
                periods=_periods_text(done),
                count=len(keys),
                material=lines(keys),
            ),
            trace=f"人物介绍 {name} 合成",
            material=material,
            seen_pids=pids,
        )
    if out.result is None:
        return {"error": f"合成没写成：{out.failed}"}
    return {"bio": out.result.model_dump()}


def _spent(state: PersonsState) -> Usage:
    return _usage().since(Usage(**state["spent_before"]))


def store(state: PersonsState) -> Update:
    name = state["current"]
    bio = Biography.model_validate(state["bio"])
    with connect() as conn:
        save(conn, name, bio, _model(state))
        mark_style(conn, "person", name, state["style"])  # type: ignore[arg-type]
        conn.commit()
    spent = _spent(state)
    route = _route_name(state)
    print(f"  ✓ {bio.epithet}。{spent.text()}", flush=True)
    result = {"name": name, "route": route, "ok": True, "note": bio.epithet,
              "usage": spent.text(), "yuan": spent.yuan}  # fmt: skip
    return {"results": [*state["results"], result]}


def fail(state: PersonsState) -> Update:
    spent = _spent(state)
    print(f"  ✗ 没写成：{state['error']}", flush=True)
    route = _route_name(state)
    result = {"name": state["current"], "route": route, "ok": False, "note": state["error"],
              "usage": spent.text(), "yuan": spent.yuan}  # fmt: skip
    return {"results": [*state["results"], result]}


def _route_name(state: PersonsState) -> str:
    if state.get("style") == "考证":
        return f"考证写法：{state.get('style_reason')}"
    return f"分 {len(state['periods'])} 期" if state["periods"] else "一次写完"


def report(state: PersonsState) -> Update:
    results = state["results"]
    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    parts = [
        f"# 人物介绍流水线报告（{state['session_id']}）",
        "",
        f"写成 {len(ok)} 位，没写成 {len(bad)} 位。合计用量：{_usage().text()}",
        "",
        "## 写成的",
        *[f"- {r['name']}（{r['route']}）：{r['note']}。{r['usage']}" for r in ok],
        "",
        "## 没写成的（再跑一次会重试）",
        *[f"- {r['name']}（{r['route']}）：{r['note']}。{r['usage']}" for r in bad],
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{state['session_id']}.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"\n报告：{path.relative_to(PROJECT_ROOT)}", flush=True)
    return {}


# ---------------------------------------------------------------------------
# 边
# ---------------------------------------------------------------------------


def after_pick(state: PersonsState) -> str:
    if not state["current"]:
        return "report"
    return "research" if state.get("style") == "考证" else "load"


def after_load(state: PersonsState) -> str:
    if state["error"]:
        return "fail"
    return "split" if state["chars"] > LIMIT else "single"


def after_write(state: PersonsState) -> str:
    return "fail" if state["error"] else "store"


def after_period(state: PersonsState) -> str:
    if state["error"]:
        return "fail"
    return "period" if len(state["done_periods"]) < len(state["periods"]) else "compose"


def build_persons():
    g = StateGraph(PersonsState, input_schema=PersonsInput)
    for name, fn in [
        ("start", start),
        ("pick", pick),
        ("load", load),
        ("single", single),
        ("research", research),
        ("split", split),
        ("period", period),
        ("compose", compose),
        ("store", store),
        ("fail", fail),
        ("report", report),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "start")
    g.add_edge("start", "pick")
    g.add_conditional_edges("pick", after_pick, ["load", "research", "report"])
    g.add_conditional_edges("load", after_load, ["single", "split", "fail"])
    g.add_conditional_edges("single", after_write, ["store", "fail"])
    g.add_conditional_edges("research", after_write, ["store", "fail"])
    g.add_edge("split", "period")
    g.add_conditional_edges("period", after_period, ["period", "compose", "fail"])
    g.add_conditional_edges("compose", after_write, ["store", "fail"])
    g.add_edge("store", "pick")
    g.add_edge("fail", "pick")
    g.add_edge("report", END)
    return g.compile()


# LangGraph Studio 读取的就是这个对象（见 langgraph.json）
graph = build_persons()


def main() -> None:
    parser = argparse.ArgumentParser(description="人物介绍流水线：挑人 → 写（长的分期）→ 存 → 报告")
    parser.add_argument("names", nargs="*", help="指定的人（会重写）；不给就按 --top")
    parser.add_argument("--top", type=int, default=50, help="笔记最多的前 N 位（写过的跳过）")
    parser.add_argument("--model", help="默认用 NOTES_MODEL")
    parser.add_argument(
        "--research", action="store_true", help="强制考证写法，须指定条目名（不给就按来源自动选）"
    )
    args = parser.parse_args()
    if args.research and not args.names:
        parser.error("--research 须指定条目名")
    session = dt.datetime.now().strftime("人物-%Y%m%d-%H%M%S")
    state: PersonsInput = {"session_id": session, "top": args.top}
    if args.research:
        state["research"] = True
    if args.names:
        state["names"] = args.names
    if args.model:
        state["model"] = args.model
    total = Usage()
    tokens = (SESSION.set(session), USAGE.set(total))
    print(f"开始（Langfuse session：{session}）", flush=True)
    try:
        # 一个人最多：pick、load、split、若干期、compose、store，几十步；整批几千步
        graph.invoke(state, {"recursion_limit": 100_000})
    finally:
        print(f"合计：{total.text()}", flush=True)
        USAGE.reset(tokens[1])
        SESSION.reset(tokens[0])
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
