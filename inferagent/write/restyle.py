"""改写来源交代（LangGraph）：把已经写好的列传、势力志、道论改成角标交代写法，只动要改的句子。

    start → pick ─还有→ restyle ─改成→ store → pick
                 │              └没改成→ fail → pick
                 └没了→ report → END

史笔写法要求「只有人物说法的句子在句子里写明是谁说的」，结果满篇「据某某说」。
角标交代写法（inferagent/write/style.py）：没有争议的事照事实写；只有人物说法的句子带一个 why
（二十字以内，为什么能照事实写），网页点开角标时显示；看法、推断、互相矛盾的说法移到书中评价。
稿子读者已经看过，所以不重写，只改两种句子：
  - 在句子里交代了来源的（schema.corner_problems 会打回的）：去掉来源字眼，或移进评价；
  - 只有人物说法、还没有 why 的（schema.why_problems 会打回的）：只补 why，正文不动。
检查：角标交代的全部检查 + 没列出的句子大体原样保留（KEEP_SHARE）。存之前把旧稿备份到 data/backup/。
考证写法的人物（本人很少开口的）不改：那种写法本来就要「可能」「相传」。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.restyle 示例词条
    uv run python -m inferagent.write.restyle --all
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from functools import partial
from typing import Any, NotRequired, TypedDict

import psycopg
from langgraph.graph import END, START, StateGraph
from psycopg.types.json import Jsonb

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE
from inferagent.prompts import render
from inferagent.settings import PROJECT_ROOT, get_settings
from inferagent.write import biography, dao, faction
from inferagent.write.agent import SESSION, USAGE, Usage, notes_tool, paragraph_texts, text_tools
from inferagent.write.graph import Job, run_writer
from inferagent.write.schema import (
    Biography,
    DaoEntry,
    Faction,
    Sentence,
    check_biography,
    check_dao,
    check_faction,
    corner_problems,
    why_problems,
)
from inferagent.write.style import choose_style, mark_style, person_sources, sections_of

REPORTS = PROJECT_ROOT / "data" / "reports"
BACKUP = PROJECT_ROOT / "data" / "backup"
KEEP_SHARE = 0.8  # 没列出要改的句子，至少这么多要原样保留

Update = dict[str, Any]


class RestyleInput(TypedDict):
    names: NotRequired[list[str]]  # 列传或势力志的名字（两类里找）
    all: NotRequired[bool]
    model: NotRequired[str]
    session_id: NotRequired[str]


class RestyleState(RestyleInput):
    queue: list[list[str]]  # [kind, name]
    current: list[str] | None
    result: dict | None
    before: int  # 改之前要改的句子数
    error: str | None
    spent_before: dict
    results: list[dict]


def _model(state: RestyleState) -> str:
    return state.get("model") or get_settings().notes_model


def _usage() -> Usage:
    u = USAGE.get()
    return Usage(**vars(u)) if u else Usage()


# ---------------------------------------------------------------------------
# 找要改的句子
# ---------------------------------------------------------------------------


def body(kind: str, content: dict) -> list[dict]:
    """正文句子（定位不算），顺序同网页。"""
    return [s for ss in sections_of(kind, content).values() for s in ss]  # type: ignore[arg-type]


def flagged(kind: str, content: dict, speakers: dict[int, str]) -> tuple[list[str], list[str]]:
    """角标交代会打回的句子：（在句子里交代了来源的, 只有人物说法、缺 why 的）。
    speakers：笔记编号 → 旁白 / 对话 / 心理。「可能」的总数上限不在这里管。"""
    sourced, unexplained = [], []
    for s in body(kind, content):
        if corner_problems([(s["text"], s["note_ids"])]):
            sourced.append(s["text"])
        elif why_problems([Sentence.model_validate(s)], speakers):
            unexplained.append(s["text"])
    if corner_problems([(content["epithet"], content["epithet_note_ids"])]):
        sourced.append(content["epithet"])
    return sourced, unexplained


def keep_problems(new: Any, kind: str, old: dict, changed: list[str]) -> list[str]:
    """没列出的句子要大体原样保留：防止借改写把整篇重写一遍。"""
    kept = {s["text"] for s in body(kind, old)} - set(changed)
    if not kept:
        return []
    now = {s["text"] for s in body(kind, new.model_dump())}
    share = len(kept & now) / len(kept)
    if share < KEEP_SHARE:
        return [
            f"没列出要改的句子只保留了 {share:.0%}，至少要 {KEEP_SHARE:.0%} 一字不改："
            "只改列出的句子，其他照抄"
        ]
    return []


def cited_ids(content: dict) -> set[int]:
    ids = set(content.get("epithet_note_ids", []))

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            ids.update(x.get("note_ids", []))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(content)
    return ids


def cited_pids(content: dict) -> set[int]:
    pids: set[int] = set()

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            pids.update(x.get("pids", []))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(content)
    return pids


def note_lines(conn: psycopg.Connection, ids: set[int]) -> tuple[str, dict[int, str], dict]:
    rows = conn.execute(
        """
        SELECT i.id, (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1]),
               i.kind, i.speaker_type, i.speaker_name, i.content
          FROM note_items i WHERE i.id = ANY(%s) ORDER BY i.block_no, i.ordinal
        """,
        (sorted(ids),),
    ).fetchall()
    return (
        biography.lines(rows),
        {r[0]: r[3] for r in rows},
        {r[0]: r[1] for r in rows},
    )


# ---------------------------------------------------------------------------
# 节点
# ---------------------------------------------------------------------------


def start(state: RestyleState) -> Update:
    session = state.get("session_id") or dt.datetime.now().strftime("改写-%Y%m%d-%H%M%S")
    with connect() as conn:
        rows = conn.execute(
            "SELECT kind, name FROM writeups WHERE kind IN ('person', 'faction', 'dao')"
            " ORDER BY kind, name"
        ).fetchall()
        names = state.get("names") or []
        queue = [[k, n] for k, n in rows if state.get("all") or n in names]
        missing = set(names) - {n for _, n in queue}
        if missing:
            raise ValueError(f"没有这些列传、势力志或道论：{sorted(missing)}")
        # 考证写法的人物不改
        queue = [
            [k, n]
            for k, n in queue
            if k != "person" or choose_style("person", person_sources(conn, n))[0] != "考证"
        ]
    print(f"要改 {len(queue)} 篇：{'、'.join(n for _, n in queue)}", flush=True)
    return {"session_id": session, "queue": queue, "results": []}


def pick(state: RestyleState) -> Update:
    queue = state["queue"]
    current = queue[0] if queue else None
    if current:
        done = len(state["results"])
        print(f"\n[{done + 1}/{done + len(queue)}] {current[1]}", flush=True)
    return {
        "queue": queue[1:],
        "current": current,
        "result": None,
        "before": 0,
        "error": None,
        "spent_before": vars(_usage()),
    }


def _dao_check(conn: psycopg.Connection, name: str, old: dict, text: str):
    """道论的检查要树上的位置和能选的相关词条（同 dao.write）；原稿已选的相关词条照样算数。"""
    tree = dao.tree_rows(conn)
    headwords = set(dao.related_names(conn, text, tree)) | {r["name"] for r in old["related"]}
    return partial(
        check_dao, path=dao.path_of(tree, name), family=tree[name][2], headwords=headwords
    )


def restyle(state: RestyleState) -> Update:
    kind, name = state["current"] or ["", ""]
    schema, submit, what, keep = {
        "person": (Biography, "submit_biography", "列传", "主要关系"),
        "faction": (Faction, "submit_faction", "势力志", "历代主事、与其他势力"),
        "dao": (DaoEntry, "submit_dao", "道论词条", "执掌与传人、相关词条"),
    }[kind]
    system = {"person": "write/system", "faction": "write/faction_system"}
    system = system.get(kind, "write/dao_system")
    with connect() as conn:
        row = conn.execute(
            "SELECT content FROM writeups WHERE kind = %s AND name = %s", (kind, name)
        ).fetchone()
        assert row
        old = row[0]
        text, material, chapters = note_lines(conn, cited_ids(old))
        sourced, unexplained = flagged(kind, old, material)
        changed = sourced + unexplained
        print(f"  交代了来源的 {len(sourced)} 句，缺理由的 {len(unexplained)} 句", flush=True)
        if not changed:
            return {"before": 0, "result": old}
        draft = schema.model_validate(old).model_dump()
        check: Any = {
            "person": partial(check_biography, style="角标交代"),
            "faction": partial(check_faction, style="角标交代"),
            "dao": _dao_check(conn, name, old, text) if kind == "dao" else None,
        }[kind]

        def full_check(x: Any, m: dict[int, str], seen: set[int]) -> list[str]:
            return check(x, m, seen) + keep_problems(x, kind, old, sourced)

        numbered = lambda xs: "\n".join(f"{i}. {t}" for i, t in enumerate(xs, 1)) or "（没有）"  # noqa: E731
        job = Job(
            schema=schema,
            check=full_check,
            submit=submit,
            description=f"提交改好的{what}（完整的一份）。",
            tools=[notes_tool(conn, material), *text_tools(conn)],
            model=_model(state),
            originals=paragraph_texts(conn),
        )
        out = run_writer(
            job,
            system=render(system),
            task=render(
                "write/restyle",
                entry=name,
                what=what,
                keep=keep,
                appraisals="各家说法" if kind == "dao" else "书中评价",
                sourced=numbered(sourced),
                unexplained=numbered(unexplained),
                draft=json.dumps(draft, ensure_ascii=False, indent=1),
                material=text,
                submit=submit,
            ),
            trace=f"改写 {name}",
            material=material,
            chapters=chapters,
            seen_pids=cited_pids(old),  # 原稿引用的原文段落，当作已经查到过
        )
    if out.result is None:
        return {"error": out.failed, "before": len(changed)}
    return {"result": out.result.model_dump(), "before": len(changed)}


def _spent(state: RestyleState) -> Usage:
    return _usage().since(Usage(**state["spent_before"]))


def store(state: RestyleState) -> Update:
    kind, name = state["current"] or ["", ""]
    model = _model(state)
    with connect() as conn:
        old = conn.execute(
            "SELECT content, model FROM writeups WHERE kind = %s AND name = %s", (kind, name)
        ).fetchone()
        assert old
        BACKUP.mkdir(parents=True, exist_ok=True)
        with open(BACKUP / f"{state.get('session_id')}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "name": name, "content": old[0]}, ensure_ascii=False))
            f.write("\n")
        if state["before"]:
            if kind == "person":
                biography.save(conn, name, Biography.model_validate(state["result"]), model)
            elif kind == "faction":
                f_ = Faction.model_validate(state["result"])
                _, _, chapters = note_lines(conn, cited_ids(f_.model_dump()))
                faction.save(conn, name, f_, chapters, model)
            else:
                conn.execute(
                    "UPDATE writeups SET content = %s, model = %s WHERE kind = 'dao' AND name = %s",
                    (Jsonb(DaoEntry.model_validate(state["result"]).model_dump()), model, name),
                )
        mark_style(conn, kind, name, "角标交代")  # type: ignore[arg-type]
        content = conn.execute(
            "SELECT content FROM writeups WHERE kind = %s AND name = %s", (kind, name)
        ).fetchone()
        assert content
        _, speakers, _ = note_lines(conn, cited_ids(content[0]))
        conn.commit()
    sourced, unexplained = flagged(kind, content[0], speakers)
    spent = _spent(state)
    note = f"要改的句子 {state['before']} → {len(sourced) + len(unexplained)}"
    print(f"  ✓ {note}。{spent.text()}", flush=True)
    result = {"name": name, "ok": True, "note": note, "usage": spent.text(), "yuan": spent.yuan}
    return {"results": [*state["results"], result]}


def fail(state: RestyleState) -> Update:
    spent = _spent(state)
    name = (state["current"] or ["", ""])[1]
    print(f"  ✗ 没改成：{state['error']}", flush=True)
    result = {"name": name, "ok": False, "note": state["error"], "usage": spent.text(),
              "yuan": spent.yuan}  # fmt: skip
    return {"results": [*state["results"], result]}


def report(state: RestyleState) -> Update:
    results = state["results"]
    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    parts = [
        f"# 改写来源交代报告（{state.get('session_id')}）",
        "",
        f"改成 {len(ok)} 篇，没改成 {len(bad)} 篇。合计用量：{_usage().text()}",
        f"旧稿备份：data/backup/{state.get('session_id')}.jsonl",
        "",
        "## 改成的",
        *[f"- {r['name']}：{r['note']}。{r['usage']}" for r in ok],
        "",
        "## 没改成的（旧稿不动，再跑一次会重试）",
        *[f"- {r['name']}：{r['note']}。{r['usage']}" for r in bad],
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{state.get('session_id')}.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"\n报告：{path.relative_to(PROJECT_ROOT)}", flush=True)
    return {}


def after_pick(state: RestyleState) -> str:
    return "restyle" if state["current"] else "report"


def after_restyle(state: RestyleState) -> str:
    return "fail" if state["error"] else "store"


def build_restyle():
    g = StateGraph(RestyleState, input_schema=RestyleInput)
    for name, fn in [
        ("start", start),
        ("pick", pick),
        ("restyle", restyle),
        ("store", store),
        ("fail", fail),
        ("report", report),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "start")
    g.add_edge("start", "pick")
    g.add_conditional_edges("pick", after_pick, ["restyle", "report"])
    g.add_conditional_edges("restyle", after_restyle, ["store", "fail"])
    g.add_edge("store", "pick")
    g.add_edge("fail", "pick")
    g.add_edge("report", END)
    return g.compile()


# LangGraph Studio 读取的就是这个对象（见 langgraph.json）
graph = build_restyle()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="把列传、势力志、道论改成角标交代写法（只改要改的句子）"
    )
    parser.add_argument("names", nargs="*", help="列传、势力志或道论的名字")
    parser.add_argument(
        "--all", action="store_true", help="全部列传、势力志和道论（考证写法的人物跳过）"
    )
    parser.add_argument("--model", help="默认用 NOTES_MODEL")
    args = parser.parse_args()
    if not args.names and not args.all:
        parser.error("给名字，或者加 --all")
    session = dt.datetime.now().strftime("改写-%Y%m%d-%H%M%S")
    state: RestyleInput = {"session_id": session, "names": args.names, "all": args.all}
    if args.model:
        state["model"] = args.model
    total = Usage()
    tokens = (SESSION.set(session), USAGE.set(total))
    print(f"开始（Langfuse session：{session}）", flush=True)
    try:
        graph.invoke(state, {"recursion_limit": 10_000})
    finally:
        print(f"合计：{total.text()}", flush=True)
        USAGE.reset(tokens[1])
        SESSION.reset(tokens[0])
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
