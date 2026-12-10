"""道论词条流水线（LangGraph）：挑词条 → 写（角标交代写法）→ 存 → 报告。

    start → pick ─还有→ write ─写成→ store → pick
                 │            └没写成→ fail → pick
                 └没了→ report → END

词条是道统树上的道统和德（inferagent/write/daotong.py 手工定的那一层，curated）。
归属（属哪一家、承哪一玄）写进任务交给模型，代码再查正文没有说反（schema.tree_problems）；
道论讲的是设定，用角标交代写法（inferagent/write/style.py）：正文照事实写，
只有人物说法的句子带一个 why（为什么能照事实写），网页点开角标时显示。
材料先按名字和别名在笔记里找（同势力志），模型可以再查笔记、搜原文补齐。
写成的存进 writeups（kind = dao），一条写不成只跳过它，不让整批停。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.dao 示例设定     指定几条（会重写）
    uv run python -m inferagent.write.dao --all                   树上还没写的全部
"""

from __future__ import annotations

import argparse
import datetime as dt
from functools import partial
from typing import Any, NotRequired, TypedDict

import psycopg
from langgraph.graph import END, START, StateGraph
from psycopg.types.json import Jsonb

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE
from inferagent.prompts import render
from inferagent.settings import PROJECT_ROOT, get_settings
from inferagent.write.agent import SESSION, USAGE, Usage, notes_tool, paragraph_texts, text_tools
from inferagent.write.faction import material as named_material
from inferagent.write.graph import Job, run_writer
from inferagent.write.schema import DaoEntry, check_dao
from inferagent.write.style import choose_style, mark_style

REPORTS = PROJECT_ROOT / "data" / "reports"
RELATED_TYPES = ("道统", "德", "势力", "神通", "法宝", "概念", "地点")

Update = dict[str, Any]


class DaoInput(TypedDict):
    names: NotRequired[list[str]]  # 指定的词条（会重写）
    all: NotRequired[bool]  # 树上还没写的道统和德全部写
    model: NotRequired[str]
    session_id: NotRequired[str]


class DaoState(DaoInput):
    queue: list[str]
    current: str | None
    entry: dict | None
    error: str | None
    spent_before: dict
    results: list[dict]  # 每条：{name, ok, note, usage, yuan}


def _model(state: DaoState) -> str:
    return state.get("model") or get_settings().notes_model


def _usage() -> Usage:
    u = USAGE.get()
    return Usage(**vars(u)) if u else Usage()


# ---------------------------------------------------------------------------
# 树上的位置：写进任务，也给代码检查用
# ---------------------------------------------------------------------------


def tree_rows(conn: psycopg.Connection) -> dict[str, tuple]:
    """curated 词头：名字 → (类型, 上承, 家, 存疑, 别名)。"""
    return {
        r[0]: r[1:]
        for r in conn.execute(
            "SELECT name, type, parent, family, doubt, aliases FROM headwords WHERE curated"
        )
    }


def path_of(tree: dict[str, tuple], name: str) -> list[str]:
    """从根到它自己。"""
    out = [name]
    up = tree[name][1]
    while up and up in tree and up not in out:
        out.insert(0, up)
        up = tree[up][1]
    return out


def place_text(tree: dict[str, tuple], name: str) -> str:
    kind, parent, family, doubt, aliases = tree[name]
    lines = [f"- 类型：{kind}"]
    if aliases:
        lines.append(f"- 别名：{'、'.join(aliases)}")
    if family:
        label = "并古法" if family == "并古" else family.replace("·", "中的")
        lines.append(f"- 属于：{label}")
        same = [n for n, r in tree.items() if r[2] == family and n != name]
        if same:
            lines.append(f"- 同属{label}的还有：{'、'.join(same)}")
    up = path_of(tree, name)[:-1]
    if up:
        lines.append(f"- 上承：{' › '.join(up)}")
    elif kind == "道统":
        lines.append("- 这是一支根：没有上承")
    kids = [n for n, r in tree.items() if r[1] == name]
    for k in ("道统", "德", "势力"):
        mine = [n for n in kids if tree[n][0] == k]
        if mine:
            lines.append(f"- 下面挂的{k}：{'、'.join(mine)}")
    if doubt:
        lines.append(f"- 编者存疑：{doubt}")
    return "\n".join(lines)


def related_names(conn: psycopg.Connection, text: str, tree: dict[str, tuple]) -> list[str]:
    """相关词条能选的：树上的全部，加上材料里出现过的其他词头（人物不算，人物进执掌与传人）。"""
    rows = conn.execute(
        "SELECT name FROM headwords WHERE type = ANY(%s) AND status <> 'rejected'",
        (list(RELATED_TYPES),),
    ).fetchall()
    seen = [r[0] for r in rows if len(r[0]) >= 2 and r[0] in text]
    return list(dict.fromkeys([*tree, *seen]))


# ---------------------------------------------------------------------------
# 节点
# ---------------------------------------------------------------------------


def start(state: DaoState) -> Update:
    session = state.get("session_id") or dt.datetime.now().strftime("道论-%Y%m%d-%H%M%S")
    with connect() as conn:
        tree = tree_rows(conn)
        queue = list(state.get("names") or [])
        if state.get("all"):
            written = {r[0] for r in conn.execute("SELECT name FROM writeups WHERE kind = 'dao'")}
            queue += [n for n, r in tree.items() if r[0] in ("道统", "德") and n not in written]
    unknown = [n for n in queue if n not in tree or tree[n][0] not in ("道统", "德")]
    if unknown:
        raise ValueError(f"不在道统树上的道统或德：{unknown}（先在 daotong.py 里加上）")
    print(f"要写 {len(queue)} 条：{'、'.join(queue)}", flush=True)
    return {"session_id": session, "queue": queue, "results": []}


def pick(state: DaoState) -> Update:
    queue = state["queue"]
    current = queue[0] if queue else None
    if current:
        done = len(state["results"])
        print(f"\n[{done + 1}/{done + len(queue)}] {current}", flush=True)
    return {
        "queue": queue[1:],
        "current": current,
        "entry": None,
        "error": None,
        "spent_before": vars(_usage()),
    }


def write(state: DaoState) -> Update:
    name = state["current"]
    assert name
    with connect() as conn:
        tree = tree_rows(conn)
        text, material, chapters = named_material(conn, [name, *tree[name][4]])
        print(f"  材料 {len(material)} 条", flush=True)
        headwords = related_names(conn, text, tree)
        check = partial(
            check_dao, path=path_of(tree, name), family=tree[name][2], headwords=set(headwords)
        )
        job = Job(
            schema=DaoEntry,
            check=check,
            submit="submit_dao",
            description="提交道论词条（完整的一份）。",
            tools=[notes_tool(conn, material), *text_tools(conn)],
            model=_model(state),
            originals=paragraph_texts(conn),
        )
        out = run_writer(
            job,
            system=render("write/dao_system"),
            task=render(
                "write/dao",
                entry=name,
                place=place_text(tree, name),
                headwords="、".join(headwords),
                count=len(material),
                material=text or "（没有按名字找到的笔记，请用 search_notes 查）",
            ),
            trace=f"道论 {name}",
            material=material,
            chapters=chapters,
        )
    if out.result is None:
        return {"error": out.failed}
    return {"entry": out.result.model_dump()}


def _spent(state: DaoState) -> Usage:
    return _usage().since(Usage(**state["spent_before"]))


def store(state: DaoState) -> Update:
    name = state["current"]
    assert name
    entry = DaoEntry.model_validate(state["entry"])
    model = _model(state)
    content = entry.model_dump()
    style, _ = choose_style("dao")
    with connect() as conn:
        upto = conn.execute("SELECT max(block_no) FROM block_notes").fetchone()
        conn.execute(
            """
            INSERT INTO writeups (kind, name, content, upto_block, model)
            VALUES ('dao', %s, %s, %s, %s)
            ON CONFLICT (kind, name) DO UPDATE
              SET content = EXCLUDED.content, upto_block = EXCLUDED.upto_block,
                  model = EXCLUDED.model, created_at = now()
            """,
            (name, Jsonb(content), upto[0] if upto and upto[0] else 0, model),
        )
        mark_style(conn, "dao", name, style)
        conn.commit()
    spent = _spent(state)
    print(f"  ✓ {entry.epithet}。{spent.text()}", flush=True)
    result = {"name": name, "ok": True, "note": entry.epithet, "usage": spent.text(),
              "yuan": spent.yuan}  # fmt: skip
    return {"results": [*state["results"], result]}


def fail(state: DaoState) -> Update:
    spent = _spent(state)
    print(f"  ✗ 没写成：{state['error']}", flush=True)
    result = {"name": state["current"], "ok": False, "note": state["error"],
              "usage": spent.text(), "yuan": spent.yuan}  # fmt: skip
    return {"results": [*state["results"], result]}


def report(state: DaoState) -> Update:
    results = state["results"]
    ok = [r for r in results if r["ok"]]
    bad = [r for r in results if not r["ok"]]
    parts = [
        f"# 道论词条流水线报告（{state.get('session_id')}）",
        "",
        f"写成 {len(ok)} 条，没写成 {len(bad)} 条。合计用量：{_usage().text()}",
        "",
        "## 写成的",
        *[f"- {r['name']}：{r['note']}。{r['usage']}" for r in ok],
        "",
        "## 没写成的（再跑一次会重试）",
        *[f"- {r['name']}：{r['note']}。{r['usage']}" for r in bad],
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{state.get('session_id')}.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"\n报告：{path.relative_to(PROJECT_ROOT)}", flush=True)
    return {}


def after_pick(state: DaoState) -> str:
    return "write" if state["current"] else "report"


def after_write(state: DaoState) -> str:
    return "fail" if state["error"] else "store"


def build_dao():
    g = StateGraph(DaoState, input_schema=DaoInput)
    for name, fn in [
        ("start", start),
        ("pick", pick),
        ("write", write),
        ("store", store),
        ("fail", fail),
        ("report", report),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "start")
    g.add_edge("start", "pick")
    g.add_conditional_edges("pick", after_pick, ["write", "report"])
    g.add_conditional_edges("write", after_write, ["store", "fail"])
    g.add_edge("store", "pick")
    g.add_edge("fail", "pick")
    g.add_edge("report", END)
    return g.compile()


# LangGraph Studio 读取的就是这个对象（见 langgraph.json）
graph = build_dao()


def main() -> None:
    parser = argparse.ArgumentParser(description="道论词条流水线：挑词条 → 写 → 存 → 报告")
    parser.add_argument("names", nargs="*", help="指定的道统或德（会重写）")
    parser.add_argument("--all", action="store_true", help="树上还没写的道统和德全部写")
    parser.add_argument("--model", help="默认用 NOTES_MODEL")
    args = parser.parse_args()
    if not args.names and not args.all:
        parser.error("给词条名，或者加 --all")
    session = dt.datetime.now().strftime("道论-%Y%m%d-%H%M%S")
    state: DaoInput = {"session_id": session, "names": args.names, "all": args.all}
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
