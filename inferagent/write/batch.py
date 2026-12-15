"""批量撰写的公共外壳（LangGraph）：一份名单，并行写，写一篇存一篇，最后一份报告。

    start ─(Send，每篇一份)→ one × N ─全部做完→ report → END

- 并行：start 把名单分发出去，同时写 workers 篇（默认 WORKERS，压力交给 DeepSeek）；
  查向量库另有全进程限流（agent.MILVUS_SLOTS）。
- 存库：每篇写完立刻存，存的那一段由调用方放在 STORE 锁里，一篇一篇来，不攒到最后。
- 失败：一篇写不成（work 抛 RuntimeError / ValueError）只记进报告，别的照写。
- 用量：每篇单独记一份，做完合到总数里（并行时不能拿总数前后相减）。

势力志、道论、玄理、改写来源都用它，各自只提供「名单怎么定」（plan）和「一篇怎么写、怎么存」（work）。
"""

from __future__ import annotations

import argparse
import datetime as dt
import operator
import threading
from collections.abc import Callable
from typing import Annotated, Any, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from inferagent.notes.graph import LANGFUSE
from inferagent.settings import PROJECT_ROOT, get_settings
from inferagent.write.agent import SESSION, USAGE, Usage

REPORTS = PROJECT_ROOT / "data" / "reports"
WORKERS = 8  # 同时写几篇
STORE = threading.Lock()  # 存库一篇一篇来：work 里存库的那一段放在这把锁里

Update = dict[str, Any]


class BatchInput(TypedDict):
    names: NotRequired[list[str]]  # 指定的（会重写）
    all: NotRequired[bool]  # 名单里还没写的全部
    model: NotRequired[str]
    session_id: NotRequired[str]


class BatchState(BatchInput):
    queue: list[str]
    results: Annotated[list[dict], operator.add]  # 每篇：{name, ok, note, usage, yuan}


class OneState(TypedDict):
    name: str
    model: str


def build_batch(
    *,
    title: str,
    prefix: str,
    plan: Callable[[list[str], bool], list[str]],
    work: Callable[[str, str], str],
):
    """title：报告标题；prefix：session 名前缀（如「势力志」）。
    plan(指定的名字, 是否 --all) → 要写的名单（不认识的名字在这里抛 ValueError）；
    work(名字, 模型) → 一句话结果（写进报告），写不成抛 RuntimeError / ValueError。"""

    def model_of(state: BatchInput) -> str:
        return state.get("model") or get_settings().notes_model

    def start(state: BatchState) -> Update:
        session = state.get("session_id") or dt.datetime.now().strftime(f"{prefix}-%Y%m%d-%H%M%S")
        queue = plan(list(state.get("names") or []), bool(state.get("all")))
        print(f"要写 {len(queue)} 条：{'、'.join(queue)}", flush=True)
        return {"session_id": session, "queue": queue}

    def fan_out(state: BatchState) -> list[Send] | str:
        if not state["queue"]:
            return "report"
        return [Send("one", {"name": n, "model": model_of(state)}) for n in state["queue"]]

    def one(state: OneState) -> Update:
        name = state["name"]
        total = USAGE.get()
        mine = Usage()
        token = USAGE.set(mine)
        try:
            note = work(name, state["model"])
            print(f"  ✓ {name}：{note}。{mine.text()}", flush=True)
            result = {"name": name, "ok": True, "note": note}
        except (RuntimeError, ValueError) as e:  # 写不成或没有材料：跳过这一条
            print(f"  ✗ {name} 没写成：{e}", flush=True)
            result = {"name": name, "ok": False, "note": str(e)}
        finally:
            USAGE.reset(token)
            if total is not None:
                total.merge(mine)
        return {"results": [result | {"usage": mine.text(), "yuan": mine.yuan}]}

    def report(state: BatchState) -> Update:
        results = state.get("results") or []
        ok = [r for r in results if r["ok"]]
        bad = [r for r in results if not r["ok"]]
        u = USAGE.get()
        parts = [
            f"# {title}（{state.get('session_id')}）",
            "",
            f"写成 {len(ok)} 条，没写成 {len(bad)} 条。合计用量：{(u or Usage()).text()}",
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
        print(f"\n报告：{path}", flush=True)
        return {}

    g = StateGraph(BatchState, input_schema=BatchInput)
    g.add_node("start", start)
    g.add_node("one", one)
    g.add_node("report", report)
    g.add_edge(START, "start")
    g.add_conditional_edges("start", fan_out, ["one", "report"])
    g.add_edge("one", "report")  # 分发出去的全部做完，才到报告
    g.add_edge("report", END)
    return g.compile()


def run_cli(
    graph: Any,
    *,
    prefix: str,
    description: str,
    add_args: Callable[[argparse.ArgumentParser], None] | None = None,
    before: Callable[[argparse.Namespace], bool] | None = None,
    stale: Callable[[], dict[str, int]] | None = None,
) -> None:
    """命令行入口：名字 / --all / --stale / --model / --workers。
    add_args 加自己的参数；before(args) 返回 True 表示已经处理完（如 --seed），不再跑流水线；
    stale() 返回 {名字: 新材料条数}，给了就多一个 --stale：只重写成稿后攒够新材料的。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("names", nargs="*", help="指定的名字（会重写）")
    parser.add_argument("--all", action="store_true", help="名单里还没写的全部")
    parser.add_argument("--model", help="默认用 NOTES_MODEL")
    parser.add_argument(
        "--workers", type=int, default=WORKERS, help=f"同时写几条（默认 {WORKERS}）"
    )
    if stale is not None:
        parser.add_argument("--stale", action="store_true", help="成稿后攒够新材料的，重写")
    if add_args is not None:
        add_args(parser)
    args = parser.parse_args()
    if before is not None and before(args):
        return
    if stale is not None and args.stale:
        found = stale()
        if not found:
            print("没有攒够新材料的词条，不用重写")
            return
        print("有新材料：" + "、".join(f"{n}（{c} 条）" for n, c in found.items()))
        args.names = [*args.names, *(n for n in found if n not in args.names)]
    if not args.names and not args.all:
        parser.error("给名字，或者加 --all")
    session = dt.datetime.now().strftime(f"{prefix}-%Y%m%d-%H%M%S")
    state: BatchInput = {"session_id": session, "names": args.names, "all": args.all}
    if args.model:
        state["model"] = args.model
    total = Usage()
    tokens = (SESSION.set(session), USAGE.set(total))
    print(f"开始（Langfuse session：{session}，同时写 {args.workers} 条）", flush=True)
    try:
        graph.invoke(state, {"recursion_limit": 10_000, "max_concurrency": args.workers})
    finally:
        print(f"合计：{total.text()}", flush=True)
        USAGE.reset(tokens[1])
        SESSION.reset(tokens[0])
        if LANGFUSE is not None:
            LANGFUSE.flush()
