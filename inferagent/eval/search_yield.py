"""问道的查阅有效率：每次查阅查到的东西，最后的回答用上了没有。

纯代码，不调模型、不花钱。读的是问道自己存的运行记录（data/ask.sqlite3 的 events 表）。

怎么算"用上"：一次查阅返回的笔记编号或原文位置（第几章第几段），只要有一个出现在
最终回答的引用或理由依据里，这次查阅就算有效。读原文（read）不经过 found 事件，
它要读的段落本身就是返回的东西。

没用上的分三种：
- 没返回：查了但什么都没拿到（结果为空，或运行中断）
- 重复：搜索词和前面某次一样，或返回的东西前面全看过了
- 没用上：拿到了新东西，但回答没引用

几个数：
- 有效率 = 有效次数 / 总次数
- 首次有效：第几次查阅才第一次查到用得上的东西（越靠后，说明开头方向越偏）
- 有效后又查：第一次有效以后还查了几次

用法（项目根目录）：
    uv run python -m inferagent.eval.search_yield <run_id>
    uv run python -m inferagent.eval.search_yield <run_id> --db 别的/ask.sqlite3 --json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

from inferagent.settings import get_settings

TOOL_NAMES = {"notes": "查笔记", "text": "搜原文", "read": "读原文"}
USED, EMPTY, REPEAT, UNUSED = "有效", "没返回", "重复", "没用上"


@dataclass
class Lookup:
    n: int  # 第几次查阅（从 1 数）
    tool: str  # notes / text / read
    query: str  # 搜索词；读原文没有
    returned: bool  # 拿到结果没有
    notes: set[int] = field(default_factory=set)
    places: set[str] = field(default_factory=set)
    kind: str = ""  # 有效 / 没返回 / 重复 / 没用上


def load_events(db: Path, run_id: str) -> list[dict]:
    with sqlite3.connect(db) as conn:
        rows = conn.execute(
            "SELECT payload FROM events WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()
    if not rows:
        raise SystemExit(f"{db} 里没有运行记录 {run_id}")
    return [json.loads(p) for (p,) in rows]


def used_in_answer(answer: dict) -> tuple[set[int], set[str]]:
    """回答引用到的笔记编号和原文位置：正文角标 + 理由的依据。"""
    notes: set[int] = set()
    places: set[str] = set()
    for cite in answer.get("cites", []):
        if cite["kind"] == "text":
            places.add(cite["place"])
            notes |= {n["id"] for n in cite.get("notes", [])}
        else:
            notes.add(cite["note"]["id"])
    for reason in answer.get("reasons", []):
        notes |= set(reason.get("note_ids", []))
        places |= set(reason.get("places", []))
    return notes, places


def pair_lookups(events: list[dict]) -> list[Lookup]:
    """把每次 search 和它的 found 配上。

    模型一次可能同时发几次查阅：几个 search 连着来，found 按同样的顺序跟在后面，
    所以每种工具各排一个队，found 来了就配给同工具最早还没配上的那次 search。
    """
    lookups: list[Lookup] = []
    waiting: dict[str, deque[Lookup]] = {"notes": deque(), "text": deque()}
    for e in events:
        if e["type"] == "search":
            is_read = e["tool"] == "read"
            lookup = Lookup(
                n=len(lookups) + 1,
                tool=e["tool"],
                query=e.get("query", ""),
                returned=is_read,
                places=set(e.get("places", [])) if is_read else set(),
            )
            lookups.append(lookup)
            if e["tool"] in waiting:
                waiting[e["tool"]].append(lookup)
        elif e["type"] == "found" and waiting.get(e["tool"]):
            lookup = waiting[e["tool"]].popleft()
            lookup.returned = True
            lookup.notes = {n["id"] for n in e.get("notes", [])}
            lookup.places = set(e.get("places", []))
    return lookups


def classify(lookups: list[Lookup], used_notes: set[int], used_places: set[str]) -> None:
    seen_queries: set[str] = set()
    seen_items: set[tuple[str, object]] = set()
    for lk in lookups:
        items = {("note", i) for i in lk.notes} | {("place", p) for p in lk.places}
        if lk.notes & used_notes or lk.places & used_places:
            lk.kind = USED
        elif not lk.returned or not items:
            lk.kind = EMPTY
        elif (lk.query and lk.query in seen_queries) or items <= seen_items:
            lk.kind = REPEAT
        else:
            lk.kind = UNUSED
        if lk.query:
            seen_queries.add(lk.query)
        seen_items |= items


def score(events: list[dict]) -> dict:
    answer = next((e for e in events if e["type"] == "answer"), None)
    if answer is None:
        ended = events[-1]["type"] if events else "没有事件"
        return {"ok": False, "reason": f"这次运行没有回答（最后一个事件：{ended}）"}
    used_notes, used_places = used_in_answer(answer)
    lookups = pair_lookups(events)
    classify(lookups, used_notes, used_places)

    total = len(lookups)
    useful = [lk for lk in lookups if lk.kind == USED]
    first = useful[0].n if useful else None
    return {
        "ok": True,
        "lookups": total,
        "useful": len(useful),
        "yield": round(len(useful) / total, 3) if total else None,
        "first_useful": first,
        "after_first": total - first if first else None,
        "kinds": dict(Counter(lk.kind for lk in lookups)),
        "by_tool": {
            tool: {
                "lookups": sum(lk.tool == tool for lk in lookups),
                "useful": sum(lk.tool == tool and lk.kind == USED for lk in lookups),
            }
            for tool in TOOL_NAMES
        },
        "cited": {"notes": len(used_notes), "places": len(used_places)},
        "useful_lookups": [{"n": lk.n, "tool": lk.tool, "query": lk.query} for lk in useful],
    }


def report(result: dict) -> str:
    if not result["ok"]:
        return result["reason"]
    total, useful = result["lookups"], result["useful"]
    lines = [
        f"查阅 {total} 次，用上 {useful} 次（{result['yield']:.0%}）",
        f"第一次用上：第 {result['first_useful']} 次；之后又查了 {result['after_first']} 次"
        if result["first_useful"]
        else "没有一次查阅被回答用上",
        "按工具："
        + "，".join(
            f"{TOOL_NAMES[t]} {v['useful']}/{v['lookups']}"
            for t, v in result["by_tool"].items()
            if v["lookups"]
        ),
        "按结果：" + "，".join(f"{k} {v}" for k, v in result["kinds"].items()),
        f"回答引用：笔记 {result['cited']['notes']} 条，原文 {result['cited']['places']} 段",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="问道的查阅有效率（不调模型）")
    parser.add_argument("run_id")
    parser.add_argument("--db", type=Path, default=None, help="默认是设置里的 ask_db_path")
    parser.add_argument("--json", action="store_true", help="输出 JSON（给脚本用）")
    args = parser.parse_args()
    result = score(load_events(args.db or get_settings().ask_db_path, args.run_id))
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else report(result))


if __name__ == "__main__":
    main()
