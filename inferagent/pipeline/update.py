"""新章增量更新总流水线。

    增量导入原文与笔记
      → 计算受影响的已有列传、势力志
      → 世系与人物事实增量更新
      → 只重写受影响列传
      → 并行重写受影响势力志
      → 报告

原来的 ``inferagent.pipeline.graph`` 仍是纯导入命令；这条命令把展示层也接上：

    uv run python -m inferagent.pipeline.update

每个下游产物都用自己的数据库进度判断是否过期。中途断开后重跑同一命令，已经成功的不会
再次入队，失败的仍保持旧进度并自动重试。
"""

from __future__ import annotations

import argparse
import datetime as dt
from typing import Any, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE, callbacks
from inferagent.pipeline.derived import plan as derived_plan
from inferagent.pipeline.graph import PipelineInput
from inferagent.pipeline.graph import pipeline as import_pipeline
from inferagent.settings import PROJECT_ROOT, get_settings
from inferagent.write.agent import SESSION, USAGE, Usage
from inferagent.write.batch import BatchInput
from inferagent.write.faction import graph as faction_graph
from inferagent.write.lineage import LineageInput
from inferagent.write.lineage import lineage as lineage_graph
from inferagent.write.persons import PersonsInput
from inferagent.write.persons import graph as persons_graph

REPORTS = PROJECT_ROOT / "data" / "reports"
Update = dict[str, Any]


class IncrementalInput(TypedDict):
    raw_path: NotRequired[str]
    max_blocks: NotRequired[int]
    until_block: NotRequired[int]
    stop_at: NotRequired[str]
    workers: NotRequired[int]
    model: NotRequired[str]
    session_id: NotRequired[str]
    skip_import: NotRequired[bool]
    skip_lineage: NotRequired[bool]
    plan_only: NotRequired[bool]


class IncrementalState(IncrementalInput):
    level: int
    import_report: list[str]
    people: list[str]
    factions: list[str]
    lineage_report: list[str]
    lineage_failed: list[str]
    person_results: list[dict]
    faction_results: list[dict]
    report_path: str
    message: str


def _session(state: IncrementalInput) -> str:
    return state.get("session_id") or dt.datetime.now().strftime("新章更新-%Y%m%d-%H%M%S")


def _workers(state: IncrementalInput) -> int:
    return max(1, state.get("workers") or 4)


def _model(state: IncrementalInput) -> str:
    return state.get("model") or get_settings().notes_model


def _usage() -> Usage:
    usage = USAGE.get()
    return Usage(**vars(usage)) if usage else Usage()


def ingest(state: IncrementalState) -> Update:
    """调用现有纯导入图；它本身按数据库现状追加、续写，不会重跑旧块。"""
    if state.get("skip_import") or state.get("plan_only"):
        return {
            "level": 0,
            "import_report": ["【导入】跳过，只检查尚未完成的展示层更新"],
            "message": "【导入】跳过",
        }
    payload: PipelineInput = {"session_id": _session(state)}
    raw_path = state.get("raw_path")
    max_blocks = state.get("max_blocks")
    until_block = state.get("until_block")
    stop_at = state.get("stop_at")
    if raw_path is not None:
        payload["raw_path"] = raw_path
    if max_blocks is not None:
        payload["max_blocks"] = max_blocks
    if until_block is not None:
        payload["until_block"] = until_block
    if stop_at is not None:
        payload["stop_at"] = stop_at
    result = import_pipeline.invoke(payload, {"recursion_limit": 100_000})
    report = list(result.get("report") or [])
    return {
        "level": int(result.get("level") or 0),
        "import_report": report,
        "message": report[-1] if report else "【导入】完成",
    }


def after_ingest(state: IncrementalState) -> str:
    return "report" if state["level"] == 2 else "plan"


def plan_updates(state: IncrementalState) -> Update:
    with connect() as conn:
        pending = derived_plan(conn)
    line = (
        f"【影响范围】列传 {len(pending.people)} 位、势力志 {len(pending.factions)} 篇"
        f"；人物：{'、'.join(pending.people) or '无'}"
        f"；势力：{'、'.join(pending.factions) or '无'}"
    )
    return {"people": pending.people, "factions": pending.factions, "message": line}


def update_lineage(state: IncrementalState) -> Update:
    if state.get("plan_only") or state.get("skip_lineage"):
        return {
            "lineage_report": ["【谱系】跳过"],
            "lineage_failed": [],
            "message": "【谱系】跳过",
        }
    payload: LineageInput = {
        "session_id": f"{_session(state)}-世系",
        "fact_workers": _workers(state),
        "model": _model(state),
    }
    result = lineage_graph.invoke(payload, {"recursion_limit": 100_000})
    report = list(result.get("report") or [])
    failed = list(result.get("failed") or [])
    return {
        "lineage_report": report,
        "lineage_failed": failed,
        "message": f"【谱系】完成，失败 {len(failed)} 项",
    }


def update_people(state: IncrementalState) -> Update:
    names = state.get("people") or []
    if state.get("plan_only") or not names:
        return {"person_results": [], "message": "【列传】没有要重写的人"}
    payload: PersonsInput = {
        "session_id": f"{_session(state)}-列传",
        "names": names,
        "model": _model(state),
    }
    result = persons_graph.invoke(payload, {"recursion_limit": 100_000})
    rows = list(result.get("results") or [])
    ok = sum(bool(row.get("ok")) for row in rows)
    return {
        "person_results": rows,
        "message": f"【列传】重写成功 {ok}/{len(names)} 位",
    }


def update_factions(state: IncrementalState) -> Update:
    names = state.get("factions") or []
    if state.get("plan_only") or not names:
        return {"faction_results": [], "message": "【势力志】没有要重写的势力"}
    payload: BatchInput = {
        "session_id": f"{_session(state)}-势力志",
        "names": names,
        "model": _model(state),
    }
    result = faction_graph.invoke(
        payload,
        {"recursion_limit": 100_000, "max_concurrency": _workers(state)},
    )
    rows = list(result.get("results") or [])
    ok = sum(bool(row.get("ok")) for row in rows)
    return {
        "faction_results": rows,
        "message": f"【势力志】重写成功 {ok}/{len(names)} 篇",
    }


def _result_lines(rows: list[dict]) -> list[str]:
    if not rows:
        return ["- 无"]
    return [
        f"- {row.get('name')}：{'成功' if row.get('ok') else '失败'}；{row.get('note', '')}"
        for row in rows
    ]


def write_report(state: IncrementalState) -> Update:
    session = _session(state)
    people = state.get("people") or []
    factions = state.get("factions") or []
    parts = [
        f"# 新章增量更新（{session}）",
        "",
        "## 导入",
        *(state.get("import_report") or ["【导入】没有报告"]),
        "",
        "## 影响范围",
        f"- 列传：{len(people)} 位（{'、'.join(people) or '无'}）",
        f"- 势力志：{len(factions)} 篇（{'、'.join(factions) or '无'}）",
        "",
        "## 谱系与人物事实",
        *(state.get("lineage_report") or ["【谱系】未运行"]),
        *[f"- 失败：{item}" for item in state.get("lineage_failed") or []],
        "",
        "## 人物列传",
        *_result_lines(state.get("person_results") or []),
        "",
        "## 势力志",
        *_result_lines(state.get("faction_results") or []),
        "",
        "## 展示层模型用量",
        f"- {_usage().text()}",
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{session}.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return {"report_path": str(path), "message": f"【报告】{path.relative_to(PROJECT_ROOT)}"}


def build_update():
    graph = StateGraph(IncrementalState, input_schema=IncrementalInput)
    graph.add_node("ingest", ingest)
    graph.add_node("plan", plan_updates)
    graph.add_node("lineage", update_lineage)
    graph.add_node("people", update_people)
    graph.add_node("factions", update_factions)
    graph.add_node("report", write_report)
    graph.add_edge(START, "ingest")
    graph.add_conditional_edges("ingest", after_ingest, ["plan", "report"])
    graph.add_edge("plan", "lineage")
    graph.add_edge("lineage", "people")
    graph.add_edge("people", "factions")
    graph.add_edge("factions", "report")
    graph.add_edge("report", END)
    return graph.compile().with_config(
        {
            "callbacks": callbacks(),
            "metadata": {"langfuse_trace_name": "新章增量更新", "langfuse_tags": ["pipeline"]},
        }
    )


update = build_update()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="新章增量更新：导入 → 谱系与人物事实 → 受影响列传 → 受影响势力志"
    )
    parser.add_argument("--raw", help="原件位置，不填就用 data/raw/source.txt")
    parser.add_argument("--max-blocks", type=int, help="本次最多写几个新笔记块")
    parser.add_argument("--until-block", type=int, help="只写到这一块为止（含）")
    parser.add_argument("--stop-at", help="北京时间 HH:MM，到点不再开始新笔记块")
    parser.add_argument("--workers", type=int, default=4, help="人物核实和势力志并发数")
    parser.add_argument("--model", help="展示层默认用 NOTES_MODEL")
    parser.add_argument("--skip-import", action="store_true", help="原文笔记已导入，只续跑展示层")
    parser.add_argument("--skip-lineage", action="store_true", help="这次不更新谱系和人物事实")
    parser.add_argument(
        "--plan-only", action="store_true", help="不导入、不调用模型，只报告当前受影响名单"
    )
    args = parser.parse_args()

    session = dt.datetime.now().strftime("新章更新-%Y%m%d-%H%M%S")
    state: IncrementalInput = {
        "session_id": session,
        "workers": args.workers,
        "skip_import": args.skip_import,
        "skip_lineage": args.skip_lineage,
        "plan_only": args.plan_only,
    }
    for arg, key in [
        (args.raw, "raw_path"),
        (args.max_blocks, "max_blocks"),
        (args.until_block, "until_block"),
        (args.stop_at, "stop_at"),
        (args.model, "model"),
    ]:
        if arg is not None:
            state[key] = arg  # type: ignore[literal-required]

    total = Usage()
    tokens = (SESSION.set(session), USAGE.set(total))
    print(f"开始（Langfuse session：{session}，展示层并发 {max(1, args.workers)}）", flush=True)
    try:
        config: Any = {
            "recursion_limit": 100_000,
            "metadata": {"langfuse_session_id": session},
        }
        for event in update.stream(state, config, stream_mode="updates"):
            for step in event.values():
                if step and step.get("message"):
                    print(step["message"] + "\n", flush=True)
    finally:
        print(f"展示层合计：{total.text()}", flush=True)
        USAGE.reset(tokens[1])
        SESSION.reset(tokens[0])
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
