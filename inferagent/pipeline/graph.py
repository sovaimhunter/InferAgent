"""导入流水线（LangGraph）：首次导入和以后的增量更新走同一条路。

    清理原文 → 对比并追加 → 2 级改动？→ 是：停下报告
                           → 否：切新块 → 建原文向量 → 补写缺的笔记 → 报告

每一步要做多少都按数据库现状算（还没切块的段落、向量建到的位置、还没笔记的块），
所以跑到一半断了，再跑一次会自动接着做。

观测：一次运行一个 Langfuse session。流水线本身一条 trace（"导入流水线"），
每块笔记各一条 trace（"第N块笔记"），都挂在同一个 session 下。

用法：
    uv run python -m inferagent.pipeline.graph                  完整跑一次
    uv run python -m inferagent.pipeline.graph --max-blocks 3   这次最多写 3 块笔记（试跑）
    uv run langgraph dev                                        在 Studio 里看图、运行
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from inferagent.clean import clean_text
from inferagent.db import connect
from inferagent.index_vectors import index_raw_after, refresh_windows
from inferagent.notes.graph import LANGFUSE, callbacks, write_missing
from inferagent.pipeline.diff import diff_source
from inferagent.pipeline.store import apply_diff, cut_new_blocks, load_stored
from inferagent.settings import get_settings
from inferagent.source import check_chapter_numbers, parse_paragraphs
from inferagent.vectors import client as milvus_client

Update = dict[str, Any]


class PipelineInput(TypedDict):
    raw_path: NotRequired[str]  # 原件位置，不填就用 settings.raw_novel_path
    max_blocks: NotRequired[int]  # 这次最多写几块笔记，不填就全部写完
    until_block: NotRequired[int]  # 只写到这一块为止（含），断了重跑也不会写过头
    stop_at: NotRequired[str]  # 北京时间 "HH:MM"：到这个时间就不再开始写新的块
    session_id: NotRequired[str]  # Langfuse session，不填就按时间生成


class PipelineState(PipelineInput):
    level: int  # 对比结果：0 没改动，1 原地改了字，2 段落号会错位（停下）
    edited_pids: list[int]  # 1 级改动改了哪些段落
    new_blocks: list[int]  # 这次新切的块
    report: list[str]  # 每一步的报告，按顺序


def _session(state: PipelineState) -> str:
    return state.get("session_id") or dt.datetime.now().strftime("导入-%Y%m%d-%H%M%S")


def clean_source(state: PipelineState) -> Update:
    """清理原件，写到 novel_path。"""
    s = get_settings()
    raw = Path(state.get("raw_path") or s.raw_novel_path)
    text, report = clean_text(raw.read_text(encoding="utf-8"))
    s.novel_path.write_text(text, encoding="utf-8")
    return {"session_id": _session(state), "report": [f"【清理】{raw.name}\n{report.text()}"]}


def compare_and_append(state: PipelineState) -> Update:
    """和已导入的对比；不是 2 级改动就写进数据库（一个事务）。

    对比和写入放在一个节点里：首次导入时新段落有 18 万段，不在流程状态里传来传去。
    """
    paragraphs = parse_paragraphs(get_settings().novel_path.read_text(encoding="utf-8"))
    check_chapter_numbers(paragraphs)
    with connect() as conn:
        diff = diff_source(load_stored(conn), paragraphs)
        lines = [f"【对比】{diff.text()}"]
        if diff.level == 2:
            return {"level": 2, "edited_pids": [], "report": [*state["report"], *lines]}
        applied = apply_diff(conn, diff)
    if applied.changed_blocks:
        lines.append(f"原文有改动的块（笔记按旧原文写的，可能要重写）：{applied.changed_blocks}")
    return {
        "level": diff.level,
        "edited_pids": [pid for pid, _, _ in diff.edited],
        "report": [*state["report"], *lines],
    }


def stop(state: PipelineState) -> Update:
    message = "【停下】有章节段数或顺序变了，段落号会错位，没有写入任何东西。请人工处理后再跑。"
    return {"report": [*state["report"], message]}


def cut(state: PipelineState) -> Update:
    with connect() as conn:
        blocks = cut_new_blocks(conn)
    line = f"【切块】新切 {len(blocks)} 块"
    if blocks:
        line += f"：第 {blocks[0].no}–{blocks[-1].no} 块"
    return {"new_blocks": [b.no for b in blocks], "report": [*state["report"], line]}


def index(state: PipelineState) -> Update:
    model = get_settings().embedding_model
    mc = milvus_client()
    with connect() as conn:
        refreshed = refresh_windows(conn, mc, model, state["edited_pids"])
        written = index_raw_after(conn, mc, model)
    line = f"【原文向量】新写 {written} 个窗口，因改字重算 {refreshed} 个"
    return {"report": [*state["report"], line]}


def notes(state: PipelineState) -> Update:
    results = write_missing(
        session_id=state.get("session_id"),
        limit=state.get("max_blocks"),
        until_block=state.get("until_block"),
        stop_at=_deadline(state.get("stop_at")),
        on_block=lambda r: print(
            f"  第 {r['block_no']} 块：{r['status']}，{r['items']} 条，"
            f"查阅 {r['lookups']} 次，重新提交 {r['retries']} 次",
            flush=True,
        ),
    )
    review = [r["block_no"] for r in results if r["status"] != "ok"]
    line = f"【笔记】写了 {len(results)} 块"
    if review:
        line += f"，需要复查 {len(review)} 块：{review}"
    return {"report": [*state["report"], line]}


BEIJING = dt.timezone(dt.timedelta(hours=8))


def _deadline(hhmm: str | None) -> dt.datetime | None:
    """北京时间 "09:00" → 下一个 9:00（今天还没到就是今天，已经过了就是明天）。"""
    if not hhmm:
        return None
    hour, minute = map(int, hhmm.split(":"))
    now = dt.datetime.now(BEIJING)
    deadline = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return deadline if deadline > now else deadline + dt.timedelta(days=1)


def after_compare(state: PipelineState) -> str:
    return "stop" if state["level"] == 2 else "cut"


def build_pipeline():
    g = StateGraph(PipelineState, input_schema=PipelineInput)
    g.add_node("clean", clean_source)
    g.add_node("compare", compare_and_append)
    g.add_node("stop", stop)
    g.add_node("cut", cut)
    g.add_node("index", index)
    g.add_node("notes", notes)
    g.add_edge(START, "clean")
    g.add_edge("clean", "compare")
    g.add_conditional_edges("compare", after_compare, ["stop", "cut"])
    g.add_edge("stop", END)
    g.add_edge("cut", "index")
    g.add_edge("index", "notes")
    g.add_edge("notes", END)
    return g.compile()


# LangGraph Studio 读取的就是这个对象（见 langgraph.json）
pipeline = build_pipeline().with_config(
    {
        "callbacks": callbacks(),
        "metadata": {"langfuse_trace_name": "导入流水线", "langfuse_tags": ["pipeline"]},
    }
)


def main() -> None:
    parser = argparse.ArgumentParser(description="导入流水线：清理 → 对比追加 → 切块 → 向量 → 笔记")
    parser.add_argument("--raw", help="原件位置，不填就用 data/raw/source.txt")
    parser.add_argument("--max-blocks", type=int, help="这次最多写几块笔记（试跑用）")
    parser.add_argument("--until-block", type=int, help="只写到这一块为止（含）")
    parser.add_argument("--stop-at", help="北京时间 HH:MM，到点就不再开始写新的块，例如 09:00")
    args = parser.parse_args()

    session = dt.datetime.now().strftime("导入-%Y%m%d-%H%M%S")
    state: PipelineInput = {"session_id": session}
    if args.raw:
        state["raw_path"] = args.raw
    if args.max_blocks is not None:
        state["max_blocks"] = args.max_blocks
    if args.until_block is not None:
        state["until_block"] = args.until_block
    if args.stop_at:
        state["stop_at"] = args.stop_at
    print(f"开始导入（Langfuse session：{session}）", flush=True)
    try:
        # 每一步做完就打印这一步的报告，不等全部跑完（全书要跑很久，看得到进度才放心）
        config: Any = {"metadata": {"langfuse_session_id": session}}
        for update in pipeline.stream(state, config, stream_mode="updates"):
            for step in update.values():
                if step and step.get("report"):
                    print(step["report"][-1] + "\n", flush=True)
                    if step["report"][-1].startswith("【原文向量】"):
                        print("【笔记】开始写，每写完一块打印一行（每块约 45 秒）", flush=True)
    finally:
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
