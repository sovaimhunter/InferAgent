"""逐块写笔记的 Agent（LangGraph）。一次运行按顺序处理 count 块（默认 3 块）。

外层流程：一块接一块地处理，因为每块都要用到上一块的笔记当前文。

    开始 → 写一块（子流程）→ 收集结果 → 还有下一块？→ 写一块 …… → 结束

写一块（子流程）：

    准备材料 → 查阅 ⇄ 工具（模型自己决定查不查，最多 MAX_LOOKUPS 次）
             → 提交笔记（模型调用 submit_notes）→ 检查 → 合格：保存
                                                    → 不合格：错误作为工具结果交回 → 重新提交
    检查 = 结构对不对（pydantic）+ 内容规则对不对（check_notes：出处、说话人、依据编号……）
    最多重新提交 MAX_RETRIES 次；还不合格就标"需要复查"照样保存，接着跑下一块，不让整批停下
    保存 = 写进 PostgreSQL + 把这一块的笔记写进 Milvus

观测：运行时挂上 Langfuse 的回调，每个节点、每次模型调用、每次工具调用都会出现在 Langfuse 的
trace 树上。LangSmith 的云端上报明确关闭，原文不发到外部。

用法：
    uv run langgraph dev                                   在 LangGraph Studio 里运行
    uv run python -m inferagent.notes.graph --start 1      命令行直接跑 3 块
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
from collections.abc import Callable
from contextlib import contextmanager
from typing import Annotated, Any, NotRequired, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from opentelemetry import context as otel_context
from pydantic import ValidationError

from inferagent.db import connect
from inferagent.index_vectors import index_notes
from inferagent.notes.check import check_notes, tidy_notes
from inferagent.notes.context import load_block
from inferagent.notes.models import SUBMIT, chat_model, writer
from inferagent.notes.schema import BlockNotes
from inferagent.notes.store import save_notes
from inferagent.notes.tools import TOOLS
from inferagent.prompts import render
from inferagent.settings import get_settings
from inferagent.vectors import client as milvus_client

# 原文不能发到 LangSmith 云端：不管环境里怎么设置，这里都关掉
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

MAX_LOOKUPS = 5  # 每块最多调用几次查阅工具
MAX_RETRIES = 2  # 检查不合格时最多重新提交几次
MAX_SHOWN_PROBLEMS = 30  # 交回给模型的问题最多列几条
DEFAULT_COUNT = 3  # 一次运行处理几块


# ---------------------------------------------------------------------------
# 状态
# ---------------------------------------------------------------------------


# 节点函数只返回自己改动的字段，所以返回类型写成 Update，而不是完整的状态
Update = dict[str, Any]


class BlockState(TypedDict):
    """写一块笔记的子流程状态。"""

    block_no: int
    first_pid: int
    last_pid: int
    messages: Annotated[list[AnyMessage], add_messages]  # 和模型的整段对话（查阅、提交、检查结果）
    lookups: int  # 已经调用了几次工具
    seen_pids: list[int]  # 这一块里看到过的前文段落号（前文材料 + 工具返回），依据只认这些
    seen_note_ids: list[int]  # 这一块里看到过的笔记编号
    attempts: int  # 已经提交了几次
    notes: dict  # 最近一次结构合格的笔记（BlockNotes 的字典形式）；还没有就是空字典
    problems: list[str]  # notes 的问题；还没有结构合格的笔记时，是最近一次提交的结构错误
    result: dict  # 这一块的处理结果，交回外层


class RunInput(TypedDict):
    """运行时要输入的内容（Studio 里显示的输入框）。"""

    start_block: int  # 从第几块开始
    count: NotRequired[int]  # 处理几块，不填就是 DEFAULT_COUNT


class RunState(TypedDict):
    """外层流程状态。"""

    start_block: int
    count: NotRequired[int]
    block_no: int  # 正在处理的块
    result: dict  # 子流程刚交回的结果
    results: list[dict]  # 本次运行处理过的所有块


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------


def _structure_errors(exc: ValidationError) -> list[str]:
    """把 pydantic 的错误写成模型看得懂的话，例如「items 第 4 条 → kind：Input should be ...」。"""
    errors = []
    for e in exc.errors():
        path = []
        for part in e["loc"]:
            path.append(f"第 {part + 1} 条" if isinstance(part, int) else str(part))
        got = repr(e.get("input"))[:60]
        errors.append(f"{' → '.join(path).replace(' → 第', ' 第')}：{e['msg']}（收到：{got}）")
    return errors


def _submitted(state: BlockState) -> tuple[BlockNotes | None, list[str]]:
    """取出最近一次提交的笔记并检查。返回 (结构合格的笔记或 None, 问题列表)。"""
    reply = state["messages"][-1]
    calls = reply.tool_calls if isinstance(reply, AIMessage) else []
    bad = reply.invalid_tool_calls if isinstance(reply, AIMessage) else []
    if not calls:
        if bad:
            return None, [f"提交的参数不是合法的 json：{str(bad[0].get('error'))[:300]}"]
        return None, [f"没有调用 {SUBMIT} 提交笔记"]
    try:
        notes = tidy_notes(BlockNotes.model_validate(calls[0]["args"]))
    except ValidationError as exc:
        return None, _structure_errors(exc)
    problems = check_notes(
        notes, state["first_pid"], state["last_pid"], state["seen_pids"], state["seen_note_ids"]
    )
    return notes, problems


def _feedback(reply: AnyMessage, problems: list[str], state: BlockState) -> list[AnyMessage]:
    """把问题交回给模型。

    它调用了工具，就作为工具结果交回（接口要求每个工具调用都要有结果，多出来的调用也要回）；
    没调用工具，就作为一句话提醒它。
    """
    text = render(
        "notes/resubmit",
        problems="\n".join(f"- {p}" for p in problems[:MAX_SHOWN_PROBLEMS]),
        more=f"（还有 {len(problems) - MAX_SHOWN_PROBLEMS} 个问题没列出）"
        if len(problems) > MAX_SHOWN_PROBLEMS
        else "",
        first_pid=state["first_pid"],
        last_pid=state["last_pid"],
    )
    ids = [c["id"] for c in getattr(reply, "tool_calls", [])]
    ids += [c["id"] for c in getattr(reply, "invalid_tool_calls", [])]
    ids = [i for i in ids if i]
    if not ids:
        return [HumanMessage(text)]
    return [
        ToolMessage(text if n == 0 else "只需要提交一次，这次调用已忽略。", tool_call_id=i)
        for n, i in enumerate(ids)
    ]


def _write_prompt(state: BlockState) -> HumanMessage:
    return HumanMessage(
        render(
            "notes/write",
            block_no=state["block_no"],
            first_pid=state["first_pid"],
            last_pid=state["last_pid"],
        )
    )


# ---------------------------------------------------------------------------
# 写一块：节点
# ---------------------------------------------------------------------------


def prepare(state: BlockState) -> Update:
    """读出本块原文和前文，拼成给模型的第一条消息。"""
    with connect() as conn:
        m = load_block(conn, state["block_no"])
    block_prompt = render(
        "notes/block",
        previous=m.previous or "（这是第一块，没有前文）",
        cards=m.cards or "（暂无）",
        block_no=m.block_no,
        first_pid=m.first_pid,
        last_pid=m.last_pid,
        text=m.text,
        max_lookups=MAX_LOOKUPS,
    )
    return {
        "first_pid": m.first_pid,
        "last_pid": m.last_pid,
        "messages": [SystemMessage(render("notes/system")), HumanMessage(block_prompt)],
        "lookups": 0,
        "seen_pids": m.previous_pids,
        "seen_note_ids": m.previous_note_ids,
        "attempts": 0,
        "notes": {},
        "problems": [],
    }


def research(state: BlockState) -> Update:
    """查阅阶段：模型决定要不要调用工具。查满次数后不再提供工具，它只能结束查阅。"""
    model = chat_model()
    if state["lookups"] < MAX_LOOKUPS:
        reply = model.bind_tools(TOOLS).invoke(state["messages"])
    else:
        reply = model.invoke(state["messages"])
    return {"messages": [reply]}


_tool_node = ToolNode(TOOLS)


def lookup(state: BlockState, config: RunnableConfig) -> Update:
    """执行模型要求的工具调用，记下次数，并从工具附件里收集这次看到的编号。"""
    calls = len(state["messages"][-1].tool_calls)  # type: ignore[union-attr]
    output = _tool_node.invoke(state, config)
    seen_pids, seen_note_ids = list(state["seen_pids"]), list(state["seen_note_ids"])
    for message in output["messages"]:
        found = getattr(message, "artifact", None) or {}
        seen_pids += found.get("pids", [])
        seen_note_ids += found.get("note_ids", [])
    return {
        "messages": output["messages"],
        "lookups": state["lookups"] + calls,
        "seen_pids": seen_pids,
        "seen_note_ids": seen_note_ids,
    }


def write(state: BlockState) -> Update:
    """让模型调用 submit_notes 提交笔记。

    第一次先给写笔记的要求；重新提交时，检查结果已经在对话里了。
    """
    new = [] if state["attempts"] else [_write_prompt(state)]
    reply = writer().invoke([*state["messages"], *new])
    return {"messages": [*new, reply], "attempts": state["attempts"] + 1}


def check(state: BlockState) -> Update:
    """检查刚提交的笔记：结构 + 内容规则。不合格就把问题交回给模型。"""
    notes, problems = _submitted(state)
    _score(f"第{state['block_no']}块·问题数", len(problems), "；".join(problems))
    update: Update = {}
    if notes is not None:
        update = {"notes": notes.model_dump(), "problems": problems}
    elif not state["notes"]:  # 还没有结构合格的笔记，记下结构错误
        update = {"problems": problems}
    if problems:
        update["messages"] = _feedback(state["messages"][-1], problems, state)
    return update


def save(state: BlockState) -> Update:
    """存进 PostgreSQL，再把这一块的笔记写进 Milvus（下一块查阅时就能按意思查到）。

    一直没有结构合格的笔记时，存一份空笔记、标"需要复查"，以后统一重跑这些块。
    """
    notes = BlockNotes.model_validate(state["notes"] or {"summary": [], "items": []})
    with connect() as conn:
        save_notes(conn, state["block_no"], notes, state["problems"])
        index_notes(conn, milvus_client(), get_settings().embedding_model, state["block_no"])
    return {
        "result": {
            "block_no": state["block_no"],
            "status": "ok" if not state["problems"] else "needs_review",
            "summary": [s.text for s in notes.summary],
            "items": len(notes.items),
            "lookups": state["lookups"],
            "retries": state["attempts"] - 1,
            "problems": state["problems"],
        }
    }


# 写一块：分支


def after_research(state: BlockState) -> str:
    last = state["messages"][-1]
    return "lookup" if isinstance(last, AIMessage) and last.tool_calls else "write"


def after_check(state: BlockState) -> str:
    passed = bool(state["notes"]) and not state["problems"]
    if passed or state["attempts"] > MAX_RETRIES:
        return "save"
    return "write"


def build_block_graph():
    g = StateGraph(BlockState)
    g.add_node("prepare", prepare)
    g.add_node("research", research)
    g.add_node("lookup", lookup)
    g.add_node("write", write)
    g.add_node("check", check)
    g.add_node("save", save)

    g.add_edge(START, "prepare")
    g.add_edge("prepare", "research")
    g.add_conditional_edges("research", after_research, ["lookup", "write"])
    g.add_edge("lookup", "research")
    g.add_edge("write", "check")
    g.add_conditional_edges("check", after_check, ["write", "save"])
    g.add_edge("save", END)
    return g.compile()


# ---------------------------------------------------------------------------
# 外层：一块接一块
# ---------------------------------------------------------------------------


def begin(state: RunState) -> Update:
    return {"block_no": state["start_block"], "results": []}


def collect(state: RunState) -> Update:
    return {"results": [*state["results"], state["result"]], "block_no": state["block_no"] + 1}


def more_blocks(state: RunState) -> str:
    done = len(state["results"])
    return "write_block" if done < state.get("count", DEFAULT_COUNT) else END


def build_graph():
    g = StateGraph(RunState, input_schema=RunInput)
    g.add_node("begin", begin)
    g.add_node("write_block", build_block_graph())  # 子流程：和外层共用 block_no、result 两个字段
    g.add_node("collect", collect)

    g.add_edge(START, "begin")
    g.add_edge("begin", "write_block")
    g.add_edge("write_block", "collect")
    g.add_conditional_edges("collect", more_blocks, ["write_block", END])
    return g.compile()


# ---------------------------------------------------------------------------
# 观测
# ---------------------------------------------------------------------------


def _langfuse() -> Langfuse | None:
    s = get_settings()
    if not (s.langfuse_host and s.langfuse_public_key and s.langfuse_secret_key.get_secret_value()):
        return None
    return Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key.get_secret_value(),
        base_url=s.langfuse_host,
        # 发送运行记录最多等 30 秒（默认 5 秒，本机 Langfuse 忙时会报 Failed to export spans）
        timeout=30,
        # 一批最多发 16 个 span（默认 512）。问道每次模型调用都带十几万字上下文，一个 span 常有
        # 几百 KB；测评并发 12 时一批超过服务端 16MB 上限被整批拒收（2026-12-14 丢了约 2500 个
        # span，3 道题的实验条目没进 Langfuse）。
        flush_at=16,
    )


LANGFUSE = _langfuse()


def _score(name: str, value: float, comment: str) -> None:
    """把核对结果记成 Langfuse 分数，挂在当前节点上。没配置 Langfuse 时什么都不做。"""
    if LANGFUSE is not None:
        LANGFUSE.score_current_span(name=name, value=value, comment=comment or None)


def callbacks() -> list[Any]:
    return [CallbackHandler(public_key=get_settings().langfuse_public_key)] if LANGFUSE else []


# LangGraph Studio 读取的就是这个对象（见 langgraph.json）
graph = build_graph().with_config(
    {
        "callbacks": callbacks(),
        "metadata": {"langfuse_trace_name": "逐块笔记", "langfuse_tags": ["notes"]},
        "recursion_limit": 200,
    }
)


# ---------------------------------------------------------------------------
# 补写缺的笔记（导入流水线用）
# ---------------------------------------------------------------------------

BLOCK_GRAPH = build_block_graph()


def missing_blocks(conn) -> list[int]:
    """还没有笔记的块，按块号排好。"""
    rows = conn.execute(
        "SELECT b.block_no FROM blocks b LEFT JOIN block_notes n USING (block_no)"
        " WHERE n.block_no IS NULL ORDER BY 1"
    )
    return [row[0] for row in rows]


@contextmanager
def _fresh_trace():
    """让里面的运行新开一条 Langfuse trace，而不是挂在外层流水线的 trace 下面。

    在流水线的节点里调用时，有两样东西会从外层继承下来：
    - LangChain 的运行配置（外层的回调），不清掉的话同一块会被记两份
    - OpenTelemetry 的当前上下文，Langfuse 拿它当父节点，不清掉的话会嵌进外层 trace
    """
    config_token = var_child_runnable_config.set(None)
    otel_token = otel_context.attach(otel_context.Context())
    try:
        yield
    finally:
        otel_context.detach(otel_token)
        var_child_runnable_config.reset(config_token)


def write_missing(
    session_id: str | None = None,
    limit: int | None = None,
    on_block: Callable[[dict], None] | None = None,
    until_block: int | None = None,
    stop_at: dt.datetime | None = None,
) -> list[dict]:
    """从第一个没笔记的块开始，按顺序补写（每块要用上一块的笔记当前文，只能顺序跑）。

    每块单独一条 Langfuse trace，同一次流水线的 trace 用同一个 session 串起来：
    全书 1634 块放进一条 trace 太大，Langfuse 打不开。
    limit：这次最多写几块（试跑用）；on_block：每写完一块回调一次（打印进度）。
    until_block：只写到这一块为止（含）；断了重跑多少次都不会写过头。
    stop_at：到这个时间就不再开始写新的块（正在写的那块会写完），避开高峰时段。
    中途出错（模型接口报错等）直接抛出：写好的块都已保存，再跑一次会从下一个没笔记的块接着写。
    """
    with connect() as conn:
        todo = missing_blocks(conn)
    if until_block is not None:
        todo = [b for b in todo if b <= until_block]
    results = []
    for block_no in todo if limit is None else todo[:limit]:  # limit=0：一块都不写
        if stop_at is not None and dt.datetime.now(stop_at.tzinfo) >= stop_at:
            break
        metadata: dict[str, Any] = {
            "langfuse_trace_name": f"第{block_no}块笔记",
            "langfuse_tags": ["notes"],
        }
        if session_id:
            metadata["langfuse_session_id"] = session_id
        config: RunnableConfig = {
            "callbacks": callbacks(),
            "metadata": metadata,
            "recursion_limit": 100,
        }
        with _fresh_trace():
            final = BLOCK_GRAPH.invoke({"block_no": block_no}, config)  # type: ignore[arg-type]
        results.append(final["result"])
        if on_block is not None:
            on_block(final["result"])
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="逐块写笔记")
    parser.add_argument("--start", type=int, required=True, help="从第几块开始")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="处理几块")
    args = parser.parse_args()
    try:
        final = graph.invoke({"start_block": args.start, "count": args.count})
        for r in final["results"]:
            print(
                f"第 {r['block_no']} 块：{r['status']}，{r['items']} 条笔记，"
                f"查阅 {r['lookups']} 次，重新提交 {r['retries']} 次"
            )
    finally:
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
