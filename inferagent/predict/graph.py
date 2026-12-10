"""道论推理 Agent（LangGraph）：给一个问题和截断章，只用截断章以前的内容推理回答，每条理由带出处。

（目录名还叫 predict：最早是"推测后面的剧情"，后来改成考从已有内容推出道论。）

    准备 → 查资料 ⇄ 工具（模型自己决定查什么，最多 MAX_LOOKUPS 次）
         → 提交推测（模型调用 submit_prediction）→ 检查 → 合格：结束
                                                     → 不合格：问题作为工具结果交回 → 重新提交
    检查 = 结构（pydantic）+ 内容规则（check_prediction：理由条数、每条有依据、
           编号在截断以前且看到过）
    最多重新提交 MAX_RETRIES 次；还不合格就带着问题结束，结果里写明。

不暴露后文：截断在第 N 章，工具只能查到第 N 章（含）以前（界限由代码注入，见 predict/tools.py）；
问题里提到的人物先给专题卡（他截断以前的相关笔记，见 predict/context.py）。
命令行回答只在 Langfuse 里留记录。网页问答由 API 保存会话，不写入笔记。

用法（在项目根目录运行）：
    uv run python -m inferagent.predict.graph --chapter 3 "这次会议为什么延期？"
"""

from __future__ import annotations

import argparse
import json
from typing import Annotated, Any, NotRequired, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE, _structure_errors, callbacks
from inferagent.notes.models import chat_model, submit_tool, submitter
from inferagent.predict.context import dossiers
from inferagent.predict.schema import Prediction, check_marks, check_prediction, long_quotes
from inferagent.predict.tools import TOOLS, cutoff_pid
from inferagent.prompts import render
from inferagent.vectors import client as milvus_client

# 查阅次数的上限只防死循环（反复搜同一个词），不当预算：推理靠多跳，查到一条再顺着往下查。
# 提示词里不告诉模型次数，由它自己判断证据够没够。现在放得很大，先看只靠搜索能做到什么程度。
MAX_LOOKUPS = 300
# 对话越查越长：上一次请求的输入超过这么多 token，就不再给工具，让它提交（防止超出模型能读的长度）
CONTEXT_BUDGET = 200_000
MAX_RETRIES = 2  # 检查不合格时最多重新提交几次
SUBMIT = "submit_prediction"

Update = dict[str, Any]


class PredictInput(TypedDict):
    question: str
    history: NotRequired[list[tuple[str, str]]]
    cutoff_chapter: int  # 截断在第几章（含）


class PredictState(PredictInput):
    cutoff_pid: int  # 界限段落号：只能查小于它的段落和笔记
    messages: Annotated[list[AnyMessage], add_messages]
    lookups: int
    seen_pids: list[int]  # 这次看到过的段落号，理由的依据只认这些
    seen_note_ids: list[int]  # 这次看到过的笔记编号（查阅结果 + 专题卡）
    attempts: int
    prediction: dict  # 最近一次结构合格的推测；还没有就是空字典
    problems: list[str]


def _tool() -> dict:
    return submit_tool(
        Prediction,
        SUBMIT,
        "提交推测（完整的一份）。提交后会被检查，不合格会返回问题，改完再完整提交一次。",
    )


# ---------------------------------------------------------------------------
# 节点
# ---------------------------------------------------------------------------


def prepare(state: PredictState) -> Update:
    chapter = state["cutoff_chapter"]
    with connect() as conn:
        cutoff = cutoff_pid(conn, chapter)
        dossier = dossiers(conn, milvus_client(), cutoff, state["question"])
    question = render(
        "predict/question",
        chapter=chapter,
        question=state["question"],
        dossiers=dossier.text or "（问题里没有提到已知人物）",
    )
    if history := state.get("history"):
        prior = [{"问题": q, "回答": a} for q, a in history]
        question += "\n\n# 前几轮问答（仅作对话背景）\n\n" + json.dumps(prior, ensure_ascii=False)

    return {
        "cutoff_pid": cutoff,
        "messages": [
            SystemMessage(render("predict/system", chapter=chapter)),
            HumanMessage(question),
        ],
        "lookups": 0,
        "seen_pids": [],
        "seen_note_ids": dossier.note_ids,
        "attempts": 0,
        "prediction": {},
        "problems": [],
    }


def _prompt_tokens(state: PredictState) -> int:
    """上一次模型请求的输入 token 数（从回复的用量里取）；还没请求过就是 0。"""
    for message in reversed(state["messages"]):
        usage = getattr(message, "usage_metadata", None)
        if isinstance(message, AIMessage) and usage:
            return usage.get("input_tokens", 0)
    return 0


class Options(TypedDict):
    api_key: str | None
    base_url: str | None
    max_lookups: int
    paraphrase: bool


def _options(config: RunnableConfig) -> Options:
    """网页问答在 config 里带上：用户的 key 和接口地址、查阅上限、要不要禁止照抄原文
    （回答会公开展示）。不放进流程状态，免得 key 被记录下来。"""
    c = config.get("configurable") or {}
    return {
        "api_key": c.get("api_key"),
        "base_url": c.get("base_url"),
        "max_lookups": c.get("max_lookups", MAX_LOOKUPS),
        "paraphrase": bool(c.get("paraphrase")),
    }


def research(state: PredictState, config: RunnableConfig) -> Update:
    """模型决定要不要查。查满次数、或者对话太长了，就不再提供工具，它只能结束查阅。"""
    o = _options(config)
    model = chat_model(api_key=o["api_key"], base_url=o["base_url"])
    if state["lookups"] < o["max_lookups"] and _prompt_tokens(state) < CONTEXT_BUDGET:
        reply = model.bind_tools(TOOLS).invoke(state["messages"])
    else:
        reply = model.invoke(state["messages"])
    return {"messages": [reply]}


_tool_node = ToolNode(TOOLS)


def lookup(state: PredictState, config: RunnableConfig) -> Update:
    """执行工具调用，记下次数，从工具附件里收集这次看到的编号。

    参数不是合法 json 的调用（invalid_tool_calls）也要回一条工具结果，告诉它格式不对：
    接口要求每个工具调用都有结果，漏一个下一次请求就会被拒（400）。
    """
    reply = state["messages"][-1]
    assert isinstance(reply, AIMessage)
    messages: list[AnyMessage] = []
    if reply.tool_calls:
        messages += _tool_node.invoke(state, config)["messages"]
    messages += [
        ToolMessage(
            f"这次调用的参数不是合法的 json，没有执行：{str(bad.get('error'))[:200]}。请重新调用。",
            tool_call_id=bad["id"],
        )
        for bad in reply.invalid_tool_calls
        if bad.get("id")
    ]
    calls = len(reply.tool_calls) + len(reply.invalid_tool_calls)
    seen_pids, seen_note_ids = list(state["seen_pids"]), list(state["seen_note_ids"])
    for message in messages:
        found = getattr(message, "artifact", None) or {}
        seen_pids += found.get("pids", [])
        seen_note_ids += found.get("note_ids", [])
    return {
        "messages": messages,
        "lookups": state["lookups"] + calls,
        "seen_pids": seen_pids,
        "seen_note_ids": seen_note_ids,
    }


def submit(state: PredictState, config: RunnableConfig) -> Update:
    """让模型调用 submit_prediction。第一次先给提交要求；重新提交时，问题已经在对话里了。"""
    o = _options(config)
    new = []
    if not state["attempts"]:
        text = render("predict/submit", question=state["question"], chapter=state["cutoff_chapter"])
        if o["paraphrase"]:
            text += "\n\n" + render("predict/paraphrase")
        new = [HumanMessage(text)]
    llm = submitter(_tool(), api_key=o["api_key"], base_url=o["base_url"])
    reply = llm.invoke([*state["messages"], *new])
    return {"messages": [*new, reply], "attempts": state["attempts"] + 1}


def _submitted(state: PredictState) -> tuple[Prediction | None, list[str]]:
    reply = state["messages"][-1]
    calls = reply.tool_calls if isinstance(reply, AIMessage) else []
    bad = reply.invalid_tool_calls if isinstance(reply, AIMessage) else []
    if not calls:
        if bad:
            return None, [f"提交的参数不是合法的 json：{str(bad[0].get('error'))[:300]}"]
        return None, [f"没有调用 {SUBMIT} 提交推测"]
    try:
        p = Prediction.model_validate(calls[0]["args"])
    except ValidationError as exc:
        return None, _structure_errors(exc)
    return p, check_prediction(p, state["cutoff_pid"], state["seen_pids"], state["seen_note_ids"])


def check(state: PredictState, config: RunnableConfig) -> Update:
    p, problems = _submitted(state)
    if p is not None and _options(config)["paraphrase"]:
        cited = (state["cutoff_pid"], state["seen_pids"], state["seen_note_ids"])
        problems = [*problems, *long_quotes(p), *check_marks(p, *cited)]
    update: Update = {"problems": problems}
    if p is not None:
        update["prediction"] = p.model_dump()
    if problems:
        reply = state["messages"][-1]
        text = render(
            "predict/resubmit",
            problems="\n".join(f"- {x}" for x in problems),
            cutoff_pid=state["cutoff_pid"],
        )
        ids = [c["id"] for c in getattr(reply, "tool_calls", []) if c["id"]]
        ids += [c["id"] for c in getattr(reply, "invalid_tool_calls", []) if c["id"]]
        update["messages"] = (
            [
                ToolMessage(text if n == 0 else "只需要提交一次。", tool_call_id=i)
                for n, i in enumerate(ids)
            ]
            if ids
            else [HumanMessage(text)]
        )
    return update


def after_research(state: PredictState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and (last.tool_calls or last.invalid_tool_calls):
        return "lookup"
    return "submit"


def after_check(state: PredictState) -> str:
    passed = bool(state["prediction"]) and not state["problems"]
    return END if passed or state["attempts"] > MAX_RETRIES else "submit"


def build_graph():
    g = StateGraph(PredictState, input_schema=PredictInput)
    g.add_node("prepare", prepare)
    g.add_node("research", research)
    g.add_node("lookup", lookup)
    g.add_node("submit", submit)
    g.add_node("check", check)
    g.add_edge(START, "prepare")
    g.add_edge("prepare", "research")
    g.add_conditional_edges("research", after_research, ["lookup", "submit"])
    g.add_edge("lookup", "research")
    g.add_edge("submit", "check")
    g.add_conditional_edges("check", after_check, ["submit", END])
    return g.compile()


# LangGraph Studio 读取的就是这个对象（见 langgraph.json）
graph = build_graph().with_config(
    {
        "callbacks": callbacks(),
        "metadata": {"langfuse_trace_name": "推测", "langfuse_tags": ["predict"]},
        # 查一次 = 查资料 + 工具两步；再留出准备、提交、重交的余量
        "recursion_limit": 2 * MAX_LOOKUPS + 20,
    }
)


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def _where(conn, pids: list[int]) -> str:
    """段落号 → 「第120章第3段」，方便人回原文核对。"""
    rows = conn.execute(
        "SELECT pid, chapter, idx FROM paragraphs WHERE pid = ANY(%s) ORDER BY pid", (pids,)
    ).fetchall()
    return "、".join(f"{ch}第{idx}段" for _, ch, idx in rows)


def report(final: dict) -> str:
    p = final["prediction"]
    if not p:
        return "没有得到结构合格的推测：\n" + "\n".join(final["problems"])
    lines = [
        f"问题（截至第 {final['cutoff_chapter']} 章）：{final['question']}",
        f"结论：{p['answer']}",
        f"把握：{p['confidence']}",
        "理由：",
    ]
    with connect() as conn:
        for i, r in enumerate(p["reasons"], 1):
            basis = [_where(conn, r["pids"])] if r["pids"] else []
            basis += [f"笔记#{n}" for n in r["note_ids"]]
            lines.append(f"  {i}. {r['point']}（依据：{'；'.join(basis)}）")
    lines.append(f"还缺的证据：{p['gaps']}")
    lines.append(f"查阅 {final['lookups']} 次，重新提交 {final['attempts'] - 1} 次")
    if final["problems"]:
        lines.append("还有没通过的检查：" + "；".join(final["problems"]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="道论推理：只用截断章以前的内容推理回答")
    parser.add_argument("--chapter", type=int, required=True, help="截断在第几章（含）")
    parser.add_argument("question", help="问题，例如「这次会议为什么延期？」")
    args = parser.parse_args()
    config: Any = {"metadata": {"cutoff_chapter": args.chapter}}
    try:
        final = graph.invoke({"question": args.question, "cutoff_chapter": args.chapter}, config)
        print(report(final))
    finally:
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
