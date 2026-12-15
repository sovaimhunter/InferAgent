"""撰写子图（LangGraph，共用）：模型写 ⇄ 查阅 → 代码检查 → 不合格交回重写 → 交出结果。

    START → model ─有查阅调用→ lookup → model
                  ─有提交调用→ check ─不合格且没到上限→ model
                                     ─合格 / 到上限→ END
                  ─接口报错 / 一直不调用工具→ END（交回失败）

人物介绍、分期小传、势力志、世系核实与复核都用这一个子图，只换要交的结构、提示词、检查函数、
挂哪几个查阅工具（Job）。Job 里有函数和数据库连接，不能放进流程状态，放在 config 里传进来。
失败不抛错：交回 Outcome(failed=...)，由外层记进报告、接着做下一个（write_until_valid 为了
兼容旧的调用方，失败时才抛 RuntimeError）。

流程图：docs/流水线.drawio 的「撰写子图」页。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from inferagent.notes.graph import callbacks
from inferagent.notes.models import chat_model, model_name, submit_tool
from inferagent.prompts import render
from inferagent.write.agent import (
    MAX_ATTEMPTS,
    MAX_CONTEXT_CHARS,
    MAX_IDLE,
    SESSION,
    USAGE,
    Tool,
    listed,
)

COPY_LIMIT = 12  # 公开展示的稿子里，和看到过的原文连续相同超过这么多字就算照抄

Update = dict[str, Any]


@dataclass
class Job:
    """一次撰写任务里不进流程状态的东西：结构、检查、工具、模型。"""

    schema: type[BaseModel]
    check: Callable[[Any, dict[int, str], set[int]], list[str]]  # (稿子, 看到过的笔记, 段落)
    submit: str
    description: str
    tools: list[Tool] = field(default_factory=list)
    model: str | None = None
    # 公开展示的稿子（介绍、小传、势力志）：给出「段落号 → 原文」的函数，检查有没有照抄原文
    originals: Callable[[set[int]], list[str]] | None = None
    llm: Any = None  # 测试时换成假模型；不给就按 model 建


class WriterState(TypedDict):
    messages: list[Any]
    material: dict[int, str]  # 看到过的笔记：编号 → 谁说的（旁白/对话/心理）
    chapters: dict[int, int]  # 看到过的笔记：编号 → 章
    seen_pids: list[int]  # 看到过的原文段落
    lookups: int
    attempts: int
    idle: int
    problems: list[str]
    result: dict | None
    failed: str | None


@dataclass
class Outcome:
    result: BaseModel | None
    failed: str | None
    problems: list[str]
    lookups: int
    material: dict[int, str]
    chapters: dict[int, int]
    seen_pids: set[int]


def _job(config: RunnableConfig) -> Job:
    return config["configurable"]["job"]


def _context_chars(messages: list[Any]) -> int:
    return sum(len(str(m.content)) for m in messages)


def model_node(state: WriterState, config: RunnableConfig) -> Update:
    """模型看材料：调用查阅工具，或者调用提交工具交整份稿子。对话太长就只许提交。"""
    job = _job(config)
    submit_def = submit_tool(job.schema, job.submit, job.description)
    llm = job.llm or chat_model(beta=True, model=job.model)
    full = _context_chars(state["messages"]) > MAX_CONTEXT_CHARS
    if job.tools and not full:
        defs = [t.definition() for t in job.tools] + [submit_def]
        bound = llm.bind_tools(defs, strict=True, tool_choice="required")
    else:
        bound = llm.bind_tools([submit_def], strict=True, tool_choice=job.submit)
    try:
        reply = bound.invoke(state["messages"], config)
    except Exception as exc:  # noqa: BLE001  接口报错（超时、超长、网络）：交回失败，不让整批停
        return {"failed": f"模型接口报错：{type(exc).__name__}: {str(exc)[:300]}"}
    if (usage := USAGE.get()) is not None:
        usage.add(getattr(reply, "usage_metadata", None), job.model or model_name())
    messages = [*state["messages"], reply]
    calls = reply.tool_calls if isinstance(reply, AIMessage) else []
    if not calls:
        nudge = HumanMessage(f"请调用 {job.submit} 提交，或调用查阅工具。")
        return {"messages": [*messages, nudge], "idle": state["idle"] + 1}
    return {"messages": messages, "idle": 0}


def lookup_node(state: WriterState, config: RunnableConfig) -> Update:
    """执行这一轮的查阅调用；查到的笔记编号、段落号记进状态（模型看不到），检查依据时用。"""
    job = _job(config)
    by_name = {t.name: t for t in job.tools}
    last = state["messages"][-1]
    material, chapters = dict(state["material"]), dict(state["chapters"])
    pids, lookups = set(state["seen_pids"]), state["lookups"]
    replies = []
    full = _context_chars(state["messages"]) > MAX_CONTEXT_CHARS
    for call in last.tool_calls:
        tool = by_name[call["name"]]
        if full:
            answer = "对话已经太长，不能再查了，请把已经查到的整理好提交。"
        else:
            lookups += 1
            try:
                found = tool.run(tool.args.model_validate(call["args"]))
            except Exception as exc:  # noqa: BLE001  查询出错（向量服务、数据库、参数）：告诉模型，不让整批停
                print(f"  查 {lookups}：{call['name']} 出错：{exc}", flush=True)
                replies.append(
                    ToolMessage(
                        f"这次查询出错了（{type(exc).__name__}），可以换个说法再查，"
                        "或者用已经查到的材料继续。",
                        tool_call_id=call["id"],
                    )
                )
                continue
            print(f"  查 {lookups}：{call['name']} {call['args']}", flush=True)
            for note_id, (speaker, chapter) in found.notes.items():
                material[note_id] = speaker
                if chapter is not None:
                    chapters[note_id] = chapter
            pids.update(found.pids)
            answer = found.text
        replies.append(ToolMessage(answer, tool_call_id=call["id"]))
    return {
        "messages": [*state["messages"], *replies],
        "material": material,
        "chapters": chapters,
        "seen_pids": sorted(pids),
        "lookups": lookups,
    }


def copied(texts: list[str], originals: list[str]) -> list[str]:
    """稿子里和原文连续相同超过 COPY_LIMIT 个字的片段（每句最多报一处）。"""
    source = "\n".join(originals)
    found = []
    for t in texts:
        for i in range(len(t) - COPY_LIMIT):
            piece = t[i : i + COPY_LIMIT + 1]
            if piece in source:
                found.append(piece)
                break
    return found


def _strings(value: Any) -> list[str]:
    """稿子里所有的文字（递归取出所有字符串）。"""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def check_node(state: WriterState, config: RunnableConfig) -> Update:
    """检查提交的稿子：结构、调用方给的检查、（公开稿子）有没有照抄原文。"""
    job = _job(config)
    last = state["messages"][-1]
    calls = last.tool_calls
    submit = next(c for c in calls if c["name"] == job.submit)
    attempts = state["attempts"] + 1
    try:
        draft = job.schema.model_validate(submit["args"])
        problems = job.check(draft, state["material"], set(state["seen_pids"]))
        if job.originals is not None and state["seen_pids"]:
            pieces = copied(_strings(draft.model_dump()), job.originals(set(state["seen_pids"])))
            if pieces:
                problems.append(
                    f"有 {len(pieces)} 处照抄了原文（例如「{pieces[0]}」）："
                    "稿子会公开展示，原文有版权，请用自己的话转述，"
                    f"和原文连续相同不要超过 {COPY_LIMIT} 个字；人名、功法名可以照写"
                )
    except ValidationError as exc:
        draft, problems = None, [str(exc)[:800]]
    if draft is not None and not problems:
        print(f"查了 {state['lookups']} 次，第 {attempts} 次提交通过", flush=True)
    else:
        print(f"第 {attempts} 次提交不合格：{problems[:3]}", flush=True)
    answer = (
        "已通过检查。"
        if draft is not None and not problems
        else render("write/resubmit", submit=job.submit, problems=listed(problems))
    )
    # 每个调用都要有回应，否则下一轮接口报错；和提交同一轮的查阅调用不再执行
    replies = [
        ToolMessage(answer if c is submit else "（已忽略：先处理提交的结果）", tool_call_id=c["id"])
        for c in calls
    ]
    return {
        "messages": [*state["messages"], *replies],
        "attempts": attempts,
        "problems": problems,
        "result": draft.model_dump() if draft is not None and not problems else None,
    }


def after_model(state: WriterState, config: RunnableConfig) -> str:
    if state.get("failed"):
        return END
    last = state["messages"][-1]
    if not isinstance(last, AIMessage):  # 刚催过一次（模型没调用工具）
        return "model" if state["idle"] < MAX_IDLE else "give_up"
    names = {c["name"] for c in last.tool_calls}
    return "check" if _job(config).submit in names else "lookup"


def after_check(state: WriterState) -> str:
    if state["result"] is not None:
        return END
    return "model" if state["attempts"] < MAX_ATTEMPTS else "give_up"


def give_up(state: WriterState) -> Update:
    why = listed(state["problems"]) if state["problems"] else "模型一直不调用工具"
    return {"failed": f"{state['attempts']} 次提交都不合格：{why}"}


def build_writer():
    g = StateGraph(WriterState)
    g.add_node("model", model_node)
    g.add_node("lookup", lookup_node)
    g.add_node("check", check_node)
    g.add_node("give_up", give_up)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", after_model, ["lookup", "check", "model", "give_up", END])
    g.add_edge("lookup", "model")
    g.add_conditional_edges("check", after_check, ["model", "give_up", END])
    g.add_edge("give_up", END)
    return g.compile()


writer = build_writer()


def run_writer(
    job: Job,
    *,
    system: str,
    task: str,
    trace: str,
    material: dict[int, str] | None = None,
    chapters: dict[int, int] | None = None,
    seen_pids: set[int] | None = None,
) -> Outcome:
    """跑一次撰写子图。不抛错：失败时 Outcome.failed 写明原因。"""
    metadata: dict[str, Any] = {"langfuse_trace_name": trace, "langfuse_tags": ["write"]}
    if session := SESSION.get():
        metadata["langfuse_session_id"] = session
    state: WriterState = {
        "messages": [SystemMessage(system), HumanMessage(task)],
        "material": dict(material or {}),
        "chapters": dict(chapters or {}),
        "seen_pids": sorted(seen_pids or ()),
        "lookups": 0,
        "attempts": 0,
        "idle": 0,
        "problems": [],
        "result": None,
        "failed": None,
    }
    config: Any = {
        "configurable": {"job": job},
        "callbacks": callbacks(),
        "metadata": metadata,
        # 每轮最多 model → lookup 两步；查阅不限次数，这里只防真正的死循环
        "recursion_limit": 10_000,
    }
    final = writer.invoke(state, config)
    result = job.schema.model_validate(final["result"]) if final.get("result") else None
    return Outcome(
        result=result,
        failed=final.get("failed") if result is None else None,
        problems=final.get("problems", []),
        lookups=final.get("lookups", 0),
        material=final["material"],
        chapters=final["chapters"],
        seen_pids=set(final["seen_pids"]),
    )


def write_until_valid[T: BaseModel](
    *,
    schema: type[T],
    check: Callable[[T, dict[int, str], set[int]], list[str]],
    material: dict[int, str],
    submit: str,
    description: str,
    system: str,
    task: str,
    trace: str,
    model: str | None = None,
    tools: list[Tool] | None = None,
    chapters: dict[int, int] | None = None,
    seen_pids: set[int] | None = None,
    originals: Callable[[set[int]], list[str]] | None = None,
) -> T:
    """兼容旧调用方的写法：跑撰写子图，失败时抛 RuntimeError。

    material / chapters / seen_pids 会被就地更新成子图最后看到的（调用方存依据时要用）。
    """
    job = Job(schema, check, submit, description, tools or [], model, originals)
    out = run_writer(
        job,
        system=system,
        task=task,
        trace=trace,
        material=material,
        chapters=chapters,
        seen_pids=seen_pids,
    )
    material.update(out.material)
    if chapters is not None:
        chapters.update(out.chapters)
    if seen_pids is not None:
        seen_pids.update(out.seen_pids)
    if out.result is None:
        raise RuntimeError(f"「{trace}」没有通过：{out.failed}")
    return out.result  # type: ignore[return-value]
