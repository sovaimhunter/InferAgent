"""年表第一步：时代框架（LangGraph）。从「往事历史」笔记里提出书中历史的分期，交给用户审。

    start ─(Send，每份一份)→ propose × N ─全部做完→ merge → report → END

书里没有统一纪年，讲的顺序也不是发生的顺序
（上古的事多是后文由人物回忆讲出来的），所以年表先定「时代」这一层骨架，再往里排事件。
骨架像道统树一样由用户审定，不直接存库：这一步只出报告（data/reports/时代框架-<时间>.md）
和草稿（同名 .json）。

- propose：往事笔记按书中先后切成几份，每份让模型提出能看出的时代、标志事件、先后关系；
- merge：几份结果合成一个框架，按发生先后排，标出起止标志、和前后时代的分界依据、存疑。
每个时代、每件标志事件都要带笔记编号；模型可以再查笔记核对。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.eras
"""

from __future__ import annotations

import datetime as dt
import json
import operator
from typing import Annotated, Any, NotRequired, TypedDict

import psycopg
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE
from inferagent.prompts import render
from inferagent.settings import PROJECT_ROOT, get_settings
from inferagent.write.agent import SESSION, USAGE, Usage, notes_tool, text_tools
from inferagent.write.biography import lines
from inferagent.write.graph import Job, run_writer
from inferagent.write.schema import id_problems

REPORTS = PROJECT_ROOT / "data" / "reports"
CHUNK = 700  # 每份多少条往事笔记（约 4 万字）
ERAS = (4, 16)  # 合成后的时代数

Update = dict[str, Any]


# ---------------------------------------------------------------------------
# 结构
# ---------------------------------------------------------------------------


class Mark(BaseModel):
    text: str = Field(description="一件标志事件，一句话，十到三十字，用自己的话写")
    note_ids: list[int] = Field(description="依据的笔记编号，至少一个")


class EraDraft(BaseModel):
    name: str = Field(
        description="时代名，二到八字，尽量用书里的叫法"
    )
    aliases: list[str] = Field(description="书里别的叫法；没有就填空列表")
    span: str = Field(
        description="从什么事起、到什么事止，一句话；书里给了距今多少年的也写上（如「距今一千六百多年」）"
    )
    marks: list[Mark] = Field(description="这个时代的标志事件，按先后，二到八件")
    before: str = Field(description="紧接在它之前的时代名；最早的填空字符串")
    doubt: str = Field(description="先后或归属说不清、书里说法不一的地方；没有就填空字符串")


class ChunkEras(BaseModel):
    eras: list[EraDraft] = Field(description="这份笔记里能看出的时代，按发生先后排")


class Framework(BaseModel):
    eras: list[EraDraft] = Field(
        description="全书历史的时代框架，按发生先后排，从最早到材料写到的当下，四到十六个"
    )
    notes: str = Field(description="给编者的说明：哪些分界最没把握、建议怎么核对；一段话")


def _cited(x: ChunkEras | Framework) -> list[tuple[str, list[int]]]:
    return [(f"{e.name}：{m.text}", m.note_ids) for e in x.eras for m in e.marks]


def _basic(x: ChunkEras | Framework, material: dict[int, str]) -> list[str]:
    problems = []
    names = [e.name for e in x.eras]
    if len(set(names)) != len(names):
        problems.append("时代名有重复，同一个时代只列一次")
    for i, e in enumerate(x.eras):
        if not 2 <= len(e.marks) <= 8:
            problems.append(f"「{e.name}」的标志事件要二到八件，现在 {len(e.marks)} 件")
        if i and e.before and e.before not in names:
            problems.append(f"「{e.name}」之前的时代「{e.before}」不在列出的时代里")
    problems += id_problems(_cited(x), material)
    return problems


def check_chunk(x: ChunkEras, material: dict[int, str], seen: set[int]) -> list[str]:
    problems = _basic(x, material)
    if not x.eras:
        problems.append("至少要有一个时代")
    return problems[:20]


def check_framework(x: Framework, material: dict[int, str], seen: set[int]) -> list[str]:
    problems = _basic(x, material)
    if not ERAS[0] <= len(x.eras) <= ERAS[1]:
        problems.append(f"时代要 {ERAS[0]} 到 {ERAS[1]} 个，现在 {len(x.eras)} 个")
    return problems[:20]


# ---------------------------------------------------------------------------
# 流水线
# ---------------------------------------------------------------------------


def _rows(conn: psycopg.Connection, ids: list[int] | None = None) -> list:
    where = "i.kind = '往事历史'" if ids is None else "i.id = ANY(%s)"
    return conn.execute(
        f"""
        SELECT i.id, (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1]),
               i.kind, i.speaker_type, i.speaker_name, i.content
          FROM note_items i WHERE {where}
         ORDER BY i.block_no, i.ordinal
        """,
        () if ids is None else (ids,),
    ).fetchall()


class EraState(TypedDict):
    session_id: NotRequired[str]
    model: NotRequired[str]
    chunks: list[list[int]]  # 每份的笔记编号
    drafts: Annotated[list[dict], operator.add]  # 每份：{no, first, last, eras}
    framework: dict | None


class ChunkTask(TypedDict):
    no: int
    total: int
    ids: list[int]
    model: str


def _model(state: Any) -> str:
    return state.get("model") or get_settings().notes_model


def start(state: EraState) -> Update:
    with connect() as conn:
        ids = [r[0] for r in _rows(conn)]
    chunks = [ids[i : i + CHUNK] for i in range(0, len(ids), CHUNK)]
    print(f"往事笔记 {len(ids)} 条，分 {len(chunks)} 份并行提", flush=True)
    return {"chunks": chunks, "framework": None}


def fan_out(state: EraState) -> list[Send]:
    total = len(state["chunks"])
    return [
        Send("propose", {"no": i + 1, "total": total, "ids": ids, "model": _model(state)})
        for i, ids in enumerate(state["chunks"])
    ]


def propose(task: ChunkTask) -> Update:
    total = USAGE.get()
    mine = Usage()
    token = USAGE.set(mine)
    try:
        with connect() as conn:
            rows = _rows(conn, task["ids"])
            material = {r[0]: r[3] for r in rows}
            chapters = {r[0]: r[1] for r in rows}
            job = Job(
                schema=ChunkEras,
                check=check_chunk,
                submit="submit_eras",
                description="提交这份笔记里看出的时代。",
                tools=[notes_tool(conn, material), *text_tools(conn)],
                model=task["model"],
            )
            out = run_writer(
                job,
                system=render("write/eras_system"),
                task=render(
                    "write/eras_chunk",
                    no=task["no"],
                    total=task["total"],
                    first=min(c for c in chapters.values() if c),
                    last=max(c for c in chapters.values() if c),
                    count=len(rows),
                    material=lines(rows),
                ),
                trace=f"时代框架 第{task['no']}份",
                material=material,
                chapters=chapters,
            )
    finally:
        USAGE.reset(token)
        if total is not None:
            total.merge(mine)
    if out.result is None:
        print(f"  ✗ 第 {task['no']} 份没提成：{out.failed}", flush=True)
        return {"drafts": []}
    eras = ChunkEras.model_validate(out.result.model_dump())
    names = "、".join(e.name for e in eras.eras)
    print(f"  ✓ 第 {task['no']} 份：{names}。{mine.text()}", flush=True)
    return {"drafts": [{"no": task["no"], "eras": eras.model_dump()["eras"]}]}


def merge(state: EraState) -> Update:
    drafts = sorted(state["drafts"], key=lambda d: d["no"])
    ids = sorted({i for d in drafts for e in d["eras"] for m in e["marks"] for i in m["note_ids"]})
    with connect() as conn:
        rows = _rows(conn, ids)
        material = {r[0]: r[3] for r in rows}
        chapters = {r[0]: r[1] for r in rows}
        job = Job(
            schema=Framework,
            check=check_framework,
            submit="submit_framework",
            description="提交合成后的时代框架。",
            tools=[notes_tool(conn, material), *text_tools(conn)],
            model=_model(state),
        )
        out = run_writer(
            job,
            system=render("write/eras_system"),
            task=render(
                "write/eras_merge",
                count=len(drafts),
                drafts=json.dumps(drafts, ensure_ascii=False, indent=1),
                material=lines(rows),
            ),
            trace="时代框架 合成",
            material=material,
            chapters=chapters,
        )
    if out.result is None:
        raise RuntimeError(f"合成没成：{out.failed}")
    fw = Framework.model_validate(out.result.model_dump())
    print(f"  ✓ 合成：{' → '.join(e.name for e in fw.eras)}", flush=True)
    return {"framework": fw.model_dump()}


def report(state: EraState) -> Update:
    fw = state["framework"]
    assert fw
    session = state.get("session_id") or "时代框架"
    with connect() as conn:
        ids = sorted({i for e in fw["eras"] for m in e["marks"] for i in m["note_ids"]})
        chapter = {r[0]: r[1] for r in _rows(conn, ids)}
    parts = [f"# 时代框架（草稿，待审）{session}", "", fw["notes"], ""]
    for k, e in enumerate(fw["eras"], 1):
        alias = f"（又称 {'、'.join(e['aliases'])}）" if e["aliases"] else ""
        parts += [f"## {k}. {e['name']}{alias}", "", f"- 起止：{e['span']}"]
        if e["before"]:
            parts.append(f"- 上接：{e['before']}")
        parts.append("- 标志事件：")
        for m in e["marks"]:
            chs = sorted({chapter[i] for i in m["note_ids"] if chapter.get(i)})
            where = "、".join(f"第{c}章" for c in chs)
            parts.append(f"  - {m['text']}（{where}；笔记 {', '.join(map(str, m['note_ids']))}）")
        if e["doubt"]:
            parts.append(f"- 存疑：{e['doubt']}")
        parts.append("")
    u = USAGE.get()
    parts.append(f"用量：{(u or Usage()).text()}")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{session}.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    (REPORTS / f"{session}.json").write_text(
        json.dumps({"framework": fw, "drafts": state["drafts"]}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"\n报告：data/reports/{session}.md", flush=True)
    return {}


def build_eras():
    g = StateGraph(EraState)
    g.add_node("start", start)
    g.add_node("propose", propose)  # type: ignore[arg-type]  # Send 传的是 ChunkTask，不是整份状态
    g.add_node("merge", merge)
    g.add_node("report", report)
    g.add_edge(START, "start")
    g.add_conditional_edges("start", fan_out, ["propose"])
    g.add_edge("propose", "merge")  # 几份都提完才合成
    g.add_edge("merge", "report")
    g.add_edge("report", END)
    return g.compile()


# LangGraph Studio 读取的就是这个对象（见 langgraph.json）
graph = build_eras()


def main() -> None:
    session = dt.datetime.now().strftime("时代框架-%Y%m%d-%H%M%S")
    total = Usage()
    tokens = (SESSION.set(session), USAGE.set(total))
    print(f"开始（Langfuse session：{session}）", flush=True)
    try:
        graph.invoke(
            {"session_id": session},  # type: ignore[arg-type]  # 其余字段由 start 填
            {"recursion_limit": 1_000, "max_concurrency": 8},
        )
    finally:
        print(f"合计：{total.text()}", flush=True)
        USAGE.reset(tokens[1])
        SESSION.reset(tokens[0])
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
