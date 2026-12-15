"""引用支撑率的裁判：回答里每句带引用的话，对照它引用的笔记/原文，判支撑 / 不支撑 / 矛盾。

裁判用 settings.judge_model（deepseek-v4-pro），和答题模型不是同一个。一次回答的所有句子一次判完，
用固定结构（submit_support 工具）提交，编号不全就把问题交回重交，最多 MAX_ATTEMPTS 次。
比例和矛盾句数由代码算（inferagent/eval/score.py）。

来源：笔记用 answer 事件 cites 里的笔记内容；原文按引用的段落号从本机 PostgreSQL 读出，
连同同一章内前后各 CONTEXT 段一起给裁判（标成「上下文」）：Agent 搜原文时按窗口看到的是连着的
好几段，只给引的那一段，裁判就弄不清「她」「此令」指谁、话是谁说的（issue #11）。
上下文只用来弄清指代和场景，只在上下文里写、引文里没写的事仍算不支撑
（见 prompts/eval/support_system）。
原文只在本机读、只进本机 Langfuse（裁判调用挂 Langfuse 回调；在测评里它落在这道题的实验 trace 下，
metadata 的 langfuse_trace_name 是「引用支撑 qNN」）。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field, ValidationError

from inferagent.db import connect
from inferagent.eval.score import Claim, SupportVerdict
from inferagent.notes.graph import callbacks
from inferagent.notes.models import submit_tool, submitter
from inferagent.prompts import render
from inferagent.settings import get_settings

SUBMIT = "submit_support"
MAX_ATTEMPTS = 3
CONTEXT = 2  # 引文前后各给几段（同一章内）


class SupportJudgement(BaseModel):
    verdicts: list[SupportVerdict] = Field(description="每句一个判断，每句都要判")


def _pids(key: str) -> list[int]:
    """原文引用的 key 是「p段落号-段落号-…」。"""
    return [int(x) for x in key[1:].split("-") if x.isdigit()]


def _paragraphs(pids: list[int]) -> dict[int, str]:
    """引用的段落，连同同一章内前后各 CONTEXT 段。"""
    if not pids:
        return {}
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT p.pid, p.text
            FROM paragraphs c
            JOIN paragraphs p
              ON p.chapter_no = c.chapter_no AND p.pid BETWEEN c.pid - %s AND c.pid + %s
            WHERE c.pid = ANY(%s)
            """,
            (CONTEXT, CONTEXT, sorted(set(pids))),
        ).fetchall()
    return dict(rows)


def source_text(cite: dict, paragraphs: dict[int, str]) -> str:
    """一条来源的全文。原文：引文前后各带 CONTEXT 段上下文（paragraphs 里有的才带）。"""
    if cite.get("kind") == "note":
        note = cite.get("note") or {}
        return f"笔记（第 {note.get('chapter', '?')} 章）：{note.get('content', '')}"
    cited = [p for p in _pids(cite.get("key", "")) if p in paragraphs]
    if not cited:
        return f"原文（{cite.get('place', '')}）：（没取到）"
    lo, hi = min(cited), max(cited)
    before = [p for p in range(lo - CONTEXT, lo) if p in paragraphs]
    after = [p for p in range(hi + 1, hi + CONTEXT + 1) if p in paragraphs]
    lines = [f"〔上下文〕{paragraphs[p]}" for p in before]
    lines += [f"〔引文〕{paragraphs[p]}" for p in range(lo, hi + 1) if p in paragraphs]
    lines += [f"〔上下文〕{paragraphs[p]}" for p in after]
    return f"原文（{cite.get('place', '')}）：\n" + "\n".join(lines)


def render_claims(claims: list[Claim], paragraphs: dict[int, str]) -> str:
    blocks = []
    for i, c in enumerate(claims, 1):
        sources = "\n".join(f"- {source_text(x, paragraphs)}" for x in c.cites)
        blocks.append(f"## 第 {i} 句\n\n{c.sentence}\n\n引用的来源：\n{sources}")
    return "\n\n".join(blocks)


def _problems(j: SupportJudgement, count: int) -> list[str]:
    got = sorted(v.index for v in j.verdicts)
    if got != list(range(1, count + 1)):
        return [f"句子编号应该是 1 到 {count} 各一个，现在是 {got}"]
    return []


class SupportJudge:
    """可调用：claims → 逐句判定。qid 只用来给 Langfuse trace 起名。"""

    def __init__(self, qid: str = "", extra_callbacks: list[Any] | None = None) -> None:
        self.qid = qid
        self.extra_callbacks = extra_callbacks or []  # 比如统计裁判花费的回调

    def __call__(self, claims: list[Claim]) -> list[SupportVerdict]:
        texts = [x for c in claims for x in c.cites if x.get("kind") == "text"]
        pids = [p for x in texts for p in _pids(x["key"])]
        messages: list[Any] = [
            SystemMessage(render("eval/support_system")),
            HumanMessage(
                render(
                    "eval/support",
                    count=len(claims),
                    claims=render_claims(claims, _paragraphs(pids)),
                )
            ),
        ]
        tool = submit_tool(SupportJudgement, SUBMIT, "提交逐句的引用核对结果（完整的一份）。")
        s = get_settings()
        model = submitter(tool, model=s.judge_model, thinking=s.support_thinking)
        config: Any = {
            "callbacks": callbacks() + self.extra_callbacks,
            "metadata": {
                "langfuse_trace_name": f"引用支撑 {self.qid}".strip(),
                "langfuse_tags": ["eval", "judge", "citation_support"],
            },
        }
        problems: list[str] = []
        for _ in range(MAX_ATTEMPTS):
            reply = model.invoke(messages, config)
            calls = reply.tool_calls if isinstance(reply, AIMessage) else []
            if not calls:
                problems = [f"没有调用 {SUBMIT}"]
                messages += [reply, HumanMessage(f"请调用 {SUBMIT} 提交。")]
                continue
            try:
                j = SupportJudgement.model_validate(calls[0]["args"])
                problems = _problems(j, len(claims))
                if not problems:
                    return j.verdicts
            except ValidationError as exc:
                problems = [str(exc)[:500]]
            messages += [
                reply,
                ToolMessage("没有通过检查：" + "；".join(problems), tool_call_id=calls[0]["id"]),
            ]
        raise RuntimeError(f"{self.qid} 引用核对 {MAX_ATTEMPTS} 次都不合格：{problems}")
