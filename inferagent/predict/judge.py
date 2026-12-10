"""道论推理测试集：读题、判分。

判分分两部分：
- 模型（JUDGE_MODEL，默认 deepseek pro，和答题的 flash 不是同一个）只做一件事：
  对每条必答内容，判"答到 / 部分 / 没答到"，再列出和必答内容矛盾的说法、
  说明拿不准没有。不让它直接打总分——太主观。
- 代码按规则算总评：覆盖率 = (答到 + 0.5 × 部分) / 必答条数；全部答到（1.0）才算对，
  ≥ 0.5 部分对，否则错。必答内容只写题目直接问到的，回答里多说的不加分也不扣分。
  "部分对"、模型拿不准的、有矛盾的，标出来交人复核。
  矛盾不自动降档：标准答案是从笔记整理的，本身可能有错——基线里 h02、h04、h06 的"矛盾"
  都是回答比标准答案读得更细（比如指出某条结论其实只来自传言）。
  关键段落命中率 = 回答引用到的关键段落 / 题目标的关键段落（引用笔记时，按笔记的出处段落算），
  不用模型，只作参考、不进总评：关键段落列不全，回答引用了别的同样有力的段落不该扣分。

题目文件：evals/questions.csv
（列：id, 难度, 截断章, 题目, 必答内容（；分隔）, 关键段落号（;分隔）, 备注）

用法（在项目根目录运行）：
    uv run python -m inferagent.predict.judge --id h06      答一道题并判分
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psycopg
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field, ValidationError

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE, callbacks
from inferagent.notes.models import submit_tool, submitter
from inferagent.prompts import render
from inferagent.settings import PROJECT_ROOT, get_settings

QUESTIONS = PROJECT_ROOT / "evals" / "questions.csv"
SUBMIT = "submit_judgement"
MAX_ATTEMPTS = 3  # 判分结果格式不对时，最多让它交几次
# 必答内容全部答到才算对（满分）；答到一半以上算部分对
CORRECT, PARTIAL = 1.0, 0.5
VERDICTS = ["错", "部分对", "对"]


# ---------------------------------------------------------------------------
# 题目
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Question:
    id: str
    level: str  # 易 / 中 / 难
    chapter: int  # 截断章
    question: str
    points: list[str]  # 必答内容：题目直接问到、回答一定要包括的（多答的不影响）
    key_pids: list[int]  # 关键段落号
    note: str = ""


def load_questions(path: Path = QUESTIONS) -> list[Question]:
    with path.open(encoding="utf-8") as f:
        return [
            Question(
                id=r["id"],
                level=r["难度"],
                chapter=int(r["截断章"]),
                question=r["题目"],
                points=[p.strip() for p in r["必答内容"].split("；") if p.strip()],
                key_pids=[int(x) for x in r["关键段落号"].split(";") if x.strip()],
                note=r.get("备注", ""),
            )
            for r in csv.DictReader(f)
        ]


# ---------------------------------------------------------------------------
# 判分模型提交的结构
# ---------------------------------------------------------------------------


class PointVerdict(BaseModel):
    index: int = Field(description="必答内容编号（从 1 开始）")
    verdict: Literal["答到", "部分", "没答到"] = Field(description="这条必答内容考生答到了没有")
    reason: str = Field(description="一句话说明判断依据")


class Contradiction(BaseModel):
    index: int = Field(description="和哪一条必答内容冲突（必答内容编号）")
    claim: str = Field(description="考生原话（摘一句），以及它和必答内容哪里相反")


class Judgement(BaseModel):
    points: list[PointVerdict] = Field(description="每条必答内容一个判断，每条都要判")
    contradictions: list[Contradiction] = Field(
        description="考生回答里和某条必答内容直接相反的说法；没有就填空列表"
    )
    unsure: bool = Field(description="有拿不准的地方就填 true")
    comment: str = Field(description="一两句总评")


def _tool() -> dict:
    return submit_tool(Judgement, SUBMIT, "提交判分结果（完整的一份）。")


def _problems(j: Judgement, count: int) -> list[str]:
    got = sorted(p.index for p in j.points)
    if got != list(range(1, count + 1)):
        return [f"必答内容编号应该是 1 到 {count} 各一条，现在是 {got}"]
    bad = [c.index for c in j.contradictions if not 1 <= c.index <= count]
    if bad:
        return [f"矛盾说法的必答内容编号 {bad} 不存在，必答内容编号是 1 到 {count}"]
    return []


def ask_judge(q: Question, answer: str) -> Judgement:
    """让判分模型逐条判必答内容。格式不对就把问题交回，最多 MAX_ATTEMPTS 次。"""
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(q.points, 1))
    messages: list[Any] = [
        SystemMessage(render("judge/system")),
        HumanMessage(
            render(
                "judge/judge",
                question=q.question,
                count=len(q.points),
                points=points,
                answer=answer,
            )
        ),
    ]
    model = submitter(_tool(), model=get_settings().judge_model)
    config: Any = {
        "callbacks": callbacks(),
        "metadata": {"langfuse_trace_name": f"判分 {q.id}", "langfuse_tags": ["judge"]},
    }
    problems: list[str] = []
    for _ in range(MAX_ATTEMPTS):
        reply = model.invoke(messages, config)
        calls = reply.tool_calls if isinstance(reply, AIMessage) else []
        if calls:
            try:
                j = Judgement.model_validate(calls[0]["args"])
                problems = _problems(j, len(q.points))
                if not problems:
                    return j
            except ValidationError as exc:
                problems = [str(exc)[:500]]
            messages += [
                reply,
                ToolMessage(
                    "判分没有通过检查：" + "；".join(problems), tool_call_id=calls[0]["id"]
                ),
            ]
        else:
            problems = ["没有调用 submit_judgement"]
            messages += [reply, HumanMessage("请调用 submit_judgement 提交判分。")]
    raise RuntimeError(f"{q.id} 判分 {MAX_ATTEMPTS} 次都不合格：{problems}")


# ---------------------------------------------------------------------------
# 代码算的部分
# ---------------------------------------------------------------------------


@dataclass
class Score:
    coverage: float  # 覆盖率
    verdict: str  # 对 / 部分对 / 错
    key_recall: float  # 关键段落命中率
    review: bool  # 要不要人复核


def verdict_of(coverage: float) -> str:
    return VERDICTS[2 if coverage >= CORRECT else 1 if coverage >= PARTIAL else 0]


def cited_pids(conn: psycopg.Connection, prediction: dict) -> set[int]:
    """回答引用到的段落：理由里直接写的段落号 + 引用的笔记的出处段落。"""
    pids = {p for r in prediction["reasons"] for p in r["pids"]}
    note_ids = [n for r in prediction["reasons"] for n in r["note_ids"]]
    if note_ids:
        rows = conn.execute("SELECT pids FROM note_items WHERE id = ANY(%s)", (note_ids,))
        pids |= {p for (ps,) in rows for p in ps}
    return pids


def score(q: Question, j: Judgement, cited: set[int]) -> Score:
    weight = {"答到": 1.0, "部分": 0.5, "没答到": 0.0}
    coverage = sum(weight[p.verdict] for p in j.points) / len(q.points)
    verdict = verdict_of(coverage)
    key_recall = len(cited & set(q.key_pids)) / len(q.key_pids) if q.key_pids else 0.0
    review = verdict == "部分对" or j.unsure or bool(j.contradictions)
    return Score(round(coverage, 2), verdict, round(key_recall, 2), review)


def answer_text(prediction: dict) -> str:
    """给判分模型看的回答：结论 + 理由 + 还缺的证据（不带编号，编号判分用不上）。"""
    lines = [f"结论：{prediction['answer']}", "理由："]
    lines += [f"{i}. {r['point']}" for i, r in enumerate(prediction["reasons"], 1)]
    lines.append(f"还缺的证据：{prediction['gaps']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 命令行：答一道题并判分
# ---------------------------------------------------------------------------


def main() -> None:
    from inferagent.predict.graph import graph, report

    parser = argparse.ArgumentParser(description="答一道测试题并判分")
    parser.add_argument("--id", required=True, help="题目编号，例如 h06")
    args = parser.parse_args()
    q = next(x for x in load_questions() if x.id == args.id)
    try:
        config: Any = {"metadata": {"question_id": q.id}}
        final = graph.invoke({"question": q.question, "cutoff_chapter": q.chapter}, config)
        print(report(final), "\n")
        if not final["prediction"]:
            return
        j = ask_judge(q, answer_text(final["prediction"]))
        with connect() as conn:
            s = score(q, j, cited_pids(conn, final["prediction"]))
        print(
            f"【判分】{s.verdict}（必答内容覆盖 {s.coverage:.0%}，关键段落命中 {s.key_recall:.0%}）"
        )
        for p in sorted(j.points, key=lambda p: p.index):
            print(f"  {p.index}. {p.verdict}：{q.points[p.index - 1][:40]}…  —— {p.reason}")
        if j.contradictions:
            print("  矛盾：" + "；".join(f"第{c.index}条 {c.claim}" for c in j.contradictions))
        print(f"  总评：{j.comment}" + ("（需要人复核）" if s.review else ""))
    finally:
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
