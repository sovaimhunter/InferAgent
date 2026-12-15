"""问道测评的裁判：判「答得对不对」，只给逐条判定，分数由代码算（见 score.py）。

- 第 1、2 类题：对每条必答要点判「答到 / 部分答到 / 没答到」（CoverageJudgement）。
- 第 3、4、5 类题：对每条「必须」判「做到 / 没做到」，每条「不能」判「没有违反 / 违反」
  （RuleJudgement）。
- 「加分不要求」不给裁判看，不计分。

裁判用 JUDGE_MODEL（默认 deepseek-v4-pro，和答题的 flash 不是同一个），通过严格模式的
提交工具输出固定结构。裁判只读题目、评分标准和回答，不需要懂这本书。

一次调用只交一份判定。交回的不合格（用词不在可选范围、缺条、编号不对）就把问题原样告诉它、
让它重交，同一次对话里最多 FIX_ATTEMPTS 次（关思考时 pro 偶尔交错词、交空列表，原样重问会一直错）。
还不行就抛错，由 score.py 整个重来，JUDGE_ATTEMPTS 次仍不行记为判分失败。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field, ValidationError

from inferagent.eval.questions import Question
from inferagent.notes.models import submit_tool, submitter
from inferagent.prompts import render
from inferagent.settings import get_settings

SUBMIT = "submit_judgement"
JUDGE_ATTEMPTS = 3  # 裁判出错或结构不合法时，一题最多从头判几次
FIX_ATTEMPTS = 3  # 同一次对话里，交回不合格时最多交几次（把问题告诉它重交）


class PointVerdict(BaseModel):
    index: int = Field(description="必答要点编号（从 1 开始）")
    verdict: Literal["答到", "部分答到", "没答到"] = Field(description="这条要点考生答到没有")
    reason: str = Field(description="一句话理由：摘考生原话，或说明回答里找不到")


class CoverageJudgement(BaseModel):
    """第 1、2 类题：每条必答要点一个判定。"""

    points: list[PointVerdict] = Field(description="每条必答要点一个判定，每条都要判")


class MustVerdict(BaseModel):
    index: int = Field(description="「必须」的编号（从 1 开始）")
    verdict: Literal["做到", "没做到"] = Field(description="考生做到这条没有")
    reason: str = Field(description="一句话理由：摘考生原话，或说明回答里找不到")


class MustNotVerdict(BaseModel):
    index: int = Field(description="「不能」的编号（从 1 开始）")
    verdict: Literal["没有违反", "违反"] = Field(description="考生有没有违反这条")
    reason: str = Field(description="一句话理由：摘考生原话，或说明回答里找不到")


class RuleJudgement(BaseModel):
    """第 3、4、5 类题：每条「必须」「不能」一个判定。"""

    must: list[MustVerdict] = Field(description="每条「必须」一个判定；没有「必须」就是空列表")
    must_not: list[MustNotVerdict] = Field(
        description="每条「不能」一个判定；没有「不能」就是空列表"
    )


Judgement = CoverageJudgement | RuleJudgement
Judge = Callable[[Question, str], Judgement]  # (题目, 回答文字) → 逐条判定


def uses_rules(q: Question) -> bool:
    """第 3、4、5 类按「必须 / 不能」判，第 1、2 类按必答要点判。"""
    return q.category >= 3


_CITE = re.compile(r"\[\d+\]\(#cite-[^)]*\)")


def answer_text(answer: dict) -> str:
    """给裁判看的回答：结论 + 理由 + 还缺什么。去掉角标链接（裁判不读原文，链接没用）。"""
    lines = [f"结论：{_CITE.sub('', answer.get('answer', '')).strip()}"]
    reasons = [r.get("point", "") for r in answer.get("reasons", []) if r.get("point")]
    if reasons:
        lines.append("理由：")
        lines += [f"{i}. {p}" for i, p in enumerate(reasons, 1)]
    if answer.get("gaps"):
        lines.append(f"还缺的证据：{answer['gaps']}")
    return "\n".join(lines)


def _numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {p}" for i, p in enumerate(items, 1)) or "（无）"


def _messages(q: Question, answer: str) -> list[Any]:
    if uses_rules(q):
        human = render(
            "eval/judge_rules",
            question=q.text,
            must_count=len(q.must),
            must=_numbered(q.must),
            must_not_count=len(q.must_not),
            must_not=_numbered(q.must_not),
            answer=answer,
        )
    else:
        human = render(
            "eval/judge_coverage",
            question=q.text,
            count=len(q.required),
            points=_numbered(q.required),
            answer=answer,
        )
    return [SystemMessage(render("eval/judge_system")), HumanMessage(human)]


def deepseek_judge(callbacks: list[Any] | None = None) -> Judge:
    """真裁判：JUDGE_MODEL 通过提交工具交判定。交回的参数不合 schema 就抛错（由调用方重试）。"""
    model_name = get_settings().judge_model

    def judge(q: Question, answer: str) -> Judgement:
        from inferagent.eval.score import _check  # score 引用了本模块，这里晚一点引

        schema = RuleJudgement if uses_rules(q) else CoverageJudgement
        model = submitter(
            submit_tool(schema, SUBMIT, "提交逐条判定（完整的一份）。"),
            model_name,
            thinking=get_settings().judge_thinking,
        )
        config: Any = {
            "callbacks": callbacks or [],
            "metadata": {"langfuse_trace_name": f"裁判 {q.qid}", "langfuse_tags": ["eval-judge"]},
        }
        messages: list[Any] = _messages(q, answer)
        problem = ""
        for _ in range(FIX_ATTEMPTS):
            reply = model.invoke(messages, config)
            calls = reply.tool_calls if isinstance(reply, AIMessage) else []
            if not calls:
                problem = f"没有调用 {SUBMIT}"
                messages += [reply, HumanMessage(f"请调用 {SUBMIT} 提交。")]
                continue
            try:
                j = schema.model_validate(calls[0]["args"])
            except ValidationError as exc:
                problem = str(exc)[:500]
            else:
                problem = _check(q, j) or ""
                if not problem:
                    return j
            messages += [
                reply,
                ToolMessage(
                    f"没有通过检查：{problem}。按评分标准每条都判、只用规定的词，重新提交完整的一份。",
                    tool_call_id=calls[0]["id"],
                ),
            ]
        raise ValueError(f"交了 {FIX_ATTEMPTS} 次都不合格：{problem}")

    return judge
