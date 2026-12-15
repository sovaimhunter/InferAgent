"""给一次问道运行打分：代码算的几项，加上两个可选裁判（答得对不对、引用支撑）。

输入：一道题的评分标准（Question）+ 这次运行的记录（RunRecord：页面同款事件流、这次查到的
段落号、用时、token、花费）。输出各项分数：

- retrieval_recall 检索召回：关键段落里有几处出现在这次查到的段落里（前后差 2 段以内算命中，
  一个区间算一处，区间内或两头 2 段以内查到任一段就算）。题目没有关键段落时是 None。
  没答完也照算：查到了就是查到了。
- search_yield 查阅有效率：复用 inferagent.eval.search_yield 的算法。没有回答、或一次都没查时
  是 None。
- seconds / tokens / cost 耗时（秒）、token 总数、花费（元，不认识模型价格时是 None）。
- lookups 查阅次数：事件流里的 search 事件数。
- unfinished 没答完：事件流里没有 answer（查满、超时、出错、被停止）。
- correctness 答得对不对（裁判逐条判，代码算分）：
  第 1、2 类 =（答到 + 0.5 × 部分答到）/ 必答要点数；
  第 3、4、5 类 = 通过的「必须 / 不能」条数 / 总条数，任一「不能」被违反记 0。
  「加分不要求」不给裁判看、不计分。没答完、没有评分标准、没给裁判时是 None（不调裁判）。
- judge_failed 判分失败：裁判出错或输出结构不合法，重试 JUDGE_ATTEMPTS 次仍不行时为 True，
  此时 correctness 是 None；没判（同上）时是 None。判分失败不抛出，不影响别的分。
- correctness_detail（不是分数）：逐条判定和理由 [{kind, text, verdict, reason}]，
  判分失败时是 [{error}]。写进 Langfuse 分数的 comment / metadata，分数能追溯。

传了引用支撑裁判（support_judge）时再加引用支撑率：
- citation_support 引用支撑率：回答里带引用（角标）的句子逐句交给裁判，对照它引用的笔记/原文
  判支撑 / 不支撑 / 矛盾；支撑句数 / 带引用的句数。没有带引用的句子、或没答完时是 None。
- contradictions 矛盾句数。没答完时是 None。
  引用支撑裁判出错时两项都是 None，citation_verdicts 是 [{error}]，不抛出、不影响别的分。
- citation_verdicts 逐句判定（句子、引用的来源编号、判定、理由），写进 Langfuse 供追溯，不是分数。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from inferagent.eval import search_yield
from inferagent.eval.judge import (
    JUDGE_ATTEMPTS,
    CoverageJudgement,
    Judge,
    Judgement,
    RuleJudgement,
    answer_text,
    uses_rules,
)
from inferagent.eval.questions import Question

TOLERANCE = 2  # 段落号前后差几段以内算命中（笔记记的段落号常有一两段偏差）


@dataclass
class RunRecord:
    events: list[dict]  # 和网页同一套事件：start / search / found / writing / answer / error
    retrieved_pids: set[int] = field(default_factory=set)  # 这次查阅拿到的段落（含笔记引用的段落）
    seconds: float = 0.0
    tokens: int = 0
    cost: float | None = 0.0


@dataclass
class Claim:
    """回答里一句带引用的话（去掉角标）和它引用的来源（answer 事件 cites 里的条目）。"""

    sentence: str
    cites: list[dict]


class SupportVerdict(BaseModel):
    index: int = Field(description="句子编号（从 1 开始）")
    verdict: Literal["支撑", "不支撑", "矛盾"] = Field(
        description="引用的来源撑不撑得住这句话："
        "支撑 / 不支撑（来源没说这事）/ 矛盾（来源说的相反）"
    )
    reason: str = Field(description="一句话说明判断依据")


CitationJudge = Callable[[list[Claim]], list[SupportVerdict]]

_CITE = re.compile(r"\[\d+\]\(#cite-([^)\s]+)\)")
# 一句：到句末标点（含分号）或换行为止，标点后面紧跟的角标也算这一句的
_SENTENCE = re.compile(
    r"(?:\[\d+\]\(#cite-[^)\s]+\)|[^。！？!?；;\n])+[。！？!?；;]*(?:\s*\[\d+\]\(#cite-[^)\s]+\))*"
)
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.、])\s+")


def _clean(text: str) -> str:
    """去掉角标、列表符号、加粗，标点前多出来的空格。"""
    text = _BULLET.sub("", _CITE.sub("", text).replace("**", ""))
    return re.sub(r"\s+(?=[。！？!?；;，,])", "", text).strip()


def cited_claims(answer: dict) -> list[Claim]:
    """回答里带引用的句子，按出现顺序；句子去掉角标，来源取 cites 里对应的条目。"""
    by_key = {c.get("key"): c for c in answer.get("cites") or []}
    claims = []
    for m in _SENTENCE.finditer(answer.get("answer") or ""):
        keys = list(dict.fromkeys(_CITE.findall(m.group(0))))
        sentence = _clean(m.group(0))
        cites = [by_key[k] for k in keys if k in by_key]
        if cites and sentence:
            claims.append(Claim(sentence=sentence, cites=cites))
    return claims


def judge_citations(answer: dict | None, judge: CitationJudge) -> dict:
    if answer is None:
        return {"citation_support": None, "contradictions": None, "citation_verdicts": []}
    claims = cited_claims(answer)
    try:
        verdicts = {v.index: v for v in judge(claims)} if claims else {}
    except Exception as exc:  # noqa: BLE001  引用支撑裁判出错不影响别的分
        error = f"引用支撑裁判出错：{type(exc).__name__}: {exc}"[:500]
        return {
            "citation_support": None,
            "contradictions": None,
            "citation_verdicts": [{"error": error}],
        }
    details = [
        {
            "sentence": c.sentence,
            "cites": [x.get("key") for x in c.cites],
            "verdict": verdicts[i].verdict if i in verdicts else "没判",
            "reason": verdicts[i].reason if i in verdicts else "",
        }
        for i, c in enumerate(claims, 1)
    ]
    supported = sum(d["verdict"] == "支撑" for d in details)
    return {
        "citation_support": supported / len(claims) if claims else None,
        "contradictions": sum(d["verdict"] == "矛盾" for d in details),
        "citation_verdicts": details,
    }


SCORE_NAMES = (
    "retrieval_recall",
    "search_yield",
    "seconds",
    "tokens",
    "cost",
    "lookups",
    "unfinished",
    "citation_support",
    "contradictions",
    "correctness",
    "judge_failed",
)
COVERAGE_WEIGHT = {"答到": 1.0, "部分答到": 0.5, "没答到": 0.0}


def recall(keys: list[tuple[int, int]], retrieved: set[int]) -> float | None:
    if not keys:
        return None
    hit = sum(any(a - TOLERANCE <= pid <= b + TOLERANCE for pid in retrieved) for a, b in keys)
    return hit / len(keys)


def _indices_problem(name: str, got: list[int], count: int) -> str | None:
    if sorted(got) != list(range(1, count + 1)):
        return f"{name}的编号应该是 1 到 {count} 各一条，现在是 {sorted(got)}"
    return None


def _check(q: Question, j: Any) -> str | None:
    """判定的结构合不合这道题：种类对、每条都判了、编号不重不漏。合格返回 None。"""
    if uses_rules(q):
        if not isinstance(j, RuleJudgement):
            return f"这道题按「必须 / 不能」判，交回的是 {type(j).__name__}"
        return _indices_problem("必须", [v.index for v in j.must], len(q.must)) or (
            _indices_problem("不能", [v.index for v in j.must_not], len(q.must_not))
        )
    if not isinstance(j, CoverageJudgement):
        return f"这道题按必答要点判，交回的是 {type(j).__name__}"
    return _indices_problem("必答要点", [v.index for v in j.points], len(q.required))


def _detail(q: Question, j: Judgement) -> list[dict]:
    if isinstance(j, CoverageJudgement):
        rows = [("必答", q.required, j.points)]
    else:
        rows = [("必须", q.must, j.must), ("不能", q.must_not, j.must_not)]
    return [
        {"kind": kind, "text": texts[v.index - 1], "verdict": v.verdict, "reason": v.reason}
        for kind, texts, verdicts in rows
        for v in sorted(verdicts, key=lambda v: v.index)
    ]


def _correctness(j: Judgement) -> float:
    if isinstance(j, CoverageJudgement):
        return sum(COVERAGE_WEIGHT[v.verdict] for v in j.points) / len(j.points)
    if any(v.verdict == "违反" for v in j.must_not):
        return 0.0
    passed = sum(v.verdict == "做到" for v in j.must) + len(j.must_not)
    return passed / (len(j.must) + len(j.must_not))


def judge_answer(q: Question, answer: dict, judge: Judge) -> dict[str, Any]:
    """让裁判判一次回答；出错或结构不合法就重试，最多 JUDGE_ATTEMPTS 次，仍不行记为判分失败。"""
    problem = ""
    for _ in range(JUDGE_ATTEMPTS):
        try:
            j = judge(q, answer_text(answer))
        except Exception as exc:  # noqa: BLE001  裁判出错不让整次实验中断
            problem = f"{type(exc).__name__}: {exc}"[:500]
            continue
        problem = _check(q, j) or ""
        if not problem:
            return {
                "correctness": _correctness(j),
                "judge_failed": False,
                "correctness_detail": _detail(q, j),
            }
    return {
        "correctness": None,
        "judge_failed": True,
        "correctness_detail": [{"error": f"判了 {JUDGE_ATTEMPTS} 次都不合格：{problem}"}],
    }


def has_rubric(q: Question) -> bool:
    return bool(q.must or q.must_not) if uses_rules(q) else bool(q.required)


def score_run(
    question: Question,
    run: RunRecord,
    judge: Judge | None = None,
    support_judge: CitationJudge | None = None,
) -> dict[str, Any]:
    """judge 判答得对不对（inferagent.eval.judge）；
    support_judge 判引用支撑（inferagent.eval.support）。"""
    answer = next((e for e in run.events if e.get("type") == "answer"), None)
    answered = answer is not None
    yield_score = search_yield.score(run.events)["yield"] if answered else None
    judged: dict[str, Any] = {
        "correctness": None,
        "judge_failed": None,
        "correctness_detail": [],
    }
    if answer is not None and judge is not None and has_rubric(question):
        judged = judge_answer(question, answer, judge)
    if support_judge is not None:
        judged |= judge_citations(answer, support_judge)
    return {
        "retrieval_recall": recall(question.key_paragraphs, run.retrieved_pids),
        "search_yield": yield_score,
        "seconds": run.seconds,
        "tokens": run.tokens,
        "cost": run.cost,
        "lookups": sum(e.get("type") == "search" for e in run.events),
        "unfinished": not answered,
        **judged,
    }
