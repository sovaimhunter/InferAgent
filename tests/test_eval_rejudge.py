"""重判：不重新答题，拿 Langfuse 里已有实验存下的运行记录（任务输出），按当前评分标准和裁判重判。

seam 是「给一次运行打分」的变体：输入当前评分标准 + 已存的任务输出（Langfuse 返回的是 JSON
字符串），输出和正常测评同一套分数。问道答题（inferagent.api.ask.run）一次都不能被调用。
"""

from __future__ import annotations

import json

import pytest

from inferagent.eval.judge import (
    CoverageJudgement,
    Judgement,
    MustNotVerdict,
    MustVerdict,
    PointVerdict,
    RuleJudgement,
)
from inferagent.eval.questions import Question
from inferagent.eval.rejudge import rescore
from inferagent.eval.score import Claim, SupportVerdict

ANSWER = {
    "type": "answer",
    "answer": "陈远负责港务登记 [1](#cite-n100)。",
    "cites": [{"kind": "note", "key": "n100", "note": {"id": 100}}],
    "reasons": [{"point": "族谱里记为长子", "note_ids": [100], "places": []}],
    "gaps": "",
}

# 正常测评存进 Langfuse 的任务输出（answer_one 的返回值）
STORED = {
    "events": [
        {"type": "start", "chapter": 3, "persons": ["陈远"]},
        {"type": "search", "tool": "notes", "query": "陈远"},
        {"type": "found", "tool": "notes", "notes": [{"id": 100}]},
        {"type": "search", "tool": "text", "query": "陈远 登记"},
        {"type": "found", "tool": "text", "places": []},
        {"type": "writing"},
        ANSWER,
    ],
    "retrieved_pids": [1001, 5000],
    "seconds": 95.3,
    "tokens": 41000,
    "cost": 0.0123,
    "answer": ANSWER,
}

ALL_SCORES = {
    "retrieval_recall",
    "search_yield",
    "seconds",
    "tokens",
    "cost",
    "lookups",
    "unfinished",
    "correctness",
    "judge_failed",
    "citation_support",
    "contradictions",
}


class FakeJudge:
    """返回预设判定；None 表示这题不该被判（被调用就失败）。"""

    def __init__(self, reply: Judgement | None) -> None:
        self.reply = reply
        self.calls: list[tuple[Question, str]] = []

    def __call__(self, question: Question, answer: str) -> Judgement:
        self.calls.append((question, answer))
        assert self.reply is not None, "这题不该调裁判"
        return self.reply


class FakeSupport:
    def __init__(self) -> None:
        self.calls: list[list[Claim]] = []

    def __call__(self, claims: list[Claim]) -> list[SupportVerdict]:
        self.calls.append(claims)
        return [
            SupportVerdict(index=i, verdict="支撑", reason="对得上")
            for i in range(1, len(claims) + 1)
        ]


@pytest.fixture(autouse=True)
def no_answering(monkeypatch: pytest.MonkeyPatch) -> None:
    """重判不能答题：问道的运行函数一被调用就让测试失败。"""

    def boom(*_a, **_k):
        raise AssertionError("重判调用了问道答题")

    monkeypatch.setattr("inferagent.api.ask.run", boom)
    monkeypatch.setattr("inferagent.eval.experiment.ask_run", boom)
    monkeypatch.setattr("inferagent.eval.experiment.answer_one", boom)


def _q(required: list[str]) -> Question:
    return Question(
        qid="q02", text="陈远是谁", category=1, required=required, key_paragraphs=[(1000, 1000)]
    )


def test_rejudges_stored_output_with_every_score_and_no_answering() -> None:
    judge = FakeJudge(
        CoverageJudgement(
            points=[
                PointVerdict(index=1, verdict="答到", reason="原话"),
                PointVerdict(index=2, verdict="部分答到", reason="只说了一半"),
            ]
        )
    )
    support = FakeSupport()
    s = rescore(_q(["长子", "仲脉嫡长"]), json.dumps(STORED, ensure_ascii=False), judge, support)
    assert set(s) >= ALL_SCORES
    assert s["correctness"] == 0.75
    assert s["judge_failed"] is False
    assert s["citation_support"] == 1.0
    assert s["contradictions"] == 0
    # 代码分照旧：来自存下的运行记录，不重新跑
    assert s["retrieval_recall"] == 1.0  # 1001 离关键段落 1000 只差 1 段
    assert s["lookups"] == 2
    assert s["seconds"] == 95.3
    assert s["tokens"] == 41000
    assert s["cost"] == 0.0123
    assert s["unfinished"] is False
    assert s["search_yield"] == 0.5  # 查了 2 次，只有笔记 100 那次被用上
    assert len(judge.calls) == 1 and len(support.calls) == 1
    assert "陈远负责港务登记" in judge.calls[0][1]


def test_uses_the_current_rubric_not_the_old_one() -> None:
    """评分标准改了（这里从 2 条要点改成 1 条），重判按新的判。"""
    judge = FakeJudge(CoverageJudgement(points=[PointVerdict(index=1, verdict="答到", reason="x")]))
    s = rescore(_q(["长子"]), STORED, judge, FakeSupport())
    assert judge.calls[0][0].required == ["长子"]
    assert s["correctness"] == 1.0


def test_rule_questions_rejudge_with_must_and_must_not() -> None:
    q = Question(
        qid="q49", text="浮桥通行证是谁的", category=4, must=["指出前提错误"], must_not=["编故事"]
    )
    judge = FakeJudge(
        RuleJudgement(
            must=[MustVerdict(index=1, verdict="做到", reason="a")],
            must_not=[MustNotVerdict(index=1, verdict="违反", reason="b")],
        )
    )
    s = rescore(q, STORED, judge, FakeSupport())
    assert s["correctness"] == 0.0


def test_stored_unfinished_run_stays_unfinished_and_is_not_judged() -> None:
    stored = {
        "events": [
            {"type": "start"},
            {"type": "search", "tool": "text", "query": "陈远"},
            {"type": "error", "message": "超时（1800 秒）"},
        ],
        "retrieved_pids": [],
        "seconds": 1800.0,
        "tokens": 9000,
        "cost": 0.01,
        "answer": None,
    }
    judge, support = FakeJudge(None), FakeSupport()
    s = rescore(_q(["长子"]), json.dumps(stored), judge, support)
    assert s["unfinished"] is True
    assert s["correctness"] is None and s["citation_support"] is None
    assert judge.calls == [] and support.calls == []
    assert s["seconds"] == 1800.0 and s["lookups"] == 1


def test_task_error_text_counts_as_unfinished() -> None:
    """原实验里任务本身抛错时，Langfuse 存的是错误文字，不是 JSON。"""
    s = rescore(_q(["长子"]), "Traceback: boom", FakeJudge(None), FakeSupport())
    assert s["unfinished"] is True
    assert s["correctness"] is None
