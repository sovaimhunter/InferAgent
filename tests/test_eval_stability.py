"""稳定性：同一题跑两遍，两次「答得对不对」的分差。

seam：给同一题的两次运行（answer_one 的输出）打稳定性分。裁判换成按顺序返回预设判定的假裁判。
- correctness_diff = |第 1 遍 correctness − 第 2 遍 correctness|，0–1，越小越稳；
- 任一遍没答完或判分失败，分差没法算，是 None（两遍各自的情况照记，不抛出）。
"""

from __future__ import annotations

import pytest

from inferagent.eval.judge import CoverageJudgement, PointVerdict
from inferagent.eval.questions import Question
from inferagent.eval.stability import compare_runs


def _answered(text: str) -> dict:
    answer = {"type": "answer", "answer": text, "cites": [], "reasons": [], "gaps": ""}
    return {
        "events": [
            {"type": "start"},
            {"type": "search", "tool": "notes", "query": "陈远"},
            {"type": "found", "tool": "notes", "notes": [{"id": 100}]},
            {"type": "writing"},
            answer,
        ],
        "retrieved_pids": [1],
        "seconds": 30.0,
        "tokens": 1000,
        "cost": 0.001,
        "answer": answer,
    }


UNFINISHED = {
    "events": [{"type": "start"}, {"type": "error", "message": "超时（1800 秒）"}],
    "retrieved_pids": [],
    "seconds": 1800.0,
    "tokens": 0,
    "cost": 0.0,
    "answer": None,
}


def _covered(*verdicts: str) -> CoverageJudgement:
    return CoverageJudgement(
        points=[
            PointVerdict(index=i, verdict=v, reason="r")  # type: ignore[arg-type]
            for i, v in enumerate(verdicts, 1)
        ]
    )


class SequenceJudge:
    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.answers: list[str] = []

    def __call__(self, question: Question, answer: str):
        self.answers.append(answer)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


Q = Question(qid="q02", text="陈远是谁", category=1, required=["长子", "父亲", "嫡长", "其他"])


def test_diff_is_the_absolute_gap_between_the_two_correctness_scores() -> None:
    judge = SequenceJudge(
        _covered("答到", "答到", "答到", "没答到"), _covered("答到", "部分答到", "没答到", "没答到")
    )
    s = compare_runs(Q, _answered("第一遍"), _answered("第二遍"), judge)
    assert s["correctness_runs"] == [0.75, 0.375]
    assert s["correctness_diff"] == pytest.approx(0.375)
    assert judge.answers[0].endswith("第一遍") and judge.answers[1].endswith("第二遍")


def test_second_run_better_still_gives_a_positive_gap() -> None:
    judge = SequenceJudge(
        _covered("没答到", "没答到", "没答到", "没答到"), _covered("答到", "答到", "答到", "答到")
    )
    s = compare_runs(Q, _answered("a"), _answered("b"), judge)
    assert s["correctness_diff"] == 1.0


def test_identical_verdicts_give_zero() -> None:
    judge = SequenceJudge(
        _covered("答到", "答到", "没答到", "没答到"), _covered("没答到", "答到", "答到", "没答到")
    )
    s = compare_runs(Q, _answered("a"), _answered("b"), judge)
    assert s["correctness_diff"] == 0.0


def test_unfinished_run_means_no_diff_but_both_runs_are_reported() -> None:
    judge = SequenceJudge(_covered("答到", "答到", "答到", "答到"))
    s = compare_runs(Q, _answered("a"), UNFINISHED, judge)
    assert s["correctness_diff"] is None
    assert s["correctness_runs"] == [1.0, None]
    assert s["unfinished_runs"] == [False, True]
    assert len(judge.answers) == 1  # 没答完的那遍不判


def test_judge_failure_on_one_run_means_no_diff() -> None:
    boom = RuntimeError("裁判挂了")
    judge = SequenceJudge(_covered("答到", "答到", "答到", "答到"), boom, boom, boom)
    s = compare_runs(Q, _answered("a"), _answered("b"), judge)
    assert s["correctness_diff"] is None
    assert s["correctness_runs"] == [1.0, None]
    assert s["judge_failed_runs"] == [False, True]
