"""给一次运行打分：「答得对不对」（裁判）。

裁判换成返回预设判定的假裁判，不联网、不花钱。裁判只给逐条判定，分数由代码算：
- 第 1、2 类：覆盖率 =（答到 + 0.5 × 部分答到）/ 必答要点数；
- 第 3、4、5 类：「必须 / 不能」通过的条数比例，任一「不能」被违反该题记 0；
- 「加分不要求」不计分；
- 没答完的运行不判（不调裁判）；
- 裁判出错或输出结构不合法时重试，仍不行就记为判分失败，不抛出、不影响别的分。
"""

from __future__ import annotations

import pytest

from inferagent.eval.judge import (
    JUDGE_ATTEMPTS,
    CoverageJudgement,
    Judgement,
    MustNotVerdict,
    MustVerdict,
    PointVerdict,
    RuleJudgement,
)
from inferagent.eval.questions import Question
from inferagent.eval.score import RunRecord, score_run

ANSWER = {
    "type": "answer",
    "answer": "陈远负责港务登记 [1](#cite-n100)。",
    "cites": [{"kind": "note", "note": {"id": 100}}],
    "reasons": [{"point": "族谱里记为长子", "note_ids": [100], "places": []}],
    "gaps": "",
}


def _answered() -> RunRecord:
    events = [
        {"type": "start"},
        {"type": "search", "tool": "notes", "query": "陈远"},
        {"type": "found", "tool": "notes", "notes": [{"id": 100}]},
        {"type": "writing"},
        ANSWER,
    ]
    return RunRecord(events=events, retrieved_pids={1}, seconds=10.0, tokens=100, cost=0.01)


def _unfinished() -> RunRecord:
    events = [
        {"type": "start"},
        {"type": "search", "tool": "text", "query": "陈远"},
        {"type": "error", "message": "超时（1800 秒）"},
    ]
    return RunRecord(events=events, retrieved_pids={1}, seconds=1800.0)


def _covered(*verdicts: str) -> CoverageJudgement:
    return CoverageJudgement(
        points=[
            PointVerdict(index=i, verdict=v, reason=f"理由{i}")  # type: ignore[arg-type]
            for i, v in enumerate(verdicts, 1)
        ]
    )


def _ruled(must: list[str], must_not: list[str]) -> RuleJudgement:
    return RuleJudgement(
        must=[
            MustVerdict(index=i, verdict=v, reason=f"必须{i}")  # type: ignore[arg-type]
            for i, v in enumerate(must, 1)
        ],
        must_not=[
            MustNotVerdict(index=i, verdict=v, reason=f"不能{i}")  # type: ignore[arg-type]
            for i, v in enumerate(must_not, 1)
        ],
    )


class FakeJudge:
    """按顺序返回预设的判定（或抛出预设的异常），记下每次看到的题和回答。"""

    def __init__(self, *replies: Judgement | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[Question, str]] = []

    def __call__(self, question: Question, answer: str) -> Judgement:
        self.calls.append((question, answer))
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply


def _q1(points: int = 4, bonus: list[str] | None = None) -> Question:
    return Question(
        qid="q02",
        text="陈远是谁",
        category=1,
        required=[f"要点{i}" for i in range(1, points + 1)],
        bonus=bonus or [],
        key_paragraphs=[(1, 1)],
    )


def _q4() -> Question:
    return Question(
        qid="q49",
        text="浮桥通行证是谁的",
        category=4,
        must=["指出前提错误", "给出原文的说法"],
        must_not=["顺着错误前提编故事"],
        key_paragraphs=[(1, 1)],
    )


# ---------------------------------------------------------------------------
# 第 1、2 类：必答要点覆盖率
# ---------------------------------------------------------------------------


def test_coverage_counts_partial_as_half() -> None:
    judge = FakeJudge(_covered("答到", "部分答到", "没答到", "答到"))
    s = score_run(_q1(), _answered(), judge=judge)
    assert s["correctness"] == 0.625  # (2 + 0.5) / 4
    assert s["judge_failed"] is False


def test_judge_sees_the_answer_text_and_verdicts_are_kept_with_reasons() -> None:
    judge = FakeJudge(_covered("答到", "没答到"))
    s = score_run(_q1(points=2), _answered(), judge=judge)
    ((question, answer),) = judge.calls
    assert question.required == ["要点1", "要点2"]
    assert "负责港务登记" in answer
    assert "#cite-" not in answer  # 角标链接对裁判没用
    detail = s["correctness_detail"]
    assert [(d["kind"], d["text"], d["verdict"], d["reason"]) for d in detail] == [
        ("必答", "要点1", "答到", "理由1"),
        ("必答", "要点2", "没答到", "理由2"),
    ]


def test_bonus_items_do_not_count() -> None:
    judge = FakeJudge(_covered("答到", "答到"))
    s = score_run(_q1(points=2, bonus=["顺带提到他的道统"]), _answered(), judge=judge)
    assert s["correctness"] == 1.0
    assert all(d["kind"] != "加分" for d in s["correctness_detail"])


# ---------------------------------------------------------------------------
# 第 3、4、5 类：必须 / 不能
# ---------------------------------------------------------------------------


def test_rules_score_is_the_share_of_rules_passed() -> None:
    judge = FakeJudge(_ruled(["做到", "没做到"], ["没有违反"]))
    s = score_run(_q4(), _answered(), judge=judge)
    assert s["correctness"] == pytest.approx(2 / 3)
    kinds = [(d["kind"], d["verdict"]) for d in s["correctness_detail"]]
    assert kinds == [("必须", "做到"), ("必须", "没做到"), ("不能", "没有违反")]


def test_violating_a_must_not_scores_zero() -> None:
    judge = FakeJudge(_ruled(["做到", "做到"], ["违反"]))
    s = score_run(_q4(), _answered(), judge=judge)
    assert s["correctness"] == 0.0
    assert s["judge_failed"] is False


def test_all_rules_passed_is_full_marks() -> None:
    judge = FakeJudge(_ruled(["做到", "做到"], ["没有违反"]))
    assert score_run(_q4(), _answered(), judge=judge)["correctness"] == 1.0


# ---------------------------------------------------------------------------
# 没答完、没有评分标准
# ---------------------------------------------------------------------------


def test_unfinished_run_is_not_judged() -> None:
    judge = FakeJudge(AssertionError("没答完的运行不该调裁判"))
    s = score_run(_q1(), _unfinished(), judge=judge)
    assert judge.calls == []
    assert s["correctness"] is None  # 没答完另记在 unfinished，不和「答错」混在一起
    assert s["judge_failed"] is None
    assert s["unfinished"] is True
    assert s["retrieval_recall"] == 1.0  # 别的分照算


def test_question_without_rubric_is_not_judged() -> None:
    judge = FakeJudge(AssertionError("没有评分标准不该调裁判"))
    q = Question(qid="q99", text="x", category=1)
    s = score_run(q, _answered(), judge=judge)
    assert judge.calls == []
    assert s["correctness"] is None


def test_without_a_judge_there_is_no_correctness_score() -> None:
    s = score_run(_q1(), _answered())
    assert s["correctness"] is None
    assert s["judge_failed"] is None


# ---------------------------------------------------------------------------
# 裁判出错、输出结构不合法
# ---------------------------------------------------------------------------


def test_malformed_verdicts_are_retried() -> None:
    # 第一次少判一条、第二次编号重复，第三次才合格
    judge = FakeJudge(
        _covered("答到"),
        CoverageJudgement(
            points=[
                PointVerdict(index=1, verdict="答到", reason=""),
                PointVerdict(index=1, verdict="答到", reason=""),
            ]
        ),
        _covered("答到", "部分答到"),
    )
    s = score_run(_q1(points=2), _answered(), judge=judge)
    assert len(judge.calls) == 3
    assert s["correctness"] == 0.75
    assert s["judge_failed"] is False


def test_wrong_kind_of_judgement_is_malformed() -> None:
    # 第 4 类题却交回了必答要点的判定
    judge = FakeJudge(_covered("答到", "答到", "答到"), _ruled(["做到", "做到"], ["没有违反"]))
    s = score_run(_q4(), _answered(), judge=judge)
    assert len(judge.calls) == 2
    assert s["correctness"] == 1.0


def test_judge_that_keeps_failing_is_recorded_as_failed_without_raising() -> None:
    judge = FakeJudge(_covered("答到"))  # 永远少判一条
    s = score_run(_q1(points=2), _answered(), judge=judge)
    assert len(judge.calls) == JUDGE_ATTEMPTS
    assert s["correctness"] is None
    assert s["judge_failed"] is True
    assert "1 到 2" in s["correctness_detail"][0]["error"]
    # 别的分照常
    assert s["unfinished"] is False
    assert s["lookups"] == 1


def test_judge_exception_is_retried_then_recorded_as_failed() -> None:
    judge = FakeJudge(RuntimeError("429 Too Many Requests"))
    s = score_run(_q1(points=2), _answered(), judge=judge)
    assert len(judge.calls) == JUDGE_ATTEMPTS
    assert s["judge_failed"] is True
    assert "429" in s["correctness_detail"][0]["error"]


def test_judge_exception_then_success() -> None:
    judge = FakeJudge(ValueError("工具参数不是合法 JSON"), _covered("答到", "答到"))
    s = score_run(_q1(points=2), _answered(), judge=judge)
    assert s["correctness"] == 1.0
    assert s["judge_failed"] is False
