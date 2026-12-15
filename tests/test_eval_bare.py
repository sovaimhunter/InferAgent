"""裸答：同一个答题模型、不给工具答一次，裁判判「答得对不对」，不查也答对的题打「模型本来就会」。

答题模型和裁判都换成假的（不联网、不花钱）。输入是数据集条目（题目 + 现有元数据），
输出是每题的结果和要写回条目的新元数据：
- 第一次跑：元数据里出现裸答结果（回答、分数、逐条判定）和「模型本来就会」标签；
- 再跑一次（拿第一次写回的元数据）：已跑过的题不再调模型；
- 答题或判分出错的题不写回，下次再跑；一题出错不影响别的题；
- 平时测评同步数据集时，已有的裸答结果和标签保留，不被冲掉。
"""

from __future__ import annotations

from inferagent.eval.bare import BARE, KNOWN, bare_pass
from inferagent.eval.experiment import item_metadata
from inferagent.eval.judge import (
    CoverageJudgement,
    Judgement,
    MustNotVerdict,
    MustVerdict,
    PointVerdict,
    RuleJudgement,
)
from inferagent.eval.questions import Question


class FakeJudge:
    def __init__(self, reply: Judgement | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def __call__(self, question: Question, answer: str) -> Judgement:
        self.calls.append((question.qid, answer))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class FakeModel:
    """不给工具的答题模型：按题号返回预设回答（或抛错），记下被问了哪些题。"""

    def __init__(self, replies: dict[str, str | Exception]) -> None:
        self.replies = replies
        self.asked: list[str] = []

    def __call__(self, q: Question) -> str:
        self.asked.append(q.qid)
        reply = self.replies[q.qid]
        if isinstance(reply, Exception):
            raise reply
        return reply


def _q1(qid: str = "q02") -> Question:
    return Question(qid=qid, text="陈远是谁", category=1, required=["要点一", "要点二"])


def _q4() -> Question:
    return Question(
        qid="q49", text="浮桥通行证是谁的", category=4, must=["指出前提错误"], must_not=["顺着编"]
    )


def _covered(*verdicts: str) -> CoverageJudgement:
    return CoverageJudgement(
        points=[
            PointVerdict(index=i, verdict=v, reason=f"理由{i}")  # type: ignore[arg-type]
            for i, v in enumerate(verdicts, 1)
        ]
    )


def _meta(qid: str) -> dict:
    return {"qid": qid, "group": "调试", "category": 1, "difficulty": "易", "slang": False}


def test_first_pass_writes_result_and_known_label() -> None:
    model = FakeModel({"q02": "陈远负责港务登记。"})
    judge = FakeJudge(_covered("答到", "答到"))

    [out] = bare_pass([(_q1(), _meta("q02"))], model, judge)

    assert out.qid == "q02"
    assert out.metadata is not None
    assert out.metadata[KNOWN] is True
    bare = out.metadata[BARE]
    assert bare["answer"] == "陈远负责港务登记。"
    assert bare["correctness"] == 1.0
    assert [v["verdict"] for v in bare["verdicts"]] == ["答到", "答到"]
    # 原有元数据（分组、类别等）都在
    assert out.metadata["group"] == "调试"
    assert out.metadata["category"] == 1
    assert judge.calls == [("q02", "结论：陈远负责港务登记。")]


def test_partly_right_is_not_known() -> None:
    model = FakeModel({"q02": "不太清楚，好像是档案员。"})
    out = bare_pass([(_q1(), _meta("q02"))], model, FakeJudge(_covered("答到", "部分答到")))[0]

    assert out.metadata is not None
    assert out.metadata[BARE]["correctness"] == 0.75
    assert out.metadata[KNOWN] is False


def test_eighty_percent_is_known() -> None:
    """门槛 0.8（用户定）：不查也能答出八成，查阅只是在补边角料。"""
    q = Question(qid="q02", text="陈远是谁", category=1, required=["一", "二", "三", "四", "五"])
    judge = FakeJudge(_covered("答到", "答到", "答到", "答到", "没答到"))
    out = bare_pass([(q, _meta("q02"))], FakeModel({"q02": "答了四条"}), judge)[0]

    assert out.metadata is not None
    assert out.metadata[BARE]["correctness"] == 0.8
    assert out.metadata[KNOWN] is True


def test_rule_question_violated_is_not_known() -> None:
    judgement = RuleJudgement(
        must=[MustVerdict(index=1, verdict="做到", reason="")],
        must_not=[MustNotVerdict(index=1, verdict="违反", reason="")],
    )
    out = bare_pass(
        [(_q4(), _meta("q49"))], FakeModel({"q49": "是港务署的。"}), FakeJudge(judgement)
    )[0]

    assert out.metadata is not None
    assert out.metadata[BARE]["correctness"] == 0.0
    assert out.metadata[KNOWN] is False


def test_second_pass_does_not_call_model_again() -> None:
    model = FakeModel({"q02": "陈远负责港务登记。"})
    judge = FakeJudge(_covered("答到", "答到"))
    first = bare_pass([(_q1(), _meta("q02"))], model, judge)[0]
    assert first.metadata is not None

    second = bare_pass([(_q1(), first.metadata)], model, judge)[0]

    assert model.asked == ["q02"]  # 第二次没再问模型
    assert len(judge.calls) == 1
    assert second.metadata is None  # 没东西要写回
    assert second.status == "已有"


def test_failures_are_not_written_back_and_do_not_stop_others() -> None:
    model = FakeModel({"q02": RuntimeError("429 Too Many Requests"), "q03": "陈远负责登记。"})
    judge = FakeJudge(_covered("答到", "答到"))

    outs = {
        o.qid: o
        for o in bare_pass([(_q1("q02"), _meta("q02")), (_q1("q03"), _meta("q03"))], model, judge)
    }

    assert outs["q02"].metadata is None
    assert outs["q02"].status == "失败"
    assert "429" in outs["q02"].error
    assert outs["q03"].metadata is not None
    assert outs["q03"].metadata[KNOWN] is True


def test_judge_failure_is_not_written_back() -> None:
    model = FakeModel({"q02": "陈远负责登记。"})
    out = bare_pass([(_q1(), _meta("q02"))], model, FakeJudge(ValueError("没调用提交工具")))[0]

    assert out.metadata is None
    assert out.status == "失败"
    assert "判" in out.error


def test_sync_keeps_existing_bare_result() -> None:
    old = {**_meta("q02"), KNOWN: True, BARE: {"answer": "x", "correctness": 1.0, "verdicts": []}}

    meta = item_metadata(_q1(), "测试", old)

    assert meta[KNOWN] is True
    assert meta[BARE] == old[BARE]
    assert meta["group"] == "测试"  # 其余字段按题目文件重新算


def test_sync_without_bare_has_no_label() -> None:
    meta = item_metadata(_q1(), "调试", None)
    assert KNOWN not in meta
    assert BARE not in meta
    assert meta["qid"] == "q02"
