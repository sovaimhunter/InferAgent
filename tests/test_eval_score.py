"""给一次运行打分：一道题的评分标准 + 这次运行的记录（事件流、查到的段落、用时、用量）→ 分数。

这一步只有代码算的分：检索召回、查阅有效率、成本和耗时（含没答完）。
"""

import pytest

from inferagent.eval.questions import Question
from inferagent.eval.score import Claim, RunRecord, SupportVerdict, score_run


def _question(keys: list[tuple[int, int]]) -> Question:
    return Question(qid="q99", text="陈远是谁", category=1, key_paragraphs=keys)


def _answered(lookups: int = 2) -> list[dict]:
    events: list[dict] = [{"type": "start"}]
    for i in range(lookups):
        events += [
            {"type": "search", "tool": "notes", "query": f"陈远 {i}"},
            {"type": "found", "tool": "notes", "notes": [{"id": 100 + i}]},
        ]
    events += [
        {"type": "writing"},
        {
            "type": "answer",
            "answer": "陈远负责港务登记 [1](#cite-n100)。",
            "cites": [{"kind": "note", "note": {"id": 100}}],
            "reasons": [{"point": "x", "note_ids": [100], "places": []}],
        },
    ]
    return events


def _record(events: list[dict], retrieved: set[int], **kw) -> RunRecord:
    base = {"seconds": 12.5, "tokens": 3000, "cost": 0.004}
    return RunRecord(events=events, retrieved_pids=retrieved, **{**base, **kw})


def test_recall_counts_key_paragraphs_found_within_two() -> None:
    q = _question([(1000, 1000), (2000, 2000), (3000, 3000), (4000, 4000)])
    # 1000 原样查到；2000 差 2 段算命中；3000 差 3 段不算；4000 没查到
    s = score_run(q, _record(_answered(), {1000, 2002, 3003, 50}))
    assert s["retrieval_recall"] == 0.5


def test_recall_tolerance_below_the_key_paragraph() -> None:
    q = _question([(1000, 1000), (2000, 2000)])
    s = score_run(q, _record(_answered(), {998, 1997}))
    assert s["retrieval_recall"] == 0.5


def test_paragraph_range_counts_once_and_is_hit_anywhere_inside_or_near() -> None:
    q = _question([(154394, 154400), (171706, 171706)])
    assert score_run(q, _record(_answered(), {154397}))["retrieval_recall"] == 0.5
    assert score_run(q, _record(_answered(), {154402}))["retrieval_recall"] == 0.5
    assert score_run(q, _record(_answered(), {154403}))["retrieval_recall"] == 0.0
    assert score_run(q, _record(_answered(), {154392, 171708}))["retrieval_recall"] == 1.0


def test_no_key_paragraphs_means_no_recall_score() -> None:
    s = score_run(_question([]), _record(_answered(), {1}))
    assert s["retrieval_recall"] is None


def test_search_yield_is_the_existing_evaluator() -> None:
    # 查了 4 次，只有第一次查到的笔记 100 被回答引用：有效率 1/4（和 search_yield 的算法一致）
    s = score_run(_question([(1, 1)]), _record(_answered(lookups=4), set()))
    assert s["search_yield"] == 0.25


def test_cost_time_and_lookups() -> None:
    s = score_run(
        _question([(1, 1)]),
        _record(_answered(lookups=3), set(), seconds=40.0, tokens=9000, cost=0.02),
    )
    assert s["seconds"] == 40.0
    assert s["tokens"] == 9000
    assert s["cost"] == 0.02
    assert s["lookups"] == 3
    assert s["unfinished"] is False


def test_unfinished_run_still_reports_cost_and_recall_but_no_yield() -> None:
    events = [
        {"type": "start"},
        {"type": "search", "tool": "text", "query": "陈远"},
        {"type": "found", "tool": "text", "places": ["第 400 章第 3 段"]},
        {"type": "error", "message": "回答过程中出错了"},
    ]
    s = score_run(_question([(1000, 1000)]), _record(events, {1000}, seconds=7.0))
    assert s["unfinished"] is True
    assert s["lookups"] == 1
    assert s["seconds"] == 7.0
    assert s["retrieval_recall"] == 1.0  # 查到了就是查到了，和答没答完无关
    assert s["search_yield"] is None  # 没有回答，谈不上用上没有


def test_run_with_no_events_at_all_is_unfinished() -> None:
    s = score_run(_question([(1, 1)]), _record([], set(), tokens=0, cost=0.0))
    assert s["unfinished"] is True
    assert s["lookups"] == 0
    assert s["retrieval_recall"] == 0.0


def test_unknown_cost_is_none() -> None:
    s = score_run(_question([(1, 1)]), _record(_answered(), set(), cost=None))
    assert s["cost"] is None


@pytest.mark.parametrize("last", ["queued", "writing"])
def test_run_cut_off_midway_is_unfinished(last: str) -> None:
    s = score_run(_question([(1, 1)]), _record([{"type": "start"}, {"type": last}], set()))
    assert s["unfinished"] is True


# ---------------------------------------------------------------------------
# 引用支撑率（裁判）：回答里每句带引用的话 + 它引用的来源 → 裁判判支撑 / 不支撑 / 矛盾。
# 测试里换成返回预设判定的假裁判，不联网。
# ---------------------------------------------------------------------------


NOTE_100 = {"key": "n100", "kind": "note", "note": {"id": 100, "content": "陈远负责港务登记"}}
NOTE_101 = {"key": "n101", "kind": "note", "note": {"id": 101, "content": "陈远修行功法"}}
TEXT_7 = {"key": "p7-8", "kind": "text", "place": "第 3 章第 1–2 段", "notes": []}


def _answer_event(text: str, cites: list[dict]) -> dict:
    return {"type": "answer", "answer": text, "cites": cites, "reasons": []}


class FakeSupportJudge:
    """按句子顺序返回预设判定，并记下收到了哪些句子。"""

    def __init__(self, verdicts: list[str]) -> None:
        self.verdicts = verdicts
        self.calls: list[list[Claim]] = []

    def __call__(self, claims: list[Claim]) -> list[SupportVerdict]:
        self.calls.append(claims)
        return [
            SupportVerdict(index=i, verdict=v, reason=f"理由{i}")  # type: ignore[arg-type]
            for i, v in enumerate(self.verdicts, 1)
        ]


def test_support_rate_counts_supported_cited_sentences_and_contradictions() -> None:
    text = (
        "陈远负责港务登记[1](#cite-n100)。他后来修成筑基[2](#cite-n101)。"
        "这一点原文写得很清楚。\n"
        "他死在第三章。[3](#cite-p7-8)"
    )
    events = [{"type": "start"}, _answer_event(text, [NOTE_100, NOTE_101, TEXT_7])]
    judge = FakeSupportJudge(["支撑", "不支撑", "矛盾"])
    s = score_run(_question([(1, 1)]), _record(events, set()), support_judge=judge)

    # 只有带引用的三句交给裁判，没引用的那句不算；句子去掉角标，带上它引用的来源
    (claims,) = judge.calls
    assert [c.sentence for c in claims] == [
        "陈远负责港务登记。",
        "他后来修成筑基。",
        "他死在第三章。",
    ]
    assert [[c["key"] for c in claim.cites] for claim in claims] == [["n100"], ["n101"], ["p7-8"]]
    assert s["citation_support"] == pytest.approx(1 / 3)
    assert s["contradictions"] == 1
    # 逐句判定留着，写进 Langfuse
    assert [(v["sentence"], v["verdict"], v["reason"]) for v in s["citation_verdicts"]] == [
        ("陈远负责港务登记。", "支撑", "理由1"),
        ("他后来修成筑基。", "不支撑", "理由2"),
        ("他死在第三章。", "矛盾", "理由3"),
    ]
    assert s["citation_verdicts"][2]["cites"] == ["p7-8"]


def test_sentence_citing_two_sources_is_judged_once_against_both() -> None:
    text = "陈远负责港务登记，修成筑基[1](#cite-n100)[2](#cite-n101)。"
    events = [_answer_event(text, [NOTE_100, NOTE_101])]
    judge = FakeSupportJudge(["支撑"])
    s = score_run(_question([]), _record(events, set()), support_judge=judge)
    (claims,) = judge.calls
    assert len(claims) == 1
    assert [c["key"] for c in claims[0].cites] == ["n100", "n101"]
    assert s["citation_support"] == 1.0
    assert s["contradictions"] == 0


def test_answer_without_citations_has_no_support_rate_and_skips_the_judge() -> None:
    events = [_answer_event("陈远负责港务登记。原文没写他后来怎样。", [])]
    judge = FakeSupportJudge([])
    s = score_run(_question([(1, 1)]), _record(events, set()), support_judge=judge)
    assert judge.calls == []
    assert s["citation_support"] is None  # 没有带引用的句子，比例无从谈起
    assert s["contradictions"] == 0
    assert s["citation_verdicts"] == []


def test_unfinished_run_has_no_citation_scores_and_skips_the_judge() -> None:
    events = [
        {"type": "start"},
        {"type": "search", "tool": "notes", "query": "陈远"},
        {"type": "error", "message": "超时"},
    ]
    judge = FakeSupportJudge(["支撑"])
    s = score_run(_question([(1, 1)]), _record(events, set()), support_judge=judge)
    assert judge.calls == []
    assert s["unfinished"] is True
    assert s["citation_support"] is None
    assert s["contradictions"] is None


def test_list_items_split_at_semicolons_and_drop_markdown() -> None:
    # 页面上的回答常是列表，一行里用分号隔开几件事，各带角标
    text = (
        "**结论**：陈远负责港务登记 [1](#cite-n100)。\n"
        "- **亲族**：妻胡氏 [2](#cite-n101)；舅舅是安思危 [3](#cite-p7-8)\n"
        "- 没有出处的一行"
    )
    events = [_answer_event(text, [NOTE_100, NOTE_101, TEXT_7])]
    judge = FakeSupportJudge(["支撑", "支撑", "支撑"])
    score_run(_question([]), _record(events, set()), support_judge=judge)
    (claims,) = judge.calls
    assert [c.sentence for c in claims] == [
        "结论：陈远负责港务登记。",
        "亲族：妻胡氏；",
        "舅舅是安思危",
    ]


def test_support_judge_error_leaves_citation_scores_empty_and_keeps_the_rest() -> None:
    def broken(claims: list[Claim]) -> list[SupportVerdict]:
        raise RuntimeError("接口 429")

    events = [_answer_event("陈远负责港务登记[1](#cite-n100)。", [NOTE_100])]
    s = score_run(_question([(1, 1)]), _record(events, {1}), support_judge=broken)
    assert s["citation_support"] is None
    assert s["contradictions"] is None
    assert "接口 429" in s["citation_verdicts"][0]["error"]
    assert s["retrieval_recall"] == 1.0
    assert s["unfinished"] is False


def test_both_judges_together_give_both_sets_of_scores() -> None:
    from inferagent.eval.judge import CoverageJudgement

    q = Question(qid="q99", text="陈远是谁", category=1, required=["负责港务登记"])

    def correctness_judge(question: Question, answer: str) -> CoverageJudgement:
        return CoverageJudgement.model_validate(
            {"points": [{"index": 1, "verdict": "答到", "reason": "写了"}]}
        )

    events = [_answer_event("陈远负责港务登记[1](#cite-n100)。", [NOTE_100])]
    s = score_run(
        q,
        _record(events, set()),
        judge=correctness_judge,
        support_judge=FakeSupportJudge(["矛盾"]),
    )
    assert s["correctness"] == 1.0
    assert s["judge_failed"] is False
    assert s["citation_support"] == 0.0
    assert s["contradictions"] == 1
