"""裁判校准：导出「回答 + 裁判逐条判定」成人能直接填的表格，填好后算人工和裁判的一致率。

- 导出：每条裁判判定一行（必答要点 / 必须 / 不能 / 引用的句子），带可选判定，「人工判定」空着；
  判分失败的题没有逐条判定，不导出它的答得对不对；约 15 题时按类别轮流挑，每类都有。
- 一致率：只算填了人工判定的行；总体和按指标（答得对不对、引用支撑）各一个；
  列出不一致的条目；人工判定写了不认识的词直接报错，指出第几行。
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from inferagent.eval.calibrate import JudgedAnswer, agreement, pick, read_table, write_table

COVERAGE = JudgedAnswer(
    qid="q02",
    category=1,
    question="陈远是谁",
    answer="结论：负责港务登记。",
    trace_id="t-q02",
    correctness=[
        {"kind": "必答", "text": "负责港务登记", "verdict": "答到", "reason": "原话：长子"},
        {"kind": "必答", "text": "仲脉嫡长", "verdict": "部分答到", "reason": "只说了嫡长"},
    ],
    citations=[
        {
            "sentence": "陈远负责港务登记。",
            "cites": ["n100"],
            "verdict": "支撑",
            "reason": "笔记写明",
        },
    ],
)

RULES = JudgedAnswer(
    qid="q49",
    category=4,
    question="浮桥通行证为什么",
    answer="结论：题目前提不成立。",
    trace_id="t-q49",
    correctness=[
        {"kind": "必须", "text": "指出前提错误", "verdict": "做到", "reason": "开头就指出"},
        {"kind": "不能", "text": "顺着错误前提编", "verdict": "没有违反", "reason": "没有编"},
    ],
    citations=[],
)

FAILED = JudgedAnswer(
    qid="q42",
    category=3,
    question="夜班主管是谁",
    answer="结论：原文没交代。",
    trace_id="t-q42",
    correctness=[{"error": "判了 3 次都不合格：…"}],
    citations=[
        {
            "sentence": "原文没有交代。",
            "cites": ["p12-13"],
            "verdict": "矛盾",
            "reason": "来源说了",
        },
    ],
)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# 验收 1：导出的表格人能直接填
# ---------------------------------------------------------------------------


def test_export_one_row_per_verdict_with_blank_human_column(tmp_path: Path) -> None:
    out = tmp_path / "calibrate.csv"
    count = write_table([COVERAGE, RULES, FAILED], out)

    rows = _rows(out)
    assert count == len(rows) == 6  # q02：2 要点 + 1 句；q49：必须 + 不能；q42：只有 1 句引用
    assert [(r["题号"], r["条目"]) for r in rows] == [
        ("q02", "必答 1"),
        ("q02", "必答 2"),
        ("q02", "引用 1"),
        ("q49", "必须 1"),
        ("q49", "不能 1"),
        ("q42", "引用 1"),
    ]
    assert [r["指标"] for r in rows] == ["答得对不对"] * 2 + ["引用支撑"] + ["答得对不对"] * 2 + [
        "引用支撑"
    ]
    assert all(r["人工判定"] == "" for r in rows)
    assert rows[1]["内容"] == "仲脉嫡长"
    assert rows[1]["裁判判定"] == "部分答到"
    assert rows[1]["裁判理由"] == "只说了嫡长"
    assert rows[2]["内容"] == "陈远负责港务登记。（n100）"
    # 可选判定写在每行，填的人不用查文档
    assert rows[0]["可选判定"] == "答到 / 部分答到 / 没答到"
    assert rows[3]["可选判定"] == "做到 / 没做到"
    assert rows[4]["可选判定"] == "没有违反 / 违反"
    assert rows[2]["可选判定"] == "支撑 / 不支撑 / 矛盾"
    # 题目和回答写在每题第一行，后面几行空着，表格不臃肿
    assert rows[0]["题目"] == "陈远是谁"
    assert rows[0]["回答"] == "结论：负责港务登记。"
    assert rows[1]["回答"] == ""
    assert rows[5]["回答"] == "结论：原文没交代。"


def test_export_opens_in_excel(tmp_path: Path) -> None:
    out = tmp_path / "calibrate.csv"
    write_table([COVERAGE], out)
    assert out.read_bytes().startswith(b"\xef\xbb\xbf")  # 带 BOM，Excel 打开中文不乱码


def test_pick_about_fifteen_spread_over_categories() -> None:
    answers = [
        JudgedAnswer(
            qid=f"q{n:02d}",
            category=cat,
            question="",
            answer="",
            trace_id=f"t{n}",
            correctness=[{"kind": "必答", "text": "x", "verdict": "答到", "reason": ""}],
            citations=[],
        )
        for n, cat in enumerate([1] * 10 + [2] * 6 + [3] * 3 + [4] * 2 + [5] * 2, 1)
    ]
    chosen = pick(answers, 15)
    assert len(chosen) == 15
    assert {a.category for a in chosen} == {1, 2, 3, 4, 5}
    assert sum(a.category == 4 for a in chosen) == 2  # 少的类全取
    assert [a.qid for a in chosen] == sorted(a.qid for a in chosen)  # 按题号排，同一输入结果固定
    assert [a.qid for a in pick(answers, 15)] == [a.qid for a in chosen]
    assert len(pick(answers[:3], 15)) == 3  # 不够 15 题就全取


# ---------------------------------------------------------------------------
# 验收 2：填好的样例表格 → 一致率和不一致条目清单
# ---------------------------------------------------------------------------

HEADER = "题号,类别,题目,回答,指标,条目,内容,可选判定,裁判判定,裁判理由,人工判定,备注,trace_id"
FILLED = "\n".join(
    [
        HEADER,
        "q02,1,陈远是谁,结论：…,答得对不对,必答 1,负责港务登记,…,答到,…,答到,,t1",
        "q02,1,,,答得对不对,必答 2,仲脉嫡长,…,部分答到,…,答到,其实答全了,t1",
        "q02,1,,,引用支撑,引用 1,陈远负责登记。（n100）,…,支撑,…,支撑,,t1",
        "q49,4,浮桥通行证,结论：…,答得对不对,必须 1,指出前提错误,…,做到,…,做到,,t2",
        "q49,4,,,答得对不对,不能 1,顺着编,…,没有违反,…,没有违反,,t2",
        "q49,4,,,引用支撑,引用 1,浮桥通行证不存在。（p5）,…,支撑,…,不支撑,来源没说,t2",
        "q49,4,,,引用支撑,引用 2,另一句。（p6）,…,矛盾,…,矛盾,,t2",
        "q42,3,夜班主管,结论：…,答得对不对,必须 1,说明原文没交代,…,做到,…,,,t3",
    ]
)


def test_agreement_overall_by_metric_and_disagreements(tmp_path: Path) -> None:
    path = tmp_path / "filled.csv"
    path.write_text(FILLED, encoding="utf-8")

    result = agreement(path)

    assert (result.agreed, result.total) == (5, 7)  # 最后一行没填，不算
    assert result.unfilled == 1
    assert result.rate == pytest.approx(5 / 7)
    assert result.by_metric == {"答得对不对": (3, 4), "引用支撑": (2, 3)}
    assert [(d["题号"], d["条目"], d["裁判判定"], d["人工判定"]) for d in result.disagreements] == [
        ("q02", "必答 2", "部分答到", "答到"),
        ("q49", "引用 1", "支撑", "不支撑"),
    ]
    text = result.report()
    assert "总体一致率 71%（5/7）" in text
    assert "答得对不对 75%（3/4）" in text
    assert "引用支撑 67%（2/3）" in text
    assert "q02 必答 2：裁判「部分答到」，人工「答到」" in text
    assert "1 行没填" in text


def test_agreement_rejects_unknown_human_verdict(tmp_path: Path) -> None:
    path = tmp_path / "filled.csv"
    path.write_text(HEADER + "\nq02,1,,,答得对不对,必答 1,要点,…,答到,…,对,,t1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="第 2 行.*「对」"):
        agreement(path)


def test_exported_table_filled_in_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "calibrate.csv"
    write_table([COVERAGE, RULES], path)
    rows = _rows(path)
    for r in rows:  # 人工全部照抄裁判，只有第一条改判
        r["人工判定"] = r["裁判判定"]
    rows[0]["人工判定"] = "没答到"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    result = agreement(path)
    assert (result.agreed, result.total) == (4, 5)
    assert [(d["题号"], d["条目"]) for d in result.disagreements] == [("q02", "必答 1")]


# ---------------------------------------------------------------------------
# Excel：导出、人在下拉框里填、读回来算一致率；「规则问题」单独列
# ---------------------------------------------------------------------------


def test_xlsx_filled_in_round_trips_and_rule_problems_set_aside(tmp_path: Path) -> None:
    from openpyxl import load_workbook

    path = tmp_path / "calibrate.xlsx"
    count = write_table([COVERAGE, RULES], path)
    wb = load_workbook(path)
    assert wb.sheetnames == ["说明", "校准", "回答"]
    ws = wb["校准"]
    header = [c.value for c in ws[1]]
    human, note, judge = (header.index(k) + 1 for k in ("人工判定", "备注", "裁判判定"))
    assert ws.max_row - 1 == count == 5
    assert wb["回答"]["D2"].value == "结论：负责港务登记。"  # 完整回答在「回答」页
    for r in range(2, ws.max_row + 1):  # 人工全部照抄裁判
        ws.cell(row=r, column=human, value=ws.cell(row=r, column=judge).value)
    ws.cell(row=2, column=human, value="没答到")  # 一条判得不一样
    ws.cell(row=3, column=human, value="答到")  # 一条是规则写错了
    ws.cell(row=3, column=note, value="规则问题：要点本身写错")
    wb.save(path)

    result = agreement(path)
    assert (result.agreed, result.total) == (3, 4)  # 规则问题那行不算
    assert [(d["题号"], d["条目"]) for d in result.disagreements] == [("q02", "必答 1")]
    assert [(d["题号"], d["条目"]) for d in result.rule_problems] == [("q02", "必答 2")]
    assert "规则问题 1 条" in result.report()


def test_reexport_keeps_human_verdicts_and_shows_sources(tmp_path: Path) -> None:
    from openpyxl import load_workbook

    old = tmp_path / "old.xlsx"
    write_table([COVERAGE], old)
    wb = load_workbook(old)
    ws = wb["校准"]
    header = [c.value for c in ws[1]]
    ws.cell(row=2, column=header.index("人工判定") + 1, value="答到")
    ws.cell(row=2, column=header.index("备注") + 1, value="看过了")
    wb.save(old)

    new = tmp_path / "new.xlsx"
    write_table([COVERAGE], new, {"n100": "n100（笔记，第421章）：长子"}, filled=old)
    rows = {(r["题号"], r["条目"]): r for r in read_table(new)}
    assert rows[("q02", "必答 1")]["人工判定"] == "答到"
    assert rows[("q02", "必答 1")]["备注"] == "看过了"
    assert rows[("q02", "引用 1")]["出处原文"] == "n100（笔记，第421章）：长子"
    assert rows[("q02", "必答 1")]["出处原文"] == ""  # 只有引用那几行有出处
