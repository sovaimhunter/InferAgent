"""大事件线的纯代码部分：合并重复、按先后排序、找冲突。"""

import pytest

from inferagent.write import chrono, events
from inferagent.write.events import dedupe, order


@pytest.fixture(autouse=True)
def sample_eras(monkeypatch):
    names = ["勘测期", "营建前期", "修建期"]
    monkeypatch.setattr(chrono, "ERAS", [chrono.Era(n, "", "", []) for n in names])
    monkeypatch.setattr(events, "SEQ", {n: i for i, n in enumerate(names)})



def ev(id_, text, chapter, notes, after=()):
    return {
        "id": id_, "text": text, "kind": "大战", "who": ["北岸商会"], "note_ids": list(notes),
        "pids": [], "after": list(after), "after_text": "", "ago": "", "chapter": chapter,
        "source": "情节",
    }  # fmt: skip


def test_dedupe_by_similar_text_and_shared_note():
    raw = [
        ev("a", "两地联手拆除了旧桥", 100, [1]),
        ev("b", "两地联手拆掉了旧桥", 300, [2]),  # 一句话相似
        ev("c", "林舟在堤岸受伤", 50, [3]),
        ev("d", "风暴掀翻了林舟的船", 60, [3]),  # 依据重合
        ev("e", "港口重建", 900, [9], after=["a"]),
    ]
    out = dedupe(raw)
    assert len(out) == 3
    merged = next(e for e in out if "a" in e["ids"])
    assert merged["merged"] == 2 and merged["note_ids"] == [1, 2]
    jianghuai = next(e for e in out if e["text"] == "港口重建")
    assert jianghuai["after"] == [merged["id"]]  # 先后关系改指向合并后的那件


def test_order_by_relation_then_chapter():
    events = [ev("x", "后讲的早事", 500, [1]), ev("y", "先讲的晚事", 100, [2], after=["x"])]
    out, conflicts = order(events)
    assert [e["id"] for e in out] == ["x", "y"]  # 关系优先于章节
    assert conflicts and conflicts[0]["why"].startswith("讲述")  # 差了 400 章，可疑


def test_cycle_is_conflict_and_verdict_resolves():
    events = [ev("x", "甲", 10, [1], after=["y"]), ev("y", "乙", 20, [2], after=["x"])]
    out, conflicts = order(events)
    assert len(out) == 2 and any(c["why"] == "先后关系成环" for c in conflicts)
    out, conflicts = order(events, [{"first": "y", "second": "x", "sure": True, "reason": "原文"}])
    assert [e["id"] for e in out] == ["y", "x"] and not conflicts
    out, _ = order(events, [{"first": "x", "second": "y", "sure": False, "reason": "说法不一"}])
    assert all("说法不一" in e.get("doubt", "") for e in out)


def test_model_groups_merge_and_premerged_counts():
    from inferagent.write.events import candidates

    a = ev("a", "首府失守，青湾政权结束", 10, [1]) | {"who": ["青湾", "北岸港"], "kind": "灭国"}
    b = ev("b", "青湾瓦解，旧城化为废墟", 24, [2]) | {"who": ["青湾", "陈远"], "kind": "灭国"}
    c = ev("c", "林舟回到山谷", 24, [3]) | {"who": ["林舟"], "kind": "大战"}
    assert ["a", "b"] in candidates([a, b, c])  # 章节相近、涉及的人重合、类别相同
    once = dedupe([a, b, c])
    assert len(once) == 3  # 措辞不同，代码认不出
    twice = dedupe(once, [["a", "b"]])  # 模型判定是同一件
    merged = next(e for e in twice if "a" in e["ids"])
    assert len(twice) == 2 and merged["merged"] == 2 and set(merged["ids"]) >= {"a", "b"}


def test_flashback_not_conflict():
    events = [ev("x", "后讲的早事", 500, [1]), ev("y", "先讲的晚事", 100, [2], after=["x"])]
    for e in events:
        e["source"] = "往事"
    _, conflicts = order(events)
    assert not conflicts  # 往事是回忆，讲得晚的事发生得早很正常


def coord(era, years=None, after=()):
    return {"era": era, "years": years, "ago": "", "after": list(after), "note_ids": [1],
            "pids": [], "why": "测试", "doubt": ""}  # fmt: skip


def test_past_events_ordered_by_coordinates():
    """往事按时代框架、同时代按年数（越久越前），没年数的排在同时代后面；正文按章节排在最后。"""

    def p(id_, era, years=None, chapter=500):
        return ev(id_, id_, chapter, [1]) | {"source": "往事", "coord": coord(era, years)}

    events = [
        ev("正文", "林舟错过末班船", 16, [9]),
        p("旧桥拆除", "修建期", 1300),
        p("开港", "营建前期", None, chapter=100),
        p("旧港封闭", "营建前期", 1600),
        p("旧址勘测", "勘测期"),
        p("没坐标", "待定"),
    ]
    out, conflicts = order(events)
    assert [e["id"] for e in out] == ["旧址勘测", "旧港封闭", "开港", "旧桥拆除", "没坐标", "正文"]
    assert not conflicts


def test_coordinate_conflicts_go_to_verify():
    """写明的先后和时代顺序相反、年数和排出的先后反了一百年以上，都交核对；核对结果照办。"""

    def p(id_, era, years=None, after=()):
        e = ev(id_, id_, 500, [1], after=after)
        return e | {"source": "往事", "coord": coord(era, years)}

    events = [p("旧港事", "营建前期", after=["新港事"]), p("新港事", "修建期")]
    _, conflicts = order(events)
    assert {"before": "新港事", "after": "旧港事", "why": "写明的先后和时代框架的顺序相反"} in conflicts
    events = [p("早", "修建期", 1900), p("晚", "营建前期", 1600)]  # 年数说修建期这件更早
    out, conflicts = order(events)
    assert [e["id"] for e in out] == ["晚", "早"]  # 先按时代框架排
    assert any(c["why"] == "书里年数和时代顺序矛盾" for c in conflicts)
    verdict = {"first": "早", "second": "晚", "sure": True, "reason": "原文"}
    out, conflicts = order(events, [verdict])
    assert [e["id"] for e in out] == ["早", "晚"] and not conflicts


def test_check_coord_and_apply():
    from inferagent.write.events import Coord, apply_coord, check_coord

    good = Coord(era="营建前期", years=1600, ago="一千六百多年前", after=["b"], note_ids=[1],
                 why="年表将关港记在约一千六百年前")  # fmt: skip
    assert check_coord(good, {1: "旁白"}, set(), me="a", others={"b"}) == []
    bad = Coord(era="未配置时代", years=5, after=["a", "z"], note_ids=[9], why="")
    problems = check_coord(bad, {1: "旁白"}, set(), me="a", others={"b"})
    assert any("未配置时代" in p for p in problems) and any("ago" in p for p in problems)
    assert any("z" in p for p in problems) and any("why" in p for p in problems)
    e = ev("a", "首次航行失败", 14, [1]) | {"source": "往事"}
    assert apply_coord(e, good.model_dump()) is False and e["after"] == ["b"]
    assert e["ago"] == "一千六百多年前"
    e2 = ev("c", "航道关闭", 15, [2]) | {"source": "往事"}
    assert apply_coord(e2, coord("正文")) is True and e2["source"] == "情节" and e2["recalled"]


def test_recalled_event_merges_into_body():
    from inferagent.write.events import candidates

    body = ev("情节2-E5", "风暴中调查员落水", 120, [1]) | {
        "who": ["陈远", "林舟"], "kind": "陨落"}  # fmt: skip
    told = ev("往事6-E3", "港务人员后来回忆起调查员落水", 720, [2]) | {
        "who": ["陈远", "林舟"], "kind": "陨落",
        "source": "情节", "recalled": True}  # fmt: skip
    assert ["情节2-E5", "往事6-E3"] in candidates([body, told])  # 回忆讲的，不受章节距离限制
    (merged,) = dedupe([body, told], [["情节2-E5", "往事6-E3"]])
    assert merged["chapter"] == 120 and merged["source"] == "情节"


# ---------------------------------------------------------------------------
# 新章增量：存着的线当旧事件
# ---------------------------------------------------------------------------


def past(id_, text, era, notes, old=True):
    e = ev(id_, text, 500, notes) | {"source": "往事", "coord": coord(era), "tier": "主线"}
    return e | {"old": True} if old else e


def test_old_events_never_merge_with_each_other_and_keep_their_coordinates():
    from inferagent.write.events import dedupe

    old_a = past("a", "两地联手拆除了旧桥", "修建期", [1])
    old_b = past("b", "两地联手拆掉了旧桥", "恢复期", [2])  # 和 a 很像，但上次判过不是同一件
    new = ev("n", "两地联手拆除了旧桥", 900, [5, 6, 7]) | {"source": "往事"}  # 依据更多、没坐标
    out = dedupe([old_a, old_b, new])
    assert len(out) == 2
    a = next(e for e in out if "n" in e["ids"])
    assert a["id"] in {"a", "b"} and a.get("old")  # 以旧的为准
    assert a["coord"]["era"] in {"修建期", "恢复期"}  # 坐标沿用旧的，不用重查


def test_save_load_and_new_notes(test_conninfo, tmp_path, monkeypatch):
    import psycopg

    from inferagent.write import events as mod

    monkeypatch.setattr(mod, "BACKUP", tmp_path)
    with psycopg.connect(test_conninfo) as conn:
        conn.execute(
            """
            INSERT INTO paragraphs (pid, chapter, chapter_no, idx, text) VALUES
              (101, '第1章', 1, 1, '旧'), (201, '第2章', 2, 1, '新');
            INSERT INTO blocks (block_no, first_pid, last_pid, chars) VALUES
              (1, 101, 101, 1), (2, 201, 201, 1);
            INSERT INTO block_notes (block_no, summary, status, problems, created_at) VALUES
              (1, '[]', 'ok', '[]', '2000-01-01'), (2, '[]', 'ok', '[]', '2000-01-01');
            INSERT INTO note_items (block_no, ordinal, kind, content, speaker_type, speaker_name,
                                    mentions, pids, state_person, state_attribute, state_value)
            VALUES (1, 1, '往事历史', '旧事', '旁白', NULL, '[]', '{101}', NULL, NULL, NULL),
                   (2, 1, '情节事件', '新事', '旁白', NULL, '[]', '{201}', NULL, NULL, NULL);
            """
        )
        line = [past("a", "勘测期", "勘测期", [1])]
        assert mod.save_line(conn, line, [], 1, "m") is None  # 第一次存，没有旧的要备份
        content, upto, since = mod.load_line(conn)
        assert upto == 1 and "old" not in content["events"][0]  # old 标记不进库
        new = mod._new_ids(conn, upto, since)
        assert len(new["情节"]) == 1 and new["往事"] == []  # 只有第 2 块的是新的
        assert mod.save_line(conn, line, [], 2, "m") is not None  # 覆盖前备份
        assert list(tmp_path.iterdir())
        conn.rollback()


def test_verdict_ids_follow_merges():
    """存着的裁定指向后来被合并掉的编号：换成合并后的那件，找不到的不用（曾因此报 KeyError）。"""
    a = ev("a", "甲", 10, [1]) | {"ids": ["a", "a2"]}
    b = ev("b", "乙", 20, [2])
    verdicts = [
        {"first": "b", "second": "a2", "sure": True, "reason": "原文"},  # a2 已并进 a
        {"first": "gone", "second": "a", "sure": True, "reason": "原文"},  # 找不到的
    ]
    out, _ = order([a, b], verdicts)
    assert [e["id"] for e in out] == ["b", "a"]
