from inferagent.eval.search_yield import score


def _note(i: int) -> dict:
    return {"id": i, "content": "…"}


def test_pairs_parallel_searches_and_classifies() -> None:
    events = [
        {"type": "start"},
        # 一次同时发两个查笔记，found 按顺序跟在后面
        {"type": "search", "tool": "notes", "query": "林衡江 杀人"},
        {"type": "search", "tool": "notes", "query": "宛陵天 原因"},
        {"type": "found", "tool": "notes", "notes": [_note(1)]},
        {"type": "found", "tool": "notes", "notes": [_note(2)]},
        {"type": "search", "tool": "notes", "query": "林衡江 杀人"},  # 搜索词重复
        {"type": "found", "tool": "notes", "notes": [_note(3)]},
        {"type": "search", "tool": "text", "query": "此修"},
        {"type": "found", "tool": "text", "places": []},  # 什么都没搜到
        {"type": "search", "tool": "read", "places": ["第 970 章第 102 段"]},
        {
            "type": "answer",
            "cites": [{"kind": "note", "note": _note(2)}],
            "reasons": [{"note_ids": [], "places": ["第 970 章第 102 段"]}],
        },
    ]
    r = score(events)
    assert r["lookups"] == 5
    assert r["kinds"] == {"没用上": 1, "有效": 2, "重复": 1, "没返回": 1}
    assert r["first_useful"] == 2  # 第二个查笔记拿到的是笔记 2
    assert r["after_first"] == 3
    assert r["by_tool"]["read"] == {"lookups": 1, "useful": 1}


def test_run_without_answer() -> None:
    r = score([{"type": "start"}, {"type": "error", "message": "key 无效"}])
    assert not r["ok"] and "error" in r["reason"]
