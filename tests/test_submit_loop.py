"""提交 → 检查 → 不合格交回重提 的测试，不联网：写笔记的模型换成假的，按顺序给出预设的回复。

本块是段落 1–2。用真实的 write、check、after_check 节点，拼成一个只有这三步的小流程。
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from inferagent.notes import graph

GOOD = {
    "summary": [{"text": "陈远说桥梁关闭。", "pids": [1]}],
    "items": [
        {
            "kind": "世界设定",
            "content": "陈远说桥梁关闭",
            "speaker_type": "对话",
            "speaker_name": "陈远",
            "mentions": [],
            "state": None,
            "pids": [1],
        }
    ],
}
NO_ITEMS = {"summary": GOOD["summary"]}  # 漏了 items（flash 第 7 块的真实情况）
OUTSIDE = {**GOOD, "summary": [{"text": "陈远说桥梁关闭。", "pids": [9]}]}  # 引了本块之外的段落


def submit(args: dict, call_id: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": "submit_notes", "args": args, "id": call_id}])


class FakeWriter:
    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.seen: list[list] = []  # 每次调用时模型收到的整段对话

    def invoke(self, messages: list) -> AIMessage:
        self.seen.append(messages)
        return self.replies.pop(0)


def run(monkeypatch, *replies: AIMessage) -> tuple[dict, FakeWriter]:
    fake = FakeWriter(*replies)
    monkeypatch.setattr(graph, "writer", lambda: fake)
    monkeypatch.setattr(graph, "_score", lambda *a: None)
    g = StateGraph(graph.BlockState)
    g.add_node("write", graph.write)
    g.add_node("check", graph.check)
    g.add_node("save", lambda state: {})
    g.add_edge(START, "write")
    g.add_edge("write", "check")
    g.add_conditional_edges("check", graph.after_check, ["write", "save"])
    g.add_edge("save", END)
    state = {
        "block_no": 1,
        "first_pid": 1,
        "last_pid": 2,
        "messages": [SystemMessage("规则"), HumanMessage("原文")],
        "lookups": 0,
        "seen_pids": [],
        "seen_note_ids": [],
        "attempts": 0,
        "notes": {},
        "problems": [],
        "result": {},
    }
    return g.compile().invoke(state), fake


def test_good_first_time(monkeypatch) -> None:
    final, fake = run(monkeypatch, submit(GOOD, "c1"))
    assert final["attempts"] == 1 and final["problems"] == []
    assert final["notes"]["items"][0]["content"] == "陈远说桥梁关闭"


def test_structure_error_goes_back_as_tool_result(monkeypatch) -> None:
    final, fake = run(monkeypatch, submit(NO_ITEMS, "c1"), submit(GOOD, "c2"))
    assert final["attempts"] == 2 and final["problems"] == []
    second = fake.seen[1]  # 第二次提交时，模型看到的对话
    assert second[-2].tool_calls[0]["args"] == NO_ITEMS  # 自己上一次的提交，完整没截断
    result = second[-1]
    assert isinstance(result, ToolMessage) and result.tool_call_id == "c1"
    assert "items" in result.content and "Field required" in result.content


def test_content_problem_goes_back_too(monkeypatch) -> None:
    final, fake = run(monkeypatch, submit(OUTSIDE, "c1"), submit(GOOD, "c2"))
    assert final["problems"] == []
    assert "本块之外的段落 [9]" in fake.seen[1][-1].content


def test_gives_up_after_max_retries_without_stopping(monkeypatch) -> None:
    """一直不合格：提交 1 + MAX_RETRIES 次后不再重试，走去保存（存空笔记、标需要复查），不报错。"""
    replies = [submit(NO_ITEMS, f"c{n}") for n in range(1 + graph.MAX_RETRIES)]
    final, fake = run(monkeypatch, *replies)
    assert final["attempts"] == 1 + graph.MAX_RETRIES
    assert final["notes"] == {} and final["problems"]


def test_keeps_last_valid_notes_when_later_submission_breaks(monkeypatch) -> None:
    """合格结构但有内容问题 → 后面又交了结构不合格的：保存的是那份结构合格的，问题和它对应。"""
    final, _ = run(
        monkeypatch, submit(OUTSIDE, "c1"), submit(NO_ITEMS, "c2"), submit(NO_ITEMS, "c3")
    )
    assert final["notes"]["summary"][0]["pids"] == [9]
    assert any("本块之外" in p for p in final["problems"])


def test_no_tool_call_gets_a_reminder(monkeypatch) -> None:
    final, fake = run(monkeypatch, AIMessage("我觉得笔记如下……"), submit(GOOD, "c2"))
    reminder = fake.seen[1][-1]
    assert isinstance(reminder, HumanMessage) and "submit_notes" in reminder.content
    assert final["problems"] == []


@pytest.mark.parametrize("extra", [1, 2])
def test_every_tool_call_gets_a_result(monkeypatch, extra: int) -> None:
    """一次回复里调用了好几次：每个调用都要有结果，否则 DeepSeek 下一轮会报 400。"""
    calls = [{"name": "submit_notes", "args": NO_ITEMS, "id": f"c{n}"} for n in range(1 + extra)]
    _, fake = run(monkeypatch, AIMessage("", tool_calls=calls), submit(GOOD, "d"))
    answered = [m.tool_call_id for m in fake.seen[1] if isinstance(m, ToolMessage)]
    assert answered == [c["id"] for c in calls]
