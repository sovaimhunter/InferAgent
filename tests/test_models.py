"""模型适配的测试，不联网。"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from inferagent.notes.models import ChatDeepSeekThinking, submit_tool


def test_deepseek_sends_reasoning_back() -> None:
    """思考 + 工具调用的多轮对话里，上一轮的思考内容必须原样回传，否则 DeepSeek 可能报 400。"""
    model = ChatDeepSeekThinking(model="deepseek-flash", api_key="test")  # type: ignore[arg-type]
    history = [
        HumanMessage("谁负责登记？"),
        AIMessage(
            "",
            additional_kwargs={"reasoning_content": "先查一下前文笔记"},
            tool_calls=[{"name": "search_notes", "args": {"query": "馆长"}, "id": "call_1"}],
        ),
        ToolMessage("[笔记#1] 馆长负责登记", tool_call_id="call_1"),
    ]
    sent = model._get_request_payload(history)["messages"]
    assert sent[1]["role"] == "assistant"
    assert sent[1]["reasoning_content"] == "先查一下前文笔记"
    assert "reasoning_content" not in sent[0] and "reasoning_content" not in sent[2]


def test_submit_tool_is_strict_block_notes() -> None:
    """提交工具：名字固定、严格模式、参数就是 BlockNotes 的全部字段。"""
    tool = submit_tool()["function"]
    assert tool["name"] == "submit_notes" and tool["strict"] is True
    assert tool["parameters"]["required"] == ["summary", "items"]
    assert tool["parameters"]["additionalProperties"] is False
