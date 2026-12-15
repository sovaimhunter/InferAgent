"""写笔记用的模型：按 NOTES_MODEL 选厂商，并决定用哪种方式固定输出结构。

两家的差别：

- 思考开关：qwen 是 {"enable_thinking": True}；DeepSeek 是 {"thinking": {"type": "enabled"}}
- 提交笔记：模型调用 submit_notes 工具提交，参数就是整份笔记（BlockNotes）。工具定义用严格模式
  （DeepSeek 的严格模式只在 beta 地址 .../beta 上有）。严格模式下 pro 偶尔也会不符合结构，所以
  提交后仍由代码检查，不合格就把错误作为工具结果交回，让模型接着改（见 graph.py 的 check）
- 思考 + 工具调用：DeepSeek 要求每一轮的思考内容（reasoning_content）原样回传，否则可能报 400

工具的参数结构由 LangChain 从 BlockNotes 自动生成，改了 schema.py 就自动跟着变。
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr

from inferagent.notes.schema import BlockNotes
from inferagent.settings import get_settings

MAX_TOKENS = 32000  # 思考很长时，给足输出名额，否则 JSON 会被截断
SUBMIT = "submit_notes"  # 提交笔记的工具名
# 无人值守跑全书时，卡住的请求不能一直等：flash 一次请求平时十几秒，3 分钟没回就放弃重试
REQUEST_TIMEOUT = 180
MAX_RETRIES = 3


class ChatDeepSeekThinking(ChatDeepSeek):
    """在 ChatDeepSeek 的基础上，把每一轮的思考内容原样回传。

    ChatDeepSeek 收到回复时会把思考内容存进 AIMessage.additional_kwargs["reasoning_content"]，
    但下一轮发请求时不会带上。DeepSeek 要求"思考 + 工具调用"的多轮对话必须带上，这里补上这一步。
    """

    def _get_request_payload(self, input_: Any, *, stop: Any = None, **kwargs: Any) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = self._convert_input(input_).to_messages()
        # payload["messages"] 和 messages 一一对应（同一个列表转换出来的）
        for source, sent in zip(messages, payload["messages"], strict=True):
            reasoning = source.additional_kwargs.get("reasoning_content")
            if isinstance(source, AIMessage) and reasoning and sent["role"] == "assistant":
                sent["reasoning_content"] = reasoning
        return payload


def model_name() -> str:
    s = get_settings()
    return s.notes_model or s.openai_default_model


def is_deepseek(model: str | None = None) -> bool:
    """是不是 deepseek 模型（不管走哪家接口）：决定能不能强制它调用提交工具。"""
    return (model or model_name()).startswith("deepseek")


def via_deepseek_api(model: str | None = None) -> bool:
    """走 DeepSeek 官方接口，还是走百炼（OpenAI 兼容）接口。

    model 不填：写笔记/答题的模型，按 settings.notes_provider；
    model 填了（比如判分用的 pro）：按模型名，deepseek 开头走官方。
    """
    if model is not None:
        return is_deepseek(model)
    provider = get_settings().notes_provider
    return provider == "deepseek" or (not provider and is_deepseek())


def chat_model(
    *,
    beta: bool = False,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    thinking: bool | None = None,
) -> BaseChatModel:
    """beta：DeepSeek 官方接口走 beta 地址（严格模式的函数调用只在那里有）；百炼不分。
    model：不填就是写笔记/答题的模型（NOTES_MODEL）；判分时填判分模型。
    api_key：网页问答时用户自己的 DeepSeek key，只用于这一次请求；给了就一定走 DeepSeek 接口。
    base_url：网页问答时用户填的接口地址（DeepSeek 兼容）；只有官方地址才加 /beta。

    百炼上的 deepseek 模型实测（2026-12-08）：思考、多轮工具调用、严格模式 + 强制调用
    提交工具都可以，思考内容不用回传。
    """
    s = get_settings()
    name = model or model_name()
    think = s.notes_thinking if thinking is None else thinking  # 不填就跟写笔记的开关
    if api_key or via_deepseek_api(model):
        url = (base_url or s.deepseek_base_url).rstrip("/")
        official = url == s.deepseek_base_url.rstrip("/")
        return ChatDeepSeekThinking(
            model=name,
            api_key=SecretStr(api_key) if api_key else s.deepseek_api_key,
            base_url=f"{url}/beta" if beta and official else url,
            max_tokens=MAX_TOKENS,
            timeout=REQUEST_TIMEOUT,
            max_retries=MAX_RETRIES,
            extra_body={"thinking": {"type": "enabled" if think else "disabled"}},
        )
    return ChatOpenAI(
        model=name,
        api_key=s.openai_api_key,
        base_url=s.openai_base_url,
        temperature=0,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
        extra_body={"enable_thinking": think},
    )


def submit_tool(
    schema: type[BaseModel] = BlockNotes,
    name: str = SUBMIT,
    description: str = "提交本块的笔记（完整的一份）。提交后会被检查，不合格会返回问题，"
    "改完再完整提交一次。",
) -> dict:
    """提交用的工具定义：参数就是 schema，严格模式。默认是提交笔记（推测也用它，换成推测的结构）。

    这个工具没有函数体，提交的内容由流程的 check 节点检查。
    """
    tool = convert_to_openai_tool(schema, strict=True)
    tool["function"]["name"] = name
    tool["function"]["description"] = description
    return tool


def submitter(
    tool: dict,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    thinking: bool | None = None,
):
    """只给模型一个提交工具。

    deepseek 模型强制它必须调用这个工具（官方接口和百炼都实测过，思考模式下也支持）。
    qwen 思考模式不支持强制调用，
    由 prompt 要求它调用；没调用的话，check 节点会提醒它。
    """
    name = tool["function"]["name"]
    if api_key or is_deepseek(model):
        llm = chat_model(
            beta=True, model=model, api_key=api_key, base_url=base_url, thinking=thinking
        )
        return llm.bind_tools([tool], strict=True, tool_choice=name)
    return chat_model(model=model, thinking=thinking).bind_tools([tool], strict=True)


def writer():
    """写笔记用的模型：只给它 submit_notes 一个工具。"""
    return submitter(submit_tool())
