"""一块笔记的结构。

笔记 = 概述（把这一块压缩成几句话）+ 关键事实（筛选出以后会用到的事实，一条一句话）。
筛选标准：以后讲道论、做角色卡、回答读者提问时会不会用到它。景色、寒暄、动作细节不记。

模型写笔记时必须按这个结构输出（json_schema 严格模式，由接口保证格式）。
每个字段的 description 会随结构一起发给模型，所以字段说明就是给模型看的写作要求。
严格模式要求每个字段都必填：可以为空的字段用 `X | None`，并且不设默认值。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Kind = Literal[
    "人物变化", "人物档案", "道论说法", "往事历史", "法宝功法", "重要地点", "情节事件", "世界设定"
]
SpeakerType = Literal["旁白", "对话", "心理"]
Attribute = Literal["修为", "身份称号", "生死", "所在势力"]


class Mention(BaseModel):
    surface: str = Field(
        description="原文里需要判断才知道是谁的称呼，例如「馆长」「旧店主」；本名不用记"
    )
    identity: str | None = Field(
        description="判断出的具体人物（用本名）；判断不了就填 null，不要猜"
    )
    basis_pids: list[int] = Field(
        description="判断依据的段落号：本块的段落号，或前文材料、查阅结果里出现过的段落号；"
        "identity 为 null 时填空列表"
    )
    basis_note_ids: list[int] = Field(
        description="判断依据的笔记编号（查阅结果里的「笔记#编号」）；没有就填空列表"
    )


class StateChange(BaseModel):
    """某人某项状态在这里有了新的值。以后查"读到第 X 章时这个人是什么样"，就取 X 之前同一人、
    同一属性的最后一条；没写到的属性沿用上一条。"""

    person: str = Field(description="谁（用本名；本块判断不了本名就用原文称呼）")
    attribute: Attribute = Field(description="哪一项状态")
    value: str = Field(description="新的值，简短，例如「等级 3」「馆长」「去世」")


class NoteItem(BaseModel):
    kind: Kind = Field(
        description="条目类型：人物变化（突破、受伤、陨落、得失、身份变化）；"
        "人物档案（亲属关系、出身、家境；外貌衣着不记）；道论说法（只讲修行体系本身怎么运作：境界与突破、"
        "传承、能力机制、规则与限制）；往事历史（回忆或讲述的过去、古代的事）；"
        "法宝功法（来历、作用、谁持有）；重要地点（地点本身的设定）；"
        "情节事件（推动剧情但不改变人物状态的事：拜访、密谋、决定、冲突）；"
        "世界设定（修行体系以外的设定：势力、地理、风俗、凡人武艺、巫术、传闻）"
    )
    content: str = Field(
        description="一句话，大约 40 字以内，只写本块原文写了的东西，不推断、不补充别处查到的事实"
    )
    speaker_type: SpeakerType = Field(
        description="谁说的：旁白=作者叙述；对话=某人说出口；心理=某人心里想。"
        "道论、往事常出自人物之口，人物可能说错或说谎，所以要分清"
    )
    speaker_name: str | None = Field(
        description="对话或心理时，说话或思考的人（原文称呼）；旁白时填 null"
    )
    mentions: list[Mention] = Field(
        description="只记需要判断才知道是谁的称呼；名字本身就很明确的不用记；没有就填空列表"
    )
    state: StateChange | None = Field(
        description="这一条让某人的四项状态之一有了新值时填写；"
        "往事历史类一律填 null（回忆里的旧状态不是现在的状态）；其他情况填 null"
    )
    pids: list[int] = Field(description="依据的段落号，必须是本块原文里的段落号，至少一个")


class SummarySentence(BaseModel):
    text: str = Field(description="概述的一句话")
    pids: list[int] = Field(description="这句话依据的本块段落号，至少一个")


class BlockNotes(BaseModel):
    summary: list[SummarySentence] = Field(description="本块概述，3 到 5 句，按情节顺序")
    items: list[NoteItem] = Field(
        description="本块的关键事实，按原文顺序，一般 10 到 20 条；只记以后会用到的，不要逐段复述"
    )
