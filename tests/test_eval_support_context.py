"""引用支撑的裁判看得到引文前后的上下文（issue #11）：代词、说话人在相邻段落时不会误判。"""

from inferagent.eval.score import Claim
from inferagent.eval.support import render_claims, source_text

PARAS = {
    8: "前前段",
    9: "某甲掐诀施法。",
    10: "令牌飞入她手中。",
    11: "某甲却不欢喜。",
    12: "后后段",
    13: "再后一段",
}


def test_cited_paragraph_comes_with_two_paragraphs_either_side() -> None:
    text = source_text({"kind": "text", "key": "p10", "place": "第1章"}, PARAS)
    assert text.splitlines() == [
        "原文（第1章）：",
        "〔上下文〕前前段",
        "〔上下文〕某甲掐诀施法。",
        "〔引文〕令牌飞入她手中。",
        "〔上下文〕某甲却不欢喜。",
        "〔上下文〕后后段",
    ]


def test_range_cite_marks_every_cited_paragraph_and_skips_missing_context() -> None:
    # 9-10 都是引文；8 之前没有段落（换章了没取到），不硬凑
    text = source_text({"kind": "text", "key": "p9-10", "place": "第1章"}, PARAS)
    lines = text.splitlines()[1:]
    assert lines[:1] == ["〔上下文〕前前段"]
    assert "〔引文〕某甲掐诀施法。" in lines and "〔引文〕令牌飞入她手中。" in lines
    assert lines[-1] == "〔上下文〕后后段"


def test_note_sources_unchanged() -> None:
    claim = Claim(
        sentence="某甲是长子。",
        cites=[{"kind": "note", "note": {"chapter": 3, "content": "某甲是长子"}}],
    )
    assert "笔记（第 3 章）：某甲是长子" in render_claims([claim], {})
