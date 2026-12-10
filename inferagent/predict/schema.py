"""一次回答的结构（道论推理：从已有内容推出答案，每条理由带出处）。

模型调用 submit_prediction 提交，参数就是 Prediction（严格模式）。

每个字段的 description 会随结构一起发给模型，所以字段说明就是给模型看的要求。
严格模式要求每个字段都必填；条数、编号范围这类规则不写进结构，由代码检查（check_prediction）。
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

MAX_REASONS = 5

Confidence = Literal["高", "中", "低"]


class Reason(BaseModel):
    point: str = Field(description="一条理由，一两句话：原文写了什么，它怎么推出你的结论")
    pids: list[int] = Field(
        description="这条理由依据的段落号（查阅结果里出现过的）；没有就填空列表"
    )
    note_ids: list[int] = Field(
        description="这条理由依据的笔记编号（查阅结果或专题卡里的「笔记#编号」「#编号」）；没有就填空列表"
    )


class Prediction(BaseModel):
    answer: str = Field(description="结论，直接回答问题，几句话说清")
    reasons: list[Reason] = Field(
        description=f"理由，1 到 {MAX_REASONS} 条，最重要的放前面；每条至少带一个段落号或笔记编号"
    )
    confidence: Confidence = Field(
        description="把握：高=原文明确写了；中=要把几处说法拼起来推，推理链可靠；低=证据不全，主要靠推测"
    )
    gaps: str = Field(description="还缺什么证据、哪一步是推测的；原文写得很清楚就填「无」")


def check_prediction(
    p: Prediction, cutoff_pid: int, seen_pids: list[int], seen_note_ids: list[int]
) -> list[str]:
    """内容规则：理由条数；每条有依据；依据编号在截断以前，而且这次确实看到过。"""
    problems: list[str] = []
    if not p.answer.strip():
        problems.append("answer 是空的")
    if not 1 <= len(p.reasons) <= MAX_REASONS:
        problems.append(f"理由要 1 到 {MAX_REASONS} 条，现在是 {len(p.reasons)} 条")
    seen_p, seen_n = set(seen_pids), set(seen_note_ids)
    for i, r in enumerate(p.reasons, 1):
        if not (r.pids or r.note_ids):
            problems.append(f"理由第 {i} 条没有依据编号")
        late = [x for x in r.pids if x >= cutoff_pid]
        if late:
            problems.append(f"理由第 {i} 条的段落 {late} 在截断章以后，不能用")
        unseen = [x for x in r.pids if x < cutoff_pid and x not in seen_p]
        if unseen:
            problems.append(
                f"理由第 {i} 条的段落 {unseen} 这次没有查到过，只能填查阅结果里出现的段落号"
            )
        unseen_n = [x for x in r.note_ids if x not in seen_n]
        if unseen_n:
            problems.append(
                f"理由第 {i} 条的笔记 {unseen_n} 这次没有看到过，只能填查阅结果或专题卡里的编号"
            )
    return problems


QUOTE_LIMIT = 12  # 引号里超过这么多字，就算照抄原文
_QUOTED = re.compile(r"「([^」]*)」|“([^”]*)”|\"([^\"]*)\"|『([^』]*)』")


def long_quotes(p: Prediction) -> list[str]:
    """网页问答的回答要公开展示，原文有版权：不能照抄原文句子。专名很短，不受影响。"""
    texts = [p.answer, p.gaps, *(r.point for r in p.reasons)]
    found = [
        q
        for t in texts
        for m in _QUOTED.finditer(t)
        if len(q := next(g for g in m.groups() if g is not None)) > QUOTE_LIMIT
    ]
    if not found:
        return []
    return [
        f"回答里直接引用了原文（{len(found)} 处，例如「{found[0][:20]}…」）：回答会公开展示，"
        f"原文有版权，请用自己的话转述，引号里不要超过 {QUOTE_LIMIT} 个字；"
        "人名、功法名这类专名可以照写"
    ]


# 网页问答的结论里要带出处标记：[n3195] 是笔记，[p759] 是原文段落，几个一起写成 [n3195, p759]。
# 页面把标记换成角标，读者能看到每句话靠的是哪条笔记。
# 只在网页问答里要求（测试集和评估照旧交纯文字）。
MARK = re.compile(r"\[\s*([np]\d+(?:\s*[,，、]\s*[np]\d+)*)\s*\]")
_ID = re.compile(r"([np])(\d+)")


def marks(text: str) -> list[tuple[str, int]]:
    """结论里出现的全部标记，按出现顺序：[("n", 3195), ("p", 759), ...]"""
    return [(k, int(x)) for m in MARK.finditer(text) for k, x in _ID.findall(m.group(1))]


def check_marks(
    p: Prediction, cutoff_pid: int, seen_pids: list[int], seen_note_ids: list[int]
) -> list[str]:
    """结论里至少有一个标记；标记里的编号必须是这次查到过的、截断章以前的。"""
    found = marks(p.answer)
    if not found:
        return [
            "结论（answer）里没有出处标记：每说一件事，就在那句话后面写上依据，"
            "笔记写 [n编号]，原文段落写 [p段落号]，几个一起写成 [n3195, p759]"
        ]
    seen_p, seen_n = set(seen_pids), set(seen_note_ids)
    bad = [
        f"{k}{x}"
        for k, x in found
        if (x not in seen_n if k == "n" else x not in seen_p or x >= cutoff_pid)
    ]
    if bad:
        return [
            f"结论里的标记 {sorted(set(bad))} 不是这次查到过的编号，只能用查阅结果或专题卡里出现的"
        ]
    return []
