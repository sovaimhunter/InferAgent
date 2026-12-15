"""把题目分进调试组（约 1/3）和测试组（约 2/3）：调问道只看调试组，测试组留着验收，免得背题。

规则（只看题号、类别、难度，和题目原话、评分标准无关）：

- 按题号从小到大逐题决定，每题只看排在它前面的题，所以新增的题（题号更大）不改变旧题分组。
- 分层：同一「类别×难度」里的第 k 道题（按题号数），(k + 偏移) 能被 3 整除就进调试组。
  偏移由固定种子和「类别×难度」算出（0–2），换种子才会变。
- 保底：某一类前面已有题、且全在同一组时，这题进另一组，保证题数 ≥ 2 的类两组都有。

建议删的题也要一起传进来（只是不进数据集）：它占着自己的位置，删掉它不会让别的题换组。
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable

from inferagent.eval.questions import Question

DEBUG = "调试"
TEST = "测试"
SEED = "inferagent-evaluation"


def _number(qid: str) -> tuple[int, str]:
    digits = "".join(ch for ch in qid if ch.isdigit())
    return (int(digits) if digits else 0, qid)


def _offset(seed: str, category: int, difficulty: str) -> int:
    digest = hashlib.sha256(f"{seed}/{category}/{difficulty}".encode()).digest()
    return digest[0] % 3


def assign_groups(questions: Iterable[Question], seed: str = SEED) -> dict[str, str]:
    """题号 → 调试 / 测试。"""
    out: dict[str, str] = {}
    in_stratum: dict[tuple[int, str], int] = defaultdict(int)
    in_category: dict[int, set[str]] = defaultdict(set)
    seen_in_category: dict[int, int] = defaultdict(int)
    for q in sorted(questions, key=lambda q: _number(q.qid)):
        stratum = (q.category, q.difficulty)
        k = in_stratum[stratum]
        in_stratum[stratum] += 1
        group = DEBUG if (k + _offset(seed, *stratum)) % 3 == 0 else TEST
        before = in_category[q.category]
        if seen_in_category[q.category] >= 1 and len(before) == 1:
            group = TEST if DEBUG in before else DEBUG
        seen_in_category[q.category] += 1
        before.add(group)
        out[q.qid] = group
    return out
