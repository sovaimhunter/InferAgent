"""把原文切成互相重叠的小窗口，给向量检索用。

为什么要重叠：任何一句话至少会完整地出现在某一个窗口里，所以切在哪里都无所谓，
不需要判断"切得对不对"。

规则：
- 从当前段开始往后累加，字数达到 size 就组成一个窗口（在段落边界，不拆开一段话）
- 下一个窗口的起点往后挪至少 step 字，但一定落在当前窗口里面，保证相邻窗口有重叠
- 一段话就超过 size 时，这段话单独成为一个窗口
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

WINDOW_SIZE = 300
WINDOW_STEP = 150


@dataclass(frozen=True)
class Window:
    first_pid: int  # 第一段的全书顺序号
    last_pid: int  # 最后一段（包含）
    text: str  # 各段原文用换行连接


def make_windows(
    paragraphs: Sequence[tuple[int, str]], size: int = WINDOW_SIZE, step: int = WINDOW_STEP
) -> list[Window]:
    """paragraphs：按顺序排好的 (pid, 原文)。"""
    windows: list[Window] = []
    n = len(paragraphs)
    start = 0
    while start < n:
        # 往后累加，直到字数够 size 或到结尾；窗口是 [start, end)
        end, chars = start, 0
        while end < n and chars < size:
            chars += len(paragraphs[end][1])
            end += 1
        part = paragraphs[start:end]
        windows.append(Window(part[0][0], part[-1][0], "\n".join(text for _, text in part)))
        if end >= n:
            break

        # 下一个起点：往后挪至少 step 字，但不超过本窗口的最后一段，保证有重叠
        nxt, moved = start, 0
        while nxt < end - 1 and moved < step:
            moved += len(paragraphs[nxt][1])
            nxt += 1
        start = max(nxt, start + 1)
    return windows
