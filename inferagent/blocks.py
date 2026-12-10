"""切块：不按章节，按字数把全书段落切成一块一块，每块交给模型写一次笔记。

规则：
- 按顺序累加段落字数，累计达到 TARGET_CHARS 就在这一段之后切开，所以一段话不会被切成两半
- 块可以跨章节；出处仍然精确到段落，所以不影响引用
- 最后剩下的尾巴如果不到半块，就并进前一块，避免出现很小的块

用法：
    uv run python -m inferagent.blocks source.txt     看切块结果的统计
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from inferagent.source import Paragraph, check_chapter_numbers, read_paragraphs

TARGET_CHARS = 4000


@dataclass(frozen=True)
class Block:
    no: int  # 块号，从 1 开始
    first_pid: int  # 第一段的全书顺序号
    last_pid: int  # 最后一段的全书顺序号（包含）
    chars: int  # 本块总字数


def make_blocks(
    paragraphs: list[Paragraph], target_chars: int = TARGET_CHARS, first_no: int = 1
) -> list[Block]:
    """first_no：第一块的块号。增量导入时接着已有的最后一块往后编。"""
    # 先只记每块的段落范围，最后再统一编号
    ranges: list[tuple[int, int, int]] = []  # (first_pid, last_pid, chars)
    first: Paragraph | None = None
    chars = 0
    for p in paragraphs:
        if first is None:
            first = p
        chars += len(p.text)
        if chars >= target_chars:
            ranges.append((first.pid, p.pid, chars))
            first, chars = None, 0

    if first is not None:  # 剩下的尾巴
        last_pid = paragraphs[-1].pid
        if ranges and chars < target_chars // 2:
            prev_first, _, prev_chars = ranges.pop()
            ranges.append((prev_first, last_pid, prev_chars + chars))
        else:
            ranges.append((first.pid, last_pid, chars))

    return [Block(no, a, b, c) for no, (a, b, c) in enumerate(ranges, start=first_no)]


def main(argv: list[str]) -> None:
    paragraphs = read_paragraphs(argv[0])
    check_chapter_numbers(paragraphs)
    blocks = make_blocks(paragraphs)
    sizes = sorted(b.chars for b in blocks)
    smallest, middle, largest = sizes[0], sizes[len(sizes) // 2], sizes[-1]
    chapters = {p.chapter for p in paragraphs}
    extras = [c for c in chapters if c.startswith("番外")]
    print(f"段落 {len(paragraphs)}，正文章节 {len(chapters) - len(extras)}，番外 {len(extras)}")
    print(f"块 {len(blocks)}：最小 {smallest} 字，中位 {middle} 字，最大 {largest} 字")


if __name__ == "__main__":
    main(sys.argv[1:])
