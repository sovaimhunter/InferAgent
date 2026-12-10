"""读取原文：把 txt 解析成全书顺序排列的段落。

原文格式（已清理过，只剩正文和番外）：
- 标题行：不以全角空格开头的非空行。正文章节写成"第X章 小标题"（小标题可以没有），番外保留原标题
- 正文段落：以两个全角空格"　　"开头的行
- 空行没有意义

切块时不看标题；标题只用来给每个段落记下出处，例如"第3章第2段"。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

PARAGRAPH_INDENT = "　　"
CHAPTER_TITLE = re.compile(r"^第([零一二三四五六七八九十百千两]+)章(?:\s+(.+))?$")


@dataclass(frozen=True)
class Paragraph:
    pid: int  # 全书顺序号，从 1 开始；工具"只查当前块之前"就是比较它
    chapter: str  # 出处标签，例如 "第3章"、"番外·附录"
    chapter_no: int | None  # 正文章节号；番外为 None
    index: int  # 本章第几段，从 1 开始
    text: str  # 去掉段首缩进后的原文
    subtitle: str = ""  # 章节小标题，缺省为空


# ---------------------------------------------------------------------------
# 中文数字
# ---------------------------------------------------------------------------

_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
           "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}  # fmt: skip
_UNITS = {"十": 10, "百": 100, "千": 1000}


def parse_chinese_number(text: str) -> int:
    """把中文数字转成整数，例如 "二百一十三" → 213。

    "十二"里的"十"前面没有数字，按 1 处理。
    """
    total = 0
    digit = 0
    for char in text:
        if char in _DIGITS:
            digit = _DIGITS[char]
        elif char in _UNITS:
            total += (digit or 1) * _UNITS[char]
            digit = 0
        else:
            raise ValueError(f"无法解析的中文数字：{text!r}")
    return total + digit


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------


def parse_paragraphs(text: str) -> list[Paragraph]:
    paragraphs: list[Paragraph] = []
    chapter: str | None = None
    chapter_no: int | None = None
    subtitle = ""
    index = 0

    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue

        if not line.startswith(PARAGRAPH_INDENT):
            title = line.strip()
            match = CHAPTER_TITLE.match(title)
            if match:
                chapter_no = parse_chinese_number(match.group(1))
                chapter = f"第{chapter_no}章"
                subtitle = match.group(2) or ""
            else:
                chapter_no = None
                chapter = f"番外·{title}"
                subtitle = ""
            index = 0
            continue

        if chapter is None:
            raise ValueError(f"第 {line_no} 行：正文段落出现在任何标题之前")
        index += 1
        paragraphs.append(
            Paragraph(
                pid=len(paragraphs) + 1,
                chapter=chapter,
                chapter_no=chapter_no,
                index=index,
                text=line.strip(),
                subtitle=subtitle,
            )
        )
    return paragraphs


def read_paragraphs(path: str | Path) -> list[Paragraph]:
    return parse_paragraphs(Path(path).read_text(encoding="utf-8"))


def check_chapter_numbers(paragraphs: list[Paragraph]) -> None:
    """正文章节号必须从 1 开始连续递增，不能有缺漏或重复；否则说明原文或解析出了问题。"""
    # 每章的第 1 段代表一个章节标题；同一章出现两次也会被查出来
    numbers = [p.chapter_no for p in paragraphs if p.index == 1 and p.chapter_no is not None]
    expected = list(range(1, len(numbers) + 1))
    if numbers != expected:
        bad = next(i for i, (a, b) in enumerate(zip(numbers, expected, strict=True)) if a != b)
        raise ValueError(f"章节号不连续：第 {bad + 1} 个正文章节标的是第 {numbers[bad]} 章")
