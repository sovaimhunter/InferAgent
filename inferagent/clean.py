"""Normalize Chinese chapter headings and remove front matter and author notes."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from inferagent.settings import get_settings

PARAGRAPH_INDENT = "　　"

# 番外名单：原件里的标题 → 清理后的标题
EXTRAS: dict[str, str] = {}

_NUMBER = "零一二三四五六七八九十百千两白"
# 章节标题：第X章 小标题。"第"和"章"至少要有一个（作者漏写过其中一个），
# 数字后面必须紧跟"章"或空白，避免把"一些话"这种附言标题认成第一章
_RAW_CHAPTER = re.compile(rf"^(第)?([{_NUMBER}]+)(章|(?=\s))\s*(.*)$")
# 小标题后面可以保留的括号：分篇编号，例如（上）（下）（2）
_PART = re.compile(r"^[上中下一二三四五六七八九十0-9]+$")
_BRACKET = re.compile(r"\s*[（(]([^（）()]*)[）)]")
# 章末作者的话从这一行开始
_AUTHOR_NOTE = re.compile(r"^(ps|PS|Ps)|^——作者的话")
_DASHES = re.compile(r"^—{2,}$")
_THANKS = re.compile(r"^(感谢|谢谢|求月票|求票|祝大家)")


@dataclass
class CleanReport:
    head_lines: int = 0  # 第一章之前丢掉的行数
    chapters: int = 0
    extras: list[str] = field(default_factory=list)
    skipped_notes: list[str] = field(default_factory=list)  # 当作附言整篇跳过的标题
    cut_tails: list[str] = field(default_factory=list)  # 去掉了章末作者的话的章节
    fixed_titles: list[tuple[str, str]] = field(default_factory=list)  # 写法不规范、改过的标题

    def text(self) -> str:
        lines = [
            f"丢掉书头 {self.head_lines} 行（第一章之前）",
            f"正文 {self.chapters} 章，番外 {len(self.extras)} 篇：{'、'.join(self.extras)}",
            f"跳过附言 {len(self.skipped_notes)} 篇：{'、'.join(self.skipped_notes)}",
            f"去掉章末作者的话 {len(self.cut_tails)} 处：{'、'.join(self.cut_tails)}",
            f"改正章节标题 {len(self.fixed_titles)} 个：",
        ]
        lines += [f"  {raw} → {fixed}" for raw, fixed in self.fixed_titles]
        return "\n".join(lines)


def clean_subtitle(subtitle: str) -> str:
    """去掉小标题后面的加更标记，保留分篇编号。"""
    tail = re.search(r"\s+(?=.*(加更|盟|打赏|求票))", subtitle)
    if tail is not None:
        subtitle = subtitle[: tail.start()]
    opening = re.search(r"[（(]", subtitle)  # 从第一个左括号切开（括号可能嵌套）
    if opening is None:
        return subtitle.strip()
    kept = subtitle[: opening.start()].strip()
    rest = subtitle[opening.start() :]
    while match := _BRACKET.match(rest):
        if not _PART.match(match.group(1).strip()):
            break
        kept += f"（{match.group(1).strip()}）"
        rest = rest[match.end() :]
    return kept


def chapter_title(line: str) -> str | None:
    """原件里的一行如果是章节标题，返回规范写法"第X章 小标题"；不是就返回 None。"""
    match = _RAW_CHAPTER.match(line.strip())
    if match is None or not (match.group(1) or match.group(3) == "章"):
        return None
    number = match.group(2).replace("白", "百")
    subtitle = clean_subtitle(match.group(4))
    return f"第{number}章 {subtitle}" if subtitle else f"第{number}章"


def _note_starts(lines: list[str], i: int) -> bool:
    """第 i 行是不是章末作者的话的开头：ps 之类的标记，或者紧挨着这种标记的横线。"""
    text = lines[i].strip()
    if _AUTHOR_NOTE.match(text):
        return True
    if _DASHES.match(text):
        following = next((x.strip() for x in lines[i + 1 :] if x.strip()), "")
        return bool(_AUTHOR_NOTE.match(following) or _THANKS.match(following))
    return False


def clean_text(raw: str) -> tuple[str, CleanReport]:
    report = CleanReport()
    out: list[str] = []
    # 当前这一节怎么处理：
    #   head：第一章之前的书头，全部丢掉
    #   keep：正文章节或番外，保留
    #   tail：章末作者的话，丢掉（空白行保留，和手工清理的结果一致）
    #   note：附言，整篇丢掉
    mode = "head"
    title = ""

    lines = raw.splitlines()
    for i, line in enumerate(lines):
        is_title = bool(line.strip()) and not line.startswith(PARAGRAPH_INDENT)

        if mode == "head":
            chapter = chapter_title(line) if is_title else None
            if chapter is None or not chapter.startswith("第一章"):
                report.head_lines += 1
                continue

        if is_title:
            text = line.strip()
            chapter = chapter_title(text)
            if chapter is not None:
                report.chapters += 1
                bare = re.sub(r"\s+", " ", text)
                if not re.match(rf"^第[{_NUMBER}]+章", bare) or "白" in bare.split("章")[0]:
                    report.fixed_titles.append((text, chapter))
                title = chapter
            elif text in EXTRAS:
                title = EXTRAS[text]
                report.extras.append(title)
            else:
                report.skipped_notes.append(text)
                mode = "note"
                continue
            out.append(title)
            mode = "keep"
            continue

        if mode == "keep" and _note_starts(lines, i):
            report.cut_tails.append(title.split(" ")[0])
            mode = "tail"  # 从这一行起到下一个标题都丢掉
        if mode == "keep" or (mode == "tail" and not line.strip()):
            out.append(line)

    return "\n".join(out) + "\n", report


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else get_settings().raw_novel_path
    target = get_settings().novel_path
    text, report = clean_text(source.read_text(encoding="utf-8"))
    target.write_text(text, encoding="utf-8")
    print(f"{source} → {target}")
    print(report.text())


if __name__ == "__main__":
    main()
