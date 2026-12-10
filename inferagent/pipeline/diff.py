"""和已导入的原文对比：找出新文件末尾多出来的段落，以及前面已导入部分的改动。

段落号 pid 是全书顺序号，笔记、块、向量都靠它定位，所以只能在末尾追加。前面的改动分三级：

- 0 级：只差空白、全角半角符号 → 比较前统一去掉（normalize），当作没变
- 1 级：段落里的字改了，但每一章的段数没变 → 段落号不动，记下改了哪几段（edited），
  之后原地更新原文、重建这几段的向量
- 2 级：某一章的段数变了，或者章节顺序变了（插入、删除了段落，中间多了一篇番外）→
  后面的段落号会全部错位，不能自动处理，记下是哪一章（shifted），流水线停下报告

最后一章特殊：作者可能把一章分两次发，所以最后一章后面多出来的段落也算新段落。
小标题不参与比较，单独记下哪些章的小标题变了（retitled）。
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from itertools import groupby

from inferagent.source import Paragraph


@dataclass(frozen=True)
class Stored:
    """数据库里已导入的一段。"""

    pid: int
    chapter: str
    text: str
    subtitle: str = ""


@dataclass
class SourceDiff:
    new: list[Paragraph] = field(default_factory=list)  # 末尾新增的段落
    edited: list[tuple[int, str, str]] = field(default_factory=list)  # 1 级：(pid, 原文, 新文)
    shifted: list[str] = field(default_factory=list)  # 2 级：哪一章段数或顺序变了
    retitled: list[tuple[str, str, str]] = field(default_factory=list)  # (章, 原小标题, 新小标题)

    @property
    def level(self) -> int:
        """最严重的改动级别：2 要停下，1 原地更新，0 没有改动（只有新增或什么都没变）。"""
        return 2 if self.shifted else 1 if self.edited else 0

    def text(self) -> str:
        lines = [f"新增 {len(self.new)} 段"]
        if self.new:
            lines[0] += f"（{self.new[0].chapter} 到 {self.new[-1].chapter}）"
        if self.retitled:
            lines.append(f"小标题变了 {len(self.retitled)} 章")
        if self.edited:
            lines.append(f"段落里改了字 {len(self.edited)} 段（段落号不变，原地更新）：")
            lines += [f"  段落 {pid}：{old[:30]} → {new[:30]}" for pid, old, new in self.edited]
        if self.shifted:
            lines.append(f"段数或顺序变了 {len(self.shifted)} 处（段落号会错位，需要人处理）：")
            lines += [f"  {s}" for s in self.shifted]
        return "\n".join(lines)


def normalize(text: str) -> str:
    """比较用：全角半角统一（NFKC），去掉所有空白。"""
    return "".join(unicodedata.normalize("NFKC", text).split())


def _chapters(items, key):
    return [(chapter, list(group)) for chapter, group in groupby(items, key=key)]


def diff_source(old: list[Stored], new: list[Paragraph]) -> SourceDiff:
    """old：数据库里已导入的段落（按 pid 排好）；new：新文件解析出的全书段落。"""
    diff = SourceDiff()
    old_chapters = _chapters(old, key=lambda p: p.chapter)
    new_chapters = _chapters(new, key=lambda p: p.chapter)

    if len(new_chapters) < len(old_chapters):
        diff.shifted.append(f"章节变少了：原来 {len(old_chapters)} 章，现在 {len(new_chapters)} 章")
        return diff

    last = len(old_chapters) - 1
    for i, ((old_name, old_rows), (new_name, new_rows)) in enumerate(
        zip(old_chapters, new_chapters, strict=False)
    ):
        if old_name != new_name:
            diff.shifted.append(f"第 {i + 1} 个章节原来是「{old_name}」，现在是「{new_name}」")
            continue
        if old_rows[0].subtitle != new_rows[0].subtitle:
            diff.retitled.append((old_name, old_rows[0].subtitle, new_rows[0].subtitle))
        grew_at_end = i == last and len(new_rows) > len(old_rows)
        if len(new_rows) != len(old_rows) and not grew_at_end:
            diff.shifted.append(f"{old_name}：原来 {len(old_rows)} 段，现在 {len(new_rows)} 段")
            continue
        for o, n in zip(old_rows, new_rows, strict=False):
            if normalize(o.text) != normalize(n.text):
                diff.edited.append((o.pid, o.text, n.text))

    if not diff.shifted:
        diff.new = new[len(old) :]  # 前面每章段数都对得上，所以末尾多出来的就是新段落
    return diff
