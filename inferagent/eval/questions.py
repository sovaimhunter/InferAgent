"""读问道测评的题目：本机的标准答案草稿（评分标准）+ 候选题表（难度、来源帖、原始类别）。

两份文件都只在本机（含原文句子，不进 git），按题号 用户题号 对应：

- 标准答案草稿 `evals/answers.md`：每题一个 `### qNN 题目` 小节，下面是
  「必答：① …；② …」（第 1、2 类）或「必须 / 不能」（第 3、4、5 类）、「加分不要求」、
  「关键段落：p123（…）、p200–p210」。标题里可能带「改类 → 第 N 类」「建议难度…降为「中」」
  「（黑话：…）」「倾向删 / 建议删」。
- 候选题表 `evals/candidates.md`：按「## 第 N 类」分表，每行是编号、难度、题目原话、帖子链接。

类别：标题里写了「改类 → 第 N 类」（或别的「第 N 类」说法）就用它，否则用候选表里的类别。
标准答案文件里第 2、5 类没有单独的小节，所以不能按它的小节算。
「存疑」「补充」等其他条目不进评分标准。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

ANSWERS_FILE = Path("evals/answers.md")
CANDIDATES_FILE = Path("evals/candidates.md")

_HEADING = re.compile(r"^### (q\d+)\s*(.*)$")
_CIRCLED = re.compile(r"[①②③④⑤⑥⑦⑧⑨⑩]")
_PARENS = re.compile(r"（[^（）]*）|\([^()]*\)")
_PARAGRAPH = re.compile(r"p(\d+)(?:\s*[–—~-]\s*p?(\d+))?")
_RECATEGORISED = re.compile(r"改类\s*→\s*第\s*(\d)\s*类")
_ANY_CATEGORY = re.compile(r"第\s*(\d)\s*类")
_DIFFICULTY = re.compile(r"难度[^「]*「[^」]+」[^「]*「([易中难])」")
_SLANG = re.compile(r"（黑话：([^）]*)）")
_TABLE_ROW = re.compile(r"^\|\s*(q\d+)\s*\|\s*([^|]*?)\s*\|\s*([^|]*?)\s*\|\s*([^|]*?)\s*\|")
_LINK = re.compile(r"\((https?://[^)]+)\)")
_CATEGORY_SECTION = re.compile(r"^## 第\s*(\d)\s*类")


@dataclass
class Question:
    qid: str
    text: str  # 题目原话
    category: int  # 1 书里写明 2 拼几处的道论 3 原文没交代 4 前提错误 5 超范围/主观
    difficulty: str = ""  # 易 / 中 / 难
    required: list[str] = field(default_factory=list)  # 必答要点（第 1、2 类）
    must: list[str] = field(default_factory=list)  # 必须（第 3、4、5 类）
    must_not: list[str] = field(default_factory=list)  # 不能
    bonus: list[str] = field(default_factory=list)  # 加分不要求（不计分）
    key_paragraphs: list[tuple[int, int]] = field(default_factory=list)  # (起, 止) 段落号
    post: str = ""  # 来源帖链接
    slang: str | None = None  # 黑话说明，没有就是 None
    dropped: bool = False  # 文件里建议删：不进数据集


def _points(text: str) -> list[str]:
    """「① 甲；② 乙」→ [甲, 乙]；没有圈号就是一整条。"""
    if not _CIRCLED.search(text):
        return [text.strip()]
    parts = [p.strip().rstrip("；;").strip() for p in _CIRCLED.split(text)]
    return [p for p in parts if p]


def _paragraphs(text: str) -> list[tuple[int, int]]:
    text = _PARENS.sub("", text)  # 括号里是章段说明或引语，不当段落号
    out = []
    for start, end in _PARAGRAPH.findall(text):
        a = int(start)
        b = int(end) if end else a
        out.append((min(a, b), max(a, b)))
    return out


def _candidates(md: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    category = 0
    for line in md.splitlines():
        if m := _CATEGORY_SECTION.match(line):
            category = int(m.group(1))
        elif m := _TABLE_ROW.match(line):
            qid, difficulty, text, post = m.groups()
            link = _LINK.search(post)
            rows[qid] = {
                "category": category,
                "difficulty": difficulty,
                "text": text,
                "post": link.group(1) if link else "",
            }
    return rows


def _heading_text(rest: str) -> str:
    """标题里去掉「 — 改类…」和末尾的括号说明，剩下题目原话（候选表里没有这题时用）。"""
    text = rest.split(" — ")[0].strip()
    while (m := re.search(r"（[^（）]*）$", text)) and m.start() > 0:
        text = text[: m.start()].strip()
    return text


def parse_questions(answers_md: str, candidates_md: str) -> dict[str, Question]:
    table = _candidates(candidates_md)
    out: dict[str, Question] = {}
    current: Question | None = None
    for line in answers_md.splitlines():
        if m := _HEADING.match(line):
            qid, rest = m.groups()
            row = table.get(qid, {})
            note = rest.split(" — ", 1)[1] if " — " in rest else ""
            category = (
                _RECATEGORISED.search(rest)
                or _ANY_CATEGORY.search(note)
                or _ANY_CATEGORY.search(rest)
            )
            difficulty = _DIFFICULTY.search(rest)
            slang = _SLANG.search(rest)
            current = Question(
                qid=qid,
                text=row.get("text") or _heading_text(rest),
                category=int(category.group(1)) if category else row.get("category", 0),
                difficulty=difficulty.group(1) if difficulty else row.get("difficulty", ""),
                post=row.get("post", ""),
                slang=slang.group(1).strip() if slang else None,
                dropped="删" in note,
            )
            out[qid] = current
            continue
        if line.startswith("## "):
            current = None
            continue
        if current is None or not line.startswith("- "):
            continue
        label, _, body = line[2:].partition("：")
        body = body.strip()
        if label == "必答":
            current.required += _points(body)
        elif label == "必须":
            current.must += _points(body)
        elif label == "不能":
            current.must_not += _points(body)
        elif label == "加分不要求":
            current.bonus.append(body)
        elif label == "关键段落":
            current.key_paragraphs += _paragraphs(body)
    return out


def load_questions(
    answers: Path = ANSWERS_FILE, candidates: Path = CANDIDATES_FILE
) -> dict[str, Question]:
    if not answers.exists():
        raise SystemExit(f"找不到标准答案文件 {answers}（只在本机，不在 git 里）")
    cand = candidates.read_text(encoding="utf-8") if candidates.exists() else ""
    return parse_questions(answers.read_text(encoding="utf-8"), cand)
