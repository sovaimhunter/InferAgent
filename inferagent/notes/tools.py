"""写笔记时模型可以调用的三个查阅工具：查笔记、搜原文、读原文。

两层检索：先查笔记（Milvus 混合检索：按意思 + 按字面），笔记里带着依据的段落号；
模型看了笔记还想核对原文，再用"读原文"按段落号去读。查笔记时不附带原文——多数时候看笔记就够了
（比如"馆长"指谁，笔记里写着），附带原文多半是白白多花 token。

不暴露后文：Milvus 查询都带过滤条件 last_pid < before_pid，读原文也只能读这之前的段落，
写在代码里，模型无论怎么调用都查不到后文。写笔记时 before_pid = 当前块第一段；
推测时 = 截断章之后的第一段（见 inferagent/predict/tools.py，复用这里的查询函数）。

结构：上半部分是普通的查询函数（接收数据库连接、Milvus 连接和集合名，方便测试）；
下半部分把它们包成模型可以调用的工具，当前块的位置由流程状态注入，模型看不到也改不了。

每次查询返回两样东西：给模型看的文字，和一份编号清单（这次返回了哪些段落号、笔记编号）。
编号清单不给模型看，由流程收进状态里；模型写依据时只能填编号，代码核对这些编号是不是真的看到过。
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Annotated, Literal

import psycopg
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from pymilvus import MilvusClient

from inferagent.db import connect
from inferagent.settings import get_settings
from inferagent.vectors import client, collection_name, search
from inferagent.windows import WINDOW_SIZE

MAX_NOTES = 5  # 查笔记一次最多返回几条
MAX_WINDOWS = 5  # 搜原文一次最多返回几个窗口
# 相关度门槛（见 vectors.search）：命中关键词的保留，没命中的要相似度达到门槛。
# 按向量模型 bge-m3 实测（门槛和模型绑定，换模型要重测）：
# - 原文窗口：笔记当问题、前 30 块原文；0.70 保留 99% 的相关结果、挡掉 77% 的不相关结果
# - 笔记：概述句当问题、前 3 块笔记；0.65 保留 97% 的相关结果、挡掉 45% 的不相关结果
#   （偏宽：早期宁可多给几条，也不让模型凭空判断）
WINDOW_MIN_SIMILARITY = 0.70
NOTE_MIN_SIMILARITY = 0.65
# 门槛之上一条都没有时，兜底返回最接近的几条（标明"相关度低"），不让模型在早期凭空判断
FALLBACK = 4
MAX_SHOWN_PARAGRAPHS = 3  # 搜原文时，每个窗口最多展示几段（只展示命中关键词的段落）
MAX_READ = 10  # 读原文一次最多读几段

# 查阅的原因：不影响检索，只是让 Langfuse 上能按原因统计（人物卡有没有起作用）
Why = Literal["称呼", "背景", "说法"]

LOW_CONFIDENCE = "（没有找到明确相关的，下面是最接近的几条，相关度低，请自己判断是否真的相关）"


@dataclass
class Lookup:
    text: str  # 给模型看的文字
    pids: list[int] = field(default_factory=list)  # 这次返回了哪些段落
    note_ids: list[int] = field(default_factory=list)  # 这次返回了哪些笔记


def basis_text(mention: dict) -> str:
    """把一条称呼判断的依据（编号）写成给人看的文字。"""
    parts = [f"段落 {p}" for p in mention.get("basis_pids") or []]
    parts += [f"笔记#{n}" for n in mention.get("basis_note_ids") or []]
    return "、".join(parts)


# ---------------------------------------------------------------------------
# 查询函数
# ---------------------------------------------------------------------------


def query_notes(
    conn: psycopg.Connection,
    mc: MilvusClient,
    notes: str,
    model: str,
    before_pid: int,
    query: str,
    exclude_ids: Collection[int] = (),
) -> Lookup:
    """在前文笔记里混合检索 query，返回最相关的几条笔记（不带原文）。

    notes：笔记集合名；只查 last_pid 小于 before_pid 的笔记。exclude_ids：不再返回的笔记。
    """
    hits = search(
        mc,
        notes,
        model,
        query,
        before_pid=before_pid,
        limit=MAX_NOTES,
        min_similarity=NOTE_MIN_SIMILARITY,
        fallback=FALLBACK,
        exclude_ids=exclude_ids,
    )
    if not hits:
        return Lookup(f"前文笔记里没有找到和「{query}」相关的内容。")

    rows = conn.execute(
        """
        SELECT i.id, i.block_no, i.kind, i.content, i.mentions, i.pids, p.chapter, p.idx
          FROM note_items i
          JOIN paragraphs p ON p.pid = i.pids[1]
         WHERE i.id = ANY(%s)
        """,
        ([h.id for h in hits],),
    ).fetchall()
    by_id = {row[0]: row for row in rows}

    header = (
        f"前文笔记里和「{query}」最相关的 {len(by_id)} 条（要核对原文，用读原文工具按段落号读）"
    )
    lines = [header + ("：" if hits[0].confident else LOW_CONFIDENCE + "：")]
    found = Lookup("")
    for h in hits:  # 按检索的相关程度排序
        if h.id not in by_id:
            continue  # Milvus 里有、数据库里已经没有的旧记录，跳过
        note_id, block, kind, content, mentions, pids, chapter, idx = by_id[h.id]
        names = "；".join(
            f"{m['surface']}→{m['identity']}（依据：{basis_text(m)}）"
            for m in mentions
            if m["identity"]
        )
        where = f"笔记#{note_id} | 第{block}块 | {chapter}第{idx}段 | 段落 {pids}"
        lines.append(f"[{where}] {kind}：{content}" + (f" | 称呼：{names}" if names else ""))
        found.note_ids.append(note_id)
        found.pids += pids
    found.text = "\n".join(lines)
    return found


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """把互相重叠或首尾相接的段落范围合并，保持第一次出现的顺序（也就是相关程度的顺序）。"""
    merged: list[list[int]] = []
    for first, last in ranges:
        for m in merged:
            if first <= m[1] + 1 and last >= m[0] - 1:
                m[0], m[1] = min(m[0], first), max(m[1], last)
                break
        else:
            merged.append([first, last])
    return [(a, b) for a, b in merged]


def query_text(
    conn: psycopg.Connection,
    mc: MilvusClient,
    windows: str,
    model: str,
    before_pid: int,
    query: str,
) -> Lookup:
    """在前文原文窗口里混合检索 query，返回精简过的原文。

    windows：原文窗口集合名；只查 last_pid 小于 before_pid 的窗口。
    精简：重叠的窗口先合并；每个范围只展示命中关键词的段落（最多 MAX_SHOWN_PARAGRAPHS 段），
    没有命中的只展示开头两段。要看完整上下文，模型再用读原文去读。
    只有展示出来的段落才算"看到过"，可以填进依据。
    """
    hits = search(
        mc,
        windows,
        model,
        query,
        before_pid=before_pid,
        limit=MAX_WINDOWS,
        min_similarity=WINDOW_MIN_SIMILARITY,
        fallback=FALLBACK,
    )
    if not hits:
        return Lookup(f"前文原文里没有找到和「{query}」相关的内容。")

    terms = [t for t in query.split() if t]
    ranges = _merge_ranges([(h.first_pid, h.last_pid) for h in hits])
    header = f"前文原文里和「{query}」最相关的 {len(ranges)} 处（只列出命中的段落，看全文用读原文）"
    lines = [header + ("：" if hits[0].confident else LOW_CONFIDENCE + "：")]
    found = Lookup("")
    for first, last in ranges:
        rows = conn.execute(
            "SELECT pid, chapter, idx, text FROM paragraphs"
            " WHERE pid BETWEEN %s AND %s ORDER BY pid",
            (first, last),
        ).fetchall()
        shown = [r for r in rows if any(t in r[3] for t in terms)][:MAX_SHOWN_PARAGRAPHS]
        if not shown:
            shown = rows[:2]
        lines.append(f"段落 {first}–{last}：")
        lines += [
            f"  [段落 {pid} | {chapter}第{idx}段] {text}" for pid, chapter, idx, text in shown
        ]
        found.pids += [r[0] for r in shown]
    found.text = "\n".join(lines)
    return found


def query_paragraphs(
    conn: psycopg.Connection,
    before_pid: int,
    pids: list[int],
    scope: str = "当前块之前（本块原文你已经有了）",
) -> Lookup:
    """读出指定段落的原文；before_pid 及之后的段落一律拒绝。scope：拒绝时告诉模型能读的范围。"""
    allowed = sorted({p for p in pids if 0 < p < before_pid})[:MAX_READ]
    refused = sorted({p for p in pids if p >= before_pid})
    lines: list[str] = []
    rows = []
    if allowed:
        rows = conn.execute(
            "SELECT pid, chapter, idx, text FROM paragraphs WHERE pid = ANY(%s) ORDER BY pid",
            (allowed,),
        ).fetchall()
        lines += [f"[段落 {pid} | {chapter}第{idx}段] {text}" for pid, chapter, idx, text in rows]
    if refused:
        lines.append(f"段落 {refused} 不在{scope}，不能读取。")
    return Lookup("\n".join(lines) or "没有给出要读的段落号。", pids=[row[0] for row in rows])


# ---------------------------------------------------------------------------
# 给模型调用的工具
# ---------------------------------------------------------------------------
# state 参数由 LangGraph 注入当前流程状态，模型调用时看不到这个参数。
# response_format="content_and_artifact"：工具返回 (给模型看的文字, 附件)，
# 附件是编号清单，会放在 ToolMessage.artifact 里，模型看不到，流程从这里收集编号。


def _answer(found: Lookup) -> tuple[str, dict]:
    return found.text, {"pids": found.pids, "note_ids": found.note_ids}


@tool(response_format="content_and_artifact")
def search_notes(query: str, why: Why, state: Annotated[dict, InjectedState]) -> tuple[str, dict]:
    """在前文已经写好的笔记里查找，可以按实体名称或问题检索。

    用来弄清本块里某个称呼指的是谁，或者某个说法前面是怎么讲的。只能查到本块之前的笔记。
    why：为什么查。称呼=本块里的称呼看不出指谁；说法=对照前文对某个说法的讲法；
    背景=人物卡里缺这个人的背景（人物背景先看「本块出场人物」，一般不需要查）。
    结果里的「笔记#编号」「段落 编号」可以填进依据；想核对原文，再用 read_paragraphs 按段落号读。
    """
    model = get_settings().embedding_model
    with connect() as conn:
        found = query_notes(
            conn, client(), collection_name("notes", model), model, state["first_pid"], query
        )
    return _answer(found)


@tool(response_format="content_and_artifact")
def search_text(query: str, why: Why, state: Annotated[dict, InjectedState]) -> tuple[str, dict]:
    """在前文原文里查找一个名字、一个说法或一句话，返回最相关的几段原文和段落号。

    笔记里没找到时用它。只能查到本块之前的原文。why 的填法同 search_notes。
    """
    model = get_settings().embedding_model
    windows = collection_name("raw", model, WINDOW_SIZE)
    with connect() as conn:
        found = query_text(conn, client(), windows, model, state["first_pid"], query)
    return _answer(found)


@tool(response_format="content_and_artifact")
def read_paragraphs(pids: list[int], state: Annotated[dict, InjectedState]) -> tuple[str, dict]:
    """按段落号读出前文原文（一次最多 10 段）。只能读本块之前的段落。"""
    with connect() as conn:
        return _answer(query_paragraphs(conn, state["first_pid"], pids))


TOOLS = [search_notes, search_text, read_paragraphs]
