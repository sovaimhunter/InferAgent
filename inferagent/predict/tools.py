"""推测时模型可以调用的三个查阅工具：查笔记、搜原文、读原文。

查询本身复用写笔记的查询函数（inferagent/notes/tools.py），只是界限换成"截断章之后的第一段"：
截断在第 N 章，就只能查到第 N 章（含）以前的笔记和原文。界限写在代码的查询条件里，由流程状态注入，
模型看不到也改不了。

笔记的界限按笔记引用的段落算（last_pid < 界限）：一块跨过截断章时，这块里引用了截断章以后段落的
笔记查不到，只引用截断章以前段落的笔记照样能查到。
"""

from __future__ import annotations

from typing import Annotated

import psycopg
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from inferagent.db import connect
from inferagent.notes.tools import Lookup, query_notes, query_paragraphs, query_text
from inferagent.settings import get_settings
from inferagent.vectors import client, collection_name
from inferagent.windows import WINDOW_SIZE


def cutoff_pid(conn: psycopg.Connection, chapter_no: int) -> int:
    """截断在第 chapter_no 章：返回界限段落号（第 chapter_no 章最后一段 + 1）。

    第 N 章和第 N+1 章之间如果夹着番外，番外算在界限之后（查不到）。
    第 N 章还没导入、或者笔记还没写到第 N 章最后一段，就报错：笔记不全时推测会偏，而且看不出来。
    """
    (last,) = conn.execute(
        "SELECT max(pid) FROM paragraphs WHERE chapter_no = %s", (chapter_no,)
    ).fetchone() or (None,)
    if last is None:
        raise ValueError(f"没有第 {chapter_no} 章")
    # 第 N 章最后一段以前的每一块都要有笔记（还没切块的段落也算没有笔记）
    (missing,) = conn.execute(
        """
        SELECT count(*) FROM blocks b LEFT JOIN block_notes n USING (block_no)
         WHERE b.first_pid <= %(last)s AND n.block_no IS NULL
        """,
        {"last": last},
    ).fetchone() or (0,)
    (cut,) = conn.execute("SELECT max(last_pid) FROM blocks").fetchone() or (None,)
    if missing or cut is None or cut < last:
        raise ValueError(f"笔记还没写到第 {chapter_no} 章的结尾，不能截断在这一章")
    return last + 1


def _answer(found: Lookup) -> tuple[str, dict]:
    return found.text, {"pids": found.pids, "note_ids": found.note_ids}


@tool(response_format="content_and_artifact")
def search_notes(query: str, state: Annotated[dict, InjectedState]) -> tuple[str, dict]:
    """在截断章以前的笔记里查找。可以按实体名称或问题检索。

    笔记是逐段读书时记下的：情节、人物变化、道论说法、往事、法宝功法、地点、设定，都带段落号。
    这次已经看过的笔记（包括专题卡里的）不会再列出，换个说法再搜会翻出新的。
    结果里的「笔记#编号」「段落 编号」可以填进理由的依据；
    想核对原文，再用 read_paragraphs 按段落号读。
    """
    model = get_settings().embedding_model
    with connect() as conn:
        found = query_notes(
            conn,
            client(),
            collection_name("notes", model),
            model,
            state["cutoff_pid"],
            query,
            exclude_ids=state["seen_note_ids"],  # 看过的不再返回，多搜几次能往后翻
        )
    return _answer(found)


@tool(response_format="content_and_artifact")
def search_text(query: str, state: Annotated[dict, InjectedState]) -> tuple[str, dict]:
    """在截断章以前的原文里查找一个名字、一个说法或一句话，返回最相关的几段原文和段落号。

    笔记里没找到、或者要找原文的具体措辞（伏笔往往藏在措辞里）时用它。
    """
    model = get_settings().embedding_model
    windows = collection_name("raw", model, WINDOW_SIZE)
    with connect() as conn:
        found = query_text(conn, client(), windows, model, state["cutoff_pid"], query)
    return _answer(found)


@tool(response_format="content_and_artifact")
def read_paragraphs(pids: list[int], state: Annotated[dict, InjectedState]) -> tuple[str, dict]:
    """按段落号读出原文（一次最多 10 段）。只能读截断章以前的段落。"""
    scope = f"第 {state['cutoff_chapter']} 章（含）以前"
    with connect() as conn:
        return _answer(query_paragraphs(conn, state["cutoff_pid"], pids, scope))


TOOLS = [search_notes, search_text, read_paragraphs]
