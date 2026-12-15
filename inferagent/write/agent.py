"""撰写 Agent 共用的一步：先把材料交给模型，模型可以自己查资料补材料，写完提交，
代码检查，不合格把问题交回重写。

    材料 → 模型：调用查阅工具（不限次数）或提交 → 检查 → 不合格交回重写，最多 MAX_ATTEMPTS 次

查阅工具（每个任务自己选挂哪几个）：
    查笔记 search_notes      全书笔记，跳过材料里已有的（notes_tool）
    搜原文 search_text       全书原文窗口，混合检索（text_tools）
    读原文 read_paragraphs   按段落号读原文（text_tools）

列传、势力志只挂查笔记：写给读者看的东西只用笔记，不碰原文（版权，也免得照抄）。
世系核实、复核挂三个：家谱这种一笔带过的信息笔记常常没记，要查原文；
原文只给模型看，存下来的依据只有段落号，网站只显示章节。

查到的笔记编号、段落号都记下来（material / seen_pids），检查时依据只能是看到过的。
"""

from __future__ import annotations

import contextlib
import datetime as dt
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field

import psycopg
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field
from pymilvus import MilvusClient
from pymilvus.exceptions import MilvusException

from inferagent.notes.tools import Lookup, query_notes, query_paragraphs, query_text
from inferagent.settings import get_settings
from inferagent.vectors import client, collection_name
from inferagent.windows import WINDOW_SIZE

MAX_ATTEMPTS = 5  # 提交不合格最多重写几次（势力志篇幅长，一次改不干净）
# 查阅不限次数。真正的限制是对话长度：查到的内容都留在对话里，太长模型就读不下了。
# 所以大活要拆成小任务（世系按几条一组核实），每个小任务里随便查；
# 对话长到这个字数，就让模型先把查到的交上来。
MAX_CONTEXT_CHARS = 300_000
MAX_IDLE = 5  # 既不查也不交的回复，连续这么多次就放弃（防止空转）
MILVUS_RETRY = 10  # 向量库连不上时，隔几秒重连
MILVUS_WAIT = 120  # 最多等几秒（够 Milvus 自动重启）
MILVUS_SLOTS = 3  # 同时查 Milvus 的最多几个（批量并行写稿时，模型调用可以开很多，向量库扛不住）
LAST_PID = 2**31 - 1  # 查全书：没有"后文"的限制
# 流水线运行时设成这次的 Langfuse session，每次模型调用都挂到同一个 session 下（见 lineage.py）
SESSION: ContextVar[str | None] = ContextVar("write_session", default=None)

# 每百万 token 的人民币价格（空闲时段）：输入·缓存命中、输入·缓存未命中、输出（含思考）。
# 来源：DeepSeek 官方「模型 & 价格」（2026-12 查）。高峰时段（北京时间工作日 9–12、14–18 点）翻倍；
# 法定节假日全天空闲，这里没算，节假日会按高峰多算。没列的模型只记 token、不算钱。
# deepseek-v4-pro（测评裁判）：官方页的价格表抓不下来，按第三方转载的高峰价
# ¥0.3 / ¥9 / ¥27 折半（2026-12-14 查），以 DeepSeek 账单为准。
PRICES = {"deepseek-flash": (0.02, 1.0, 4.0), "deepseek-v4-pro": (0.15, 4.5, 13.5)}
BEIJING = dt.timezone(dt.timedelta(hours=8))


def peak(now: dt.datetime | None = None) -> bool:
    now = (now or dt.datetime.now(BEIJING)).astimezone(BEIJING)
    return now.weekday() < 5 and (9 <= now.hour < 12 or 14 <= now.hour < 18)


_USAGE_LOCK = threading.Lock()
_MILVUS_GATE = threading.BoundedSemaphore(MILVUS_SLOTS)


@dataclass
class Usage:
    """累计的模型用量。思考算在输出里（按输出计费），reasoning 单独记一份方便看。"""

    calls: int = 0
    cached: int = 0  # 输入·缓存命中
    uncached: int = 0  # 输入·缓存未命中
    output: int = 0  # 输出（含思考）
    reasoning: int = 0  # 其中思考
    yuan: float = 0.0
    priced: bool = True  # 有没有不认识价格的模型

    def add(self, usage: dict | None, model: str) -> None:
        if not usage:
            return
        cached = (usage.get("input_token_details") or {}).get("cache_read") or 0
        uncached = usage.get("input_tokens", 0) - cached
        output = usage.get("output_tokens", 0)
        self.calls += 1
        self.cached += cached
        self.uncached += uncached
        self.output += output
        self.reasoning += (usage.get("output_token_details") or {}).get("reasoning") or 0
        price = PRICES.get(model)
        if price is None:
            self.priced = False
            return
        times = 2 if peak() else 1
        self.yuan += times * (cached * price[0] + uncached * price[1] + output * price[2]) / 1e6

    def merge(self, other: Usage) -> None:
        """把另一份用量加进来（并行时每个任务各记一份，做完再合到总数里）。"""
        with _USAGE_LOCK:
            self.calls += other.calls
            self.cached += other.cached
            self.uncached += other.uncached
            self.output += other.output
            self.reasoning += other.reasoning
            self.yuan += other.yuan
            self.priced = self.priced and other.priced

    def since(self, before: Usage) -> Usage:
        return Usage(
            self.calls - before.calls,
            self.cached - before.cached,
            self.uncached - before.uncached,
            self.output - before.output,
            self.reasoning - before.reasoning,
            self.yuan - before.yuan,
            self.priced,
        )

    def text(self) -> str:
        cost = f"约 ¥{self.yuan:.2f}" if self.priced else "（有模型没有价格，未算钱）"
        total = self.cached + self.uncached
        return (
            f"{self.calls} 次调用，输入 {total:,}（缓存命中 {self.cached:,}），"
            f"输出 {self.output:,}（其中思考 {self.reasoning:,}），{cost}"
        )


# 流水线运行时设成一个 Usage，每次模型调用都累计进去
USAGE: ContextVar[Usage | None] = ContextVar("write_usage", default=None)


@dataclass
class Found:
    """查一次的结果：给模型看的文字，和这次新看到的笔记、段落。"""

    text: str
    notes: dict[int, tuple[str, int | None]] = field(default_factory=dict)  # 编号 → (谁说的, 章)
    pids: list[int] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    args: type[BaseModel]  # 参数结构；类的说明文字就是给模型看的工具说明
    run: Callable[[BaseModel], Found]

    def definition(self) -> dict:
        d = convert_to_openai_tool(self.args, strict=True)
        d["function"]["name"] = self.name
        return d


class SearchNotes(BaseModel):
    """在全书笔记里查找（按意思 + 按字面），每次返回最相关的几条、材料里还没有的笔记。

    可以写名字、称呼或一句完整问题。
    一次回复里可以同时查好几个。
    """

    query: str = Field(description="要查的名字、称呼或一句话")


class SearchText(BaseModel):
    """在全书原文里查找一个名字、一个说法或一句话，返回最相关的几段原文和段落号。

    笔记没记到的细节（谁是谁的儿子、过继给谁）常常只在原文里。要看上下文，再用 read_paragraphs 读。
    """

    query: str = Field(description="要查的名字、说法或一句话")


class ReadParagraphs(BaseModel):
    """按段落号读出原文（一次最多 10 段），用来看搜到的段落前后文。"""

    pids: list[int] = Field(description="要读的段落号")


def _speakers(conn: psycopg.Connection, ids: list[int]) -> dict[int, tuple[str, int | None]]:
    rows = conn.execute(
        """
        SELECT i.id, i.speaker_type, (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1])
          FROM note_items i WHERE i.id = ANY(%s)
        """,
        (ids,),
    ).fetchall()
    return {r[0]: (r[1], r[2]) for r in rows}


class Milvus:
    """Milvus 连接，查询时连不上就等一会儿重连再试。

    本机的 Milvus 和 etcd 心跳租约过期时会自己退出（2026-12-09 一下午两次），compose 里配了
    自动重启，重启要几十秒；这期间的查询等着，最多等 MILVUS_WAIT 秒，还不行才报错。
    """

    def __init__(self) -> None:
        self.client = client()

    def call[R](self, fn: Callable[[MilvusClient], R]) -> R:
        waited = 0
        while True:
            try:
                with _MILVUS_GATE:  # 全进程同时最多 MILVUS_SLOTS 个查询，其余排队
                    return fn(self.client)
            except MilvusException:
                if waited >= MILVUS_WAIT:
                    raise
                print(f"  向量库连不上，{MILVUS_RETRY} 秒后重连……", flush=True)
                time.sleep(MILVUS_RETRY)
                waited += MILVUS_RETRY
                with contextlib.suppress(MilvusException):
                    self.client = client()


def notes_tool(conn: psycopg.Connection, material: dict[int, str]) -> Tool:
    """查全书笔记，跳过材料里已有的（材料会随查随长，所以每次都按最新的跳过）。"""
    model = get_settings().embedding_model
    notes = collection_name("notes", model)
    mc = Milvus()

    def run(args: BaseModel) -> Found:
        assert isinstance(args, SearchNotes)
        found = mc.call(
            lambda c: query_notes(
                conn, c, notes, model, LAST_PID, args.query, exclude_ids=material.keys()
            )
        )
        # 这段文字是写笔记时用的说法（"前文"、"用读原文工具核对"），这里改成全书的说法
        text = found.text.replace("前文笔记里", "笔记里").replace(
            "（要核对原文，用读原文工具按段落号读）", "（材料里已有的不再列出）"
        )
        return Found(text, _speakers(conn, found.note_ids))

    return Tool("search_notes", SearchNotes, run)


def text_tools(conn: psycopg.Connection) -> list[Tool]:
    """搜原文、读原文，范围是全书。只有展示给模型的段落才算看到过，可以当依据。"""
    model = get_settings().embedding_model
    windows = collection_name("raw", model, WINDOW_SIZE)
    mc = Milvus()

    def answer(found: Lookup) -> Found:
        return Found(found.text.replace("前文原文", "原文"), pids=found.pids)

    def search(args: BaseModel) -> Found:
        assert isinstance(args, SearchText)
        return answer(mc.call(lambda c: query_text(conn, c, windows, model, LAST_PID, args.query)))

    def read(args: BaseModel) -> Found:
        assert isinstance(args, ReadParagraphs)
        return answer(query_paragraphs(conn, LAST_PID, args.pids, "全书"))

    return [Tool("search_text", SearchText, search), Tool("read_paragraphs", ReadParagraphs, read)]


def listed(problems: list[str]) -> str:
    return "\n".join(f"- {p}" for p in problems)


def paragraph_texts(conn: psycopg.Connection) -> Callable[[set[int]], list[str]]:
    """段落号 → 原文。撰写子图的防照抄检查用：公开稿子不许和看到过的原文连续相同太长。"""

    def get(pids: set[int]) -> list[str]:
        rows = conn.execute("SELECT text FROM paragraphs WHERE pid = ANY(%s)", (sorted(pids),))
        return [r[0] for r in rows]

    return get
