"""问道：网页上的在线问答。用户自己填 DeepSeek key，后端跑道论推理 Agent，把查阅过程一步步推给页面。

    POST /api/ask/runs 创建后台任务，GET /api/ask/runs/{id} 按游标读取 JSON 事件。
    旧版 POST /api/ask 仍可使用 SSE。事件类型：
      queued   排队（同时在跑的问答满了）
      start    开始：截至第几章、专题卡涉及哪些人
      search   模型要查什么（搜笔记 / 搜原文 / 读原文）
      found    查到了什么：笔记给内容；原文只给位置（第几章第几段），不给内容
      writing  开始整理回答 / 检查没通过、重写
      answer   最终回答：结论、理由（带出处笔记和位置）、把握、还缺什么
      error    出错（key 无效、余额不足、超时……）

约束：
- **key 只在这一次请求里用**：放在流程的 config 里（不进流程状态），不存、不打日志、不进 Langfuse
  （这里用的流程不挂 Langfuse 的回调）。
- **原文不出服务器**：Agent 读原文只在服务器内部，事件里只有段落位置。
- 服务器小（2 核 4G）：同时最多 MAX_RUNNING 个问答在跑，其余排队；每个 IP 每小时最多 PER_HOUR 个。
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import socket
import sqlite3
import threading
import time
import traceback
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Annotated, Any
from urllib.parse import urlparse
from uuid import UUID

import httpx
import psycopg
from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from pydantic import BaseModel, Field

from inferagent.api.ask_store import TERMINAL, AskStore, TrialExhausted, get_store
from inferagent.db import connect
from inferagent.notes.models import model_name
from inferagent.predict.context import persons_in_question
from inferagent.predict.graph import MAX_LOOKUPS, PredictInput, build_graph
from inferagent.predict.schema import MARK, marks
from inferagent.predict.tools import cutoff_pid
from inferagent.settings import get_settings

WEB_MAX_LOOKUPS = 180  # 网页上每个问题默认最多查几次（用户可以在设置里改）；和免费试用、测评一致
TRIAL_MAX_LOOKUPS = 180
LOOKUPS_RANGE = (
    10,
    MAX_LOOKUPS,
)  # 用户能设的范围；上限和命令行版一样（钱是用户出的，但服务器也要扛）
MAX_RUNNING = 2  # 同时在跑的问答数
PER_HOUR = 10  # 每个 IP 每小时最多问几次
TESTS_PER_HOUR = 20  # 每个 IP 每小时最多测几次连接（单独计数，不占提问次数）
SHOW_NOTES = 5  # 每次搜笔记，页面上最多展示几条

router = APIRouter()
log = logging.getLogger("uvicorn.error")  # 和 uvicorn 的日志写在一起
GRAPH = build_graph()  # 不挂 Langfuse 回调：网页问答的内容和 key 都不往外送
_running = asyncio.Semaphore(MAX_RUNNING)
_jobs: dict[str, tuple[asyncio.Task, threading.Event]] = {}
MAX_PENDING = 16
STOPPED = {"type": "error", "message": "已停止。"}
Session = Annotated[UUID, Header(alias="X-Ask-Session")]
_recent: dict[tuple[str, str], deque[float]] = defaultdict(deque)  # (哪种请求, IP) → 时间


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=300)
    chapter: int | None = None  # 读到第几章（防剧透）；不填就是笔记目前写到的最后一章
    api_key: str | None = Field(default=None, min_length=8, max_length=200)
    base_url: str | None = Field(default=None, max_length=200)  # DeepSeek 兼容的接口地址
    max_lookups: int | None = Field(default=None, ge=LOOKUPS_RANGE[0], le=LOOKUPS_RANGE[1])


class NewRun(Ask):
    run_id: UUID


def check_base_url(url: str) -> str:
    """用户填的接口地址：服务器会去请求它，所以要防 SSRF（借我们的服务器访问内网）。
    只允许 https；域名解析出的每个地址都必须是公网地址。"""
    parsed = urlparse(url.strip())
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(400, "接口地址要以 https:// 开头")
    if parsed.username or parsed.password:
        raise HTTPException(400, "接口地址里不能带用户名密码")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, proto=socket.IPPROTO_TCP)
    except OSError as exc:
        raise HTTPException(400, "接口地址的域名解析不了") from exc
    for info in infos:
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise HTTPException(400, "接口地址不能指向内网或本机")
    return url.strip().rstrip("/")


# ---------------------------------------------------------------------------
# 截断章
# ---------------------------------------------------------------------------


def latest_chapter(conn: psycopg.Connection) -> int:
    """笔记完整覆盖到的最后一章（这一章的每一段都有笔记）。"""
    row = conn.execute(
        "SELECT max(p.chapter_no) FROM paragraphs p"
        " WHERE p.pid <= (SELECT max(b.last_pid) FROM blocks b JOIN block_notes n USING (block_no))"
    ).fetchone()
    chapter = row[0] if row and row[0] else 1
    while chapter > 1:
        try:
            cutoff_pid(conn, chapter)
            return chapter
        except ValueError:
            chapter -= 1
    return chapter


# ---------------------------------------------------------------------------
# 把流程的每一步翻译成给页面看的事件
# ---------------------------------------------------------------------------


def _places(conn: psycopg.Connection, pids: list[int]) -> list[str]:
    """段落号 → 「第 212 章第 3 段」。只给位置，不给原文。"""
    if not pids:
        return []
    rows = conn.execute(
        "SELECT chapter_no, idx FROM paragraphs WHERE pid = ANY(%s) ORDER BY pid", (pids,)
    ).fetchall()
    return [f"第 {c} 章第 {i} 段" for c, i in rows]


def _notes(conn: psycopg.Connection, ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    rows = conn.execute(
        "SELECT i.id, i.kind, i.content, i.speaker_type, i.speaker_name,"
        " (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1])"
        " FROM note_items i WHERE i.id = ANY(%s)",
        (ids,),
    ).fetchall()
    keys = ("id", "kind", "content", "speaker_type", "speaker_name", "chapter")
    return {r[0]: dict(zip(keys, r, strict=True)) for r in rows}


def _search_event(conn: psycopg.Connection, call: ToolCall) -> dict:
    args = call.get("args") or {}
    if call["name"] == "read_paragraphs":
        return {"type": "search", "tool": "read", "places": _places(conn, args.get("pids", []))}
    tool = "notes" if call["name"] == "search_notes" else "text"
    return {"type": "search", "tool": tool, "query": str(args.get("query", ""))[:100]}


def _found_event(conn: psycopg.Connection, message: ToolMessage) -> dict | None:
    found = message.artifact or {}
    if message.name == "search_notes":
        ids = found.get("note_ids", [])
        notes = _notes(conn, ids[:SHOW_NOTES])
        return {"type": "found", "tool": "notes", "count": len(ids), "notes": list(notes.values())}
    if message.name == "search_text":
        pids = found.get("pids", [])
        return {
            "type": "found",
            "tool": "text",
            "count": len(pids),
            "places": _places(conn, pids[:8]),
        }
    return None  # 读原文：位置在 search 事件里已经给过了


def _link_marks(conn: psycopg.Connection, text: str) -> tuple[str, list[dict]]:
    """结论里的 [n3195, p759] 换成页面认得的 Markdown 链接 [1](#cite-n3195)，按第一次出现编号。
    返回换好的文字和引用列表（顺序就是角标 1、2、3）：
    - 笔记：{"key", "kind": "note", "note"}
    - 原文：{"key", "kind": "text", "place", "notes"}，只有位置，
      外加从这几段整理出的笔记（最多 2 条），读者不看原文也知道那里讲了什么。
      同一个标记里同一章的段落合成一条。
    查不到的编号直接去掉。"""
    found = marks(text)
    notes = _notes(conn, sorted({x for k, x in found if k == "n"}))
    pids = sorted({x for k, x in found if k == "p"})
    where = {
        pid: (c, i)
        for pid, c, i in conn.execute(
            "SELECT pid, chapter_no, idx FROM paragraphs WHERE pid = ANY(%s)", (pids,)
        ).fetchall()
    }
    sources: dict[str, dict] = {}

    def text_source(group: list[int]) -> dict:
        c = where[group[0]][0]
        idx = sorted(where[x][1] for x in group)
        span = f"{idx[0]}" if len(idx) == 1 else f"{idx[0]}–{idx[-1]}"
        ids = [
            r[0]
            for r in conn.execute(
                "SELECT id FROM note_items WHERE pids && %s::int[] ORDER BY id LIMIT 2", (group,)
            ).fetchall()
        ]
        place = f"第 {c} 章第 {span} 段"
        return {"kind": "text", "place": place, "notes": list(_notes(conn, ids).values())}

    def link(m: re.Match) -> str:
        keys: list[tuple[str, dict | None]] = []
        by_chapter: dict[int, list[int]] = {}
        for k, x in marks(m.group(0)):
            if k == "n" and x in notes:
                keys.append((f"n{x}", {"kind": "note", "note": notes[x]}))
            elif k == "p" and x in where:
                by_chapter.setdefault(where[x][0], []).append(x)
        for group in by_chapter.values():
            keys.append(("p" + "-".join(map(str, group)), None))
        out = []
        for key, source in keys:
            if key not in sources:
                if source is None:
                    source = text_source([int(x) for x in key[1:].split("-")])
                sources[key] = {"key": key, **source}
            out.append(f"[{list(sources).index(key) + 1}](#cite-{key})")
        return "".join(out)

    return MARK.sub(link, text), list(sources.values())


def _answer_event(conn: psycopg.Connection, final: dict) -> dict:
    p = final["prediction"]
    answer, cites = _link_marks(conn, p["answer"])
    ids = [n for r in p["reasons"] for n in r["note_ids"]]
    return {
        "type": "answer",
        "answer": answer,
        "cites": cites,  # 结论里的引用，按角标顺序
        "confidence": p["confidence"],
        "gaps": p["gaps"],
        "reasons": [
            {"point": r["point"], "note_ids": r["note_ids"], "places": _places(conn, r["pids"])}
            for r in p["reasons"]
        ],
        "notes": _notes(conn, ids),
        "lookups": final["lookups"],
        "unchecked": final["problems"],  # 还有没通过的检查（重交几次仍不合格时）
    }


def _friendly(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    if status == 404:
        return "接口地址不对，或者这个地址上没有所用的模型。"
    if status == 401:
        return "DeepSeek key 无效，请检查后重试。"
    if status == 402:
        return "DeepSeek 账户余额不足。"
    if status == 429:
        return "DeepSeek 接口请求太频繁，请稍后再试。"
    if isinstance(exc, ValueError):
        return str(exc)
    if status:
        return f"接口返回错误（{status}），请稍后再试。"
    return "回答过程中出错了，请稍后再试。"  # 不把异常原文发给页面：里面可能有请求细节


def run(
    question: str,
    chapter: int,
    api_key: str,
    stop: threading.Event,
    base_url: str | None = None,
    max_lookups: int = WEB_MAX_LOOKUPS,
    history: list[tuple[str, str]] | None = None,
    callbacks: list[Any] | None = None,
) -> Iterator[dict]:
    """在线程里跑 Agent，每一步产出事件。收到显式停止后，在流程节点之间退出。

    callbacks 只有测评传（Langfuse 回调、用量统计）；网页不传，流程不挂任何回调。"""
    config: Any = {
        "configurable": {
            "api_key": api_key,
            "base_url": base_url,
            "max_lookups": max_lookups,
            "paraphrase": True,
        },
        "recursion_limit": 2 * MAX_LOOKUPS + 20,
    }
    if callbacks:
        config["callbacks"] = callbacks
    inputs: PredictInput = {"question": question, "cutoff_chapter": chapter}
    if history:
        inputs["history"] = history
    state: dict = {}
    with connect() as conn:
        for update in GRAPH.stream(inputs, config, stream_mode="updates"):
            if stop.is_set():
                return
            for node, change in update.items():
                state.update(change or {})
                messages = (change or {}).get("messages", [])
                if node == "prepare":
                    persons = persons_in_question(conn, state["cutoff_pid"], question)
                    yield {"type": "start", "chapter": chapter, "persons": persons}
                elif node == "research":
                    reply = messages[-1] if messages else None
                    if isinstance(reply, AIMessage):
                        for call in reply.tool_calls:
                            yield _search_event(conn, call)
                        if not reply.tool_calls and not reply.invalid_tool_calls:
                            # 不再查了：马上告诉页面，接下来思考 + 提交 + 检查要一两分钟，
                            # 不说的话页面一直停在「已查阅 N 次」，像卡死了
                            capped = (state.get("lookups") or 0) >= max_lookups
                            yield {"type": "writing", "retry": False, "capped": capped}
                elif node == "lookup":
                    for m in messages:
                        if isinstance(m, ToolMessage) and (e := _found_event(conn, m)):
                            yield e
                elif node == "check" and (change or {}).get("problems"):
                    yield {"type": "writing", "retry": True, "capped": False}  # 没通过检查，重写
        if state.get("prediction"):
            yield _answer_event(conn, state)
        else:
            yield {"type": "error", "message": "没能整理出合格的回答，请换个问法再试。"}


# ---------------------------------------------------------------------------
# 接口
# ---------------------------------------------------------------------------


def _client_ip(request: Request) -> str:
    """限频按访客 IP 算。线上是 Cloudflare → Caddy → 这里：Caddy 只认 Cloudflare 给的访客 IP，
    写进 X-Real-IP（访客自己带的同名头会被覆盖）。不认 X-Forwarded-For：那个谁都能伪造，
    每次换一个假 IP 就能绕过限频。后端只对本机开放，外面的请求到不了这里。"""
    real = request.headers.get("x-real-ip", "").strip()
    return real or (request.client.host if request.client else "?")


def _check_rate(ip: str, kind: str = "ask") -> None:
    limit = PER_HOUR if kind == "ask" else TESTS_PER_HOUR
    now = time.time()
    times = _recent[(kind, ip)]
    while times and now - times[0] > 3600:
        times.popleft()
    if len(times) >= limit:
        what = "问" if kind == "ask" else "测试连接"
        raise HTTPException(429, f"每小时最多{what} {limit} 次，请稍后再来。")
    times.append(now)


class Probe(BaseModel):
    api_key: str = Field(min_length=8, max_length=200)
    base_url: str | None = Field(default=None, max_length=200)


@router.post("/api/ask/test")
def test_connection(body: Probe, request: Request) -> dict:
    """测试连接：用用户的 key 请求一次模型列表（不花钱、不耗 token），看地址通不通、key 对不对、
    有没有问答要用的模型。单独限制每小时次数，防止被拿来批量试 key。"""
    base = check_base_url(body.base_url) if body.base_url else get_settings().deepseek_base_url
    _check_rate(_client_ip(request), "test")
    model = model_name()
    try:
        r = httpx.get(
            f"{base.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {body.api_key.strip()}"},
            timeout=10,
            follow_redirects=False,  # 不跟跳转：跳转可能把请求带到内网（SSRF）
        )
    except httpx.HTTPError:
        return {"ok": False, "message": "连不上这个接口地址，请检查地址或网络。"}
    if r.status_code != 200:
        return {"ok": False, "message": _friendly(_Status(r.status_code))}
    try:
        ids = [m["id"] for m in r.json().get("data", [])]
    except (ValueError, AttributeError, KeyError, TypeError):
        return {"ok": False, "message": "接口返回的不是模型列表，这个地址可能不兼容 DeepSeek。"}
    if model not in ids:
        return {"ok": False, "message": f"连接成功，但这个接口上没有问答要用的模型 {model}。"}
    return {"ok": True, "message": f"连接成功，可以使用 {model}。"}


class _Status(Exception):
    def __init__(self, status: int) -> None:
        self.status_code = status


@router.get("/api/ask/info")
def info(request: Request, response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    network = _trial_network(request) if _trial_key() else None
    remaining = get_store().trial_remaining(network) if network is not None else None
    with connect() as conn:
        return {
            "latest_chapter": latest_chapter(conn),
            "max_lookups": WEB_MAX_LOOKUPS,  # 默认
            "lookups_range": LOOKUPS_RANGE,  # 设置里能填的范围
            "trial_remaining": remaining,
            "trial_max_lookups": TRIAL_MAX_LOOKUPS,
        }


def _trial_key() -> str:
    return get_settings().ask_trial_api_key.get_secret_value().strip()


def _trial_network(request: Request) -> str | None:
    host = request.client.host if request.client else ""
    if get_settings().ask_trial_trust_proxy:
        host = request.headers.get("x-real-ip", "").strip()
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped:
            return str(address.ipv4_mapped)
        return str(ipaddress.IPv6Network((address, 64), strict=False))
    return str(address)


def _prepare(body: Ask, request: Request) -> tuple[int, str | None]:
    base_url = check_base_url(body.base_url) if body.base_url else None
    _check_rate(_client_ip(request))
    with connect() as conn:
        latest = latest_chapter(conn)
    chapter = min(body.chapter or latest, latest)
    if chapter < 1:
        raise HTTPException(400, "章节号不对")
    return chapter, base_url


async def _execute(
    body: Ask,
    chapter: int,
    base_url: str | None,
    history: list[tuple[str, str]],
    stop: threading.Event,
    emit: Callable[[dict], None],
) -> dict:
    """占用运行名额直到工作线程退出。订阅断开不会取消这个协程。"""
    assert body.api_key is not None
    key = body.api_key.strip()

    def work() -> dict:
        if stop.is_set():
            return STOPPED
        try:
            for event in run(
                body.question.strip(),
                chapter,
                key,
                stop,
                base_url,
                body.max_lookups or WEB_MAX_LOOKUPS,
                history,
            ):
                if event["type"] in TERMINAL:
                    return event
                emit(event)
        except Exception as exc:  # noqa: BLE001
            detail = traceback.format_exc().replace(key, "sk-***")
            log.error("问道出错（第 %s 章）：%s\n%s", chapter, type(exc).__name__, detail)
            return {"type": "error", "message": _friendly(exc).replace(key, "sk-***")}
        return STOPPED if stop.is_set() else {"type": "error", "message": "查证未完成，请重试。"}

    if _running.locked() and not stop.is_set():
        emit({"type": "queued"})
    async with _running:
        result = await asyncio.to_thread(work)
    return STOPPED if stop.is_set() else result


async def _persist_run(
    store: AskStore,
    session: str,
    run_id: str,
    body: Ask,
    chapter: int,
    base_url: str | None,
    stop: threading.Event,
) -> None:
    def emit(event: dict) -> None:
        if not stop.is_set():
            store.append(run_id, event)

    try:
        history = store.history(session, chapter)
        result = await _execute(body, chapter, base_url, history, stop, emit)
        store.append(run_id, result)
    except Exception:
        log.exception("问道运行记录保存失败")
        store.append(run_id, {"type": "error", "message": "查证记录保存失败，请重试。"})
    finally:
        _jobs.pop(run_id, None)


@router.post("/api/ask/runs", status_code=202)
async def create_run(body: NewRun, request: Request, session: Session) -> dict:
    store = get_store()
    session_id, run_id = str(session), str(body.run_id)
    if store.status(session_id, run_id):
        return {"id": run_id}
    if store.pending(session_id):
        raise HTTPException(409, "这个会话已有一条正在查证的问题。")
    if len(_jobs) >= MAX_PENDING:
        raise HTTPException(503, "当前排队人数较多，请稍后再试。")
    trial_network = None
    if body.api_key is None:
        key = _trial_key()
        trial_network = _trial_network(request) if key else None
        if trial_network is None:
            raise HTTPException(403, "免费试用暂不可用，请在设置中填写你自己的 DeepSeek key。")
        if body.base_url is not None:
            raise HTTPException(400, "免费试用使用本站配置的接口地址。")
        body = body.model_copy(update={"api_key": key, "max_lookups": TRIAL_MAX_LOOKUPS})
    elif not body.api_key.strip():
        raise HTTPException(400, "请填写有效的 DeepSeek key。")
    chapter, base_url = _prepare(body, request)
    try:
        store.create(
            session_id, run_id, body.question.strip(), chapter, trial_network=trial_network
        )
    except TrialExhausted as exc:
        if store.status(session_id, run_id):
            return {"id": run_id}
        raise HTTPException(
            429, "此网络的 2 次免费机会已用完，请填写自己的 DeepSeek key。"
        ) from exc
    except sqlite3.IntegrityError as exc:
        if store.status(session_id, run_id):
            return {"id": run_id}
        raise HTTPException(409, "任务编号冲突，请重新提问。") from exc
    stop = threading.Event()
    task = asyncio.create_task(
        _persist_run(store, session_id, run_id, body, chapter, base_url, stop)
    )
    _jobs[run_id] = (task, stop)
    return {"id": run_id}


@router.get("/api/ask/runs/{run_id}")
async def read_run(
    run_id: UUID,
    session: Session,
    response: Response,
    after: Annotated[int, Query(ge=0)] = 0,
) -> dict:
    store = get_store()
    session_id, key = str(session), str(run_id)
    status = store.status(session_id, key)
    if status is None:
        raise HTTPException(404, "找不到这次查证记录。")
    if status == "pending" and key not in _jobs:
        store.append(key, {"type": "error", "message": "查证已中断，请重试。"})
        status = "error"
    response.headers["Cache-Control"] = "no-store"
    return {"events": store.events(session_id, key, after), "done": status != "pending"}


@router.delete("/api/ask/runs/{run_id}", status_code=204)
async def stop_run(run_id: UUID, session: Session) -> None:
    key = str(run_id)
    store = get_store()
    status = store.status(str(session), key)
    if status is None:
        raise HTTPException(404, "找不到这次查证记录。")
    if status == "pending":
        if key in _jobs:
            _jobs[key][1].set()
        store.append(key, STOPPED)


@router.delete("/api/ask/session", status_code=204)
async def clear_session(session: Session) -> None:
    store = get_store()
    if store.pending(str(session)):
        raise HTTPException(409, "请等当前查证结束后再清空。")
    store.clear(str(session))


@router.post("/api/ask")
async def ask(body: Ask, request: Request) -> StreamingResponse:
    """兼容使用原 SSE 接口的客户端。"""
    if not body.api_key or not body.api_key.strip():
        raise HTTPException(400, "请填写 DeepSeek key，或在问道页面使用免费试用。")
    chapter, base_url = _prepare(body, request)

    async def events() -> AsyncIterator[str]:
        queue: asyncio.Queue[dict] = asyncio.Queue()
        stop = threading.Event()
        loop = asyncio.get_running_loop()

        async def work() -> None:
            def emit(event: dict) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, event)

            queue.put_nowait(await _execute(body, chapter, base_url, [], stop, emit))

        task = asyncio.create_task(work())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                yield _sse(event)
                if event["type"] in TERMINAL:
                    return
        finally:
            stop.set()
            if task.done():
                task.result()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
