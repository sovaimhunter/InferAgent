"""展示网站的后端接口（只读）。

全站只展示笔记和章节号，不返回原文（见 queries.py）。

用法（在项目根目录运行）：
    uv run uvicorn inferagent.api.app:app --reload      开发时启动，默认 http://127.0.0.1:8000
前端开发服务器把 /api 转到这里（见 web/vite.config.ts）。
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response

from inferagent.api import lineage as lineage_q
from inferagent.api import queries
from inferagent.api.ask import router as ask_router
from inferagent.db import connect

app = FastAPI(title="InferAgent", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.include_router(ask_router)  # 问道（在线问答）


def db() -> Iterator[psycopg.Connection]:
    with connect() as conn:
        yield conn


Conn = Annotated[psycopg.Connection, Depends(db)]
CATALOG_CACHE = "public, max-age=120"


def cache_catalog(response: Response) -> None:
    response.headers["Cache-Control"] = CATALOG_CACHE


@app.get("/api/overview")
def overview(conn: Conn) -> queries.Overview:
    return queries.overview(conn)


@app.get("/api/notes")
def notes(
    conn: Conn,
    kind: Annotated[list[str], Query()] = [],  # noqa: B006  FastAPI 的写法，不会被改
    person: str | None = None,
    q: str | None = None,
    chapter_from: int | None = None,
    chapter_to: int | None = None,
    page: int = 1,
    size: int = queries.PAGE_SIZE,
) -> queries.NotePage:
    f = queries.NoteFilter(kind, person, q or None, chapter_from, chapter_to)
    return queries.notes(conn, f, page, size)


@app.get("/api/persons")
def persons(conn: Conn, q: str | None = None, limit: int = 100) -> list[queries.PersonBrief]:
    return queries.persons(conn, q, limit)


@app.get("/api/persons/{name}")
def person(conn: Conn, name: str) -> queries.Person:
    found = queries.person(conn, name)
    if found is None:
        raise HTTPException(404, f"没有找到人物：{name}")
    return found


@app.get("/api/biographies", dependencies=[Depends(cache_catalog)])
def biographies(conn: Conn) -> list[queries.BiographyBrief]:
    return queries.biographies(conn)


@app.get("/api/biographies/{name}", dependencies=[Depends(cache_catalog)])
def biography(conn: Conn, name: str) -> queries.Biography:
    found = queries.biography(conn, name)
    if found is None:
        raise HTTPException(404, f"还没有写「{name}」的列传")
    return found


@app.get("/api/factions", dependencies=[Depends(cache_catalog)])
def factions(conn: Conn) -> list[queries.FactionBrief]:
    return queries.factions(conn)


@app.get("/api/factions/{name}", dependencies=[Depends(cache_catalog)])
def faction(conn: Conn, name: str) -> queries.Faction:
    found = queries.faction(conn, name)
    if found is None:
        raise HTTPException(404, f"还没有写「{name}」的势力志")
    return found


@app.get("/api/daolun", dependencies=[Depends(cache_catalog)])
def daolun(conn: Conn) -> queries.Daolun:
    """道统树和德的总表（手工定的那一层）。"""
    return queries.daolun(conn)


@app.get("/api/daolun/{name}", dependencies=[Depends(cache_catalog)])
def dao_entry(conn: Conn, name: str) -> queries.DaoEntry:
    found = queries.dao_entry(conn, name)
    if found is None:
        raise HTTPException(404, f"还没有写「{name}」的道论词条")
    return found


@app.get("/api/lineage")
def lineage(
    conn: Conn, request: Request, response: Response, review: bool = False
) -> lineage_q.Lineage:
    """公开接口始终返回完整世系骨架。review 只额外返回关系依据，限本机核对使用。"""
    response.headers["Cache-Control"] = "no-store" if review else CATALOG_CACHE
    local = not request.headers.get("x-real-ip") and (
        request.client is not None and request.client.host in ("127.0.0.1", "::1")
    )
    return lineage_q.lineage(conn, review=review and local)


@app.get("/api/timeline", dependencies=[Depends(cache_catalog)])
def timeline(conn: Conn) -> queries.Timeline:
    found = queries.timeline(conn)
    if found is None:
        raise HTTPException(404, "大事件线还没有定稿")
    return found
