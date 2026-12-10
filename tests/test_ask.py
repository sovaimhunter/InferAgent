"""问道：流程的每一步翻译成页面事件；原文不出服务器；出错信息友好；频率限制。

用测试库（结束回滚），模型换成假的流程。PostgreSQL 没启动时跳过。
"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import psycopg
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage

from inferagent.api import ask
from inferagent.api.app import app
from inferagent.api.ask_store import INTERRUPTED, AskStore, TrialExhausted
from inferagent.notes.schema import BlockNotes
from inferagent.notes.store import save_notes

ORIGINAL = "这是原文段落，不能出现在页面上"


@pytest.fixture
def conn(test_conninfo: str, monkeypatch):
    with psycopg.connect(test_conninfo) as conn:
        conn.execute(
            f"""
            INSERT INTO paragraphs (pid, chapter, chapter_no, idx, text) VALUES
              (1, '第1章', 1, 1, '{ORIGINAL}'), (2, '第1章', 1, 2, '{ORIGINAL}');
            INSERT INTO blocks (block_no, first_pid, last_pid, chars) VALUES (1, 1, 2, 2);
            """
        )
        notes = {
            "summary": [{"text": "x", "pids": [1]}],
            "items": [
                {
                    "kind": "道论说法",
                    "content": "箓气有白、青两色",
                    "speaker_type": "旁白",
                    "speaker_name": None,
                    "mentions": [],
                    "state": None,
                    "pids": [1],
                }
            ],
        }
        save_notes(conn, 1, BlockNotes.model_validate(notes), [])
        note_id = conn.execute("SELECT id FROM note_items").fetchone()[0]  # type: ignore[index]

        class Borrowed:  # run() 里 with connect() as conn：借用测试连接，不关闭、不提交
            def __enter__(self):
                return conn

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(ask, "connect", lambda: Borrowed())
        monkeypatch.setattr(ask, "persons_in_question", lambda *a: [])
        conn.note_id = note_id  # type: ignore[attr-defined]
        yield conn
        conn.rollback()


class FakeGraph:
    def __init__(self, note_id: int) -> None:
        self.note_id = note_id

    def stream(self, inputs, config, stream_mode):
        assert config["configurable"]["api_key"] == "sk-test"
        yield {"prepare": {"cutoff_pid": 3, "messages": []}}
        calls = [
            {"name": "search_notes", "args": {"query": "箓气"}, "id": "a"},
            {"name": "read_paragraphs", "args": {"pids": [1, 2]}, "id": "b"},
        ]
        yield {"research": {"messages": [AIMessage("", tool_calls=calls)]}}
        yield {
            "lookup": {
                "messages": [
                    ToolMessage(
                        "笔记…",
                        tool_call_id="a",
                        name="search_notes",
                        artifact={"pids": [1], "note_ids": [self.note_id]},
                    ),
                    ToolMessage(
                        ORIGINAL,
                        tool_call_id="b",
                        name="read_paragraphs",
                        artifact={"pids": [1, 2], "note_ids": []},
                    ),
                ],
                "lookups": 2,
            }
        }
        yield {"research": {"messages": [AIMessage("资料够了")]}}  # 不再查，开始整理
        yield {"submit": {"attempts": 1, "messages": []}}
        prediction = {
            "answer": f"白、青两色 [n{self.note_id}, p1]，另见 [n999999]。",
            "confidence": "高",
            "gaps": "无",
            "reasons": [{"point": "旁白写了", "pids": [1], "note_ids": [self.note_id]}],
        }
        yield {"check": {"prediction": prediction, "problems": []}}


def test_events(conn, monkeypatch) -> None:
    monkeypatch.setattr(ask, "GRAPH", FakeGraph(conn.note_id))
    events = list(ask.run("箓气有几种颜色？", 1, "sk-test", threading.Event()))
    kinds = [e["type"] for e in events]
    assert kinds == ["start", "search", "search", "found", "writing", "answer"]
    assert events[1] == {"type": "search", "tool": "notes", "query": "箓气"}
    assert events[2]["places"] == ["第 1 章第 1 段", "第 1 章第 2 段"]
    assert events[3]["notes"][0]["content"] == "箓气有白、青两色"
    answer = events[-1]
    assert answer["reasons"][0]["places"] == ["第 1 章第 1 段"]
    assert answer["notes"][conn.note_id]["chapter"] == 1
    # 结论里的标记换成链接：笔记 → 角标序号，原文 → 只有章节；查不到的编号去掉
    n = conn.note_id
    assert answer["answer"] == f"白、青两色 [1](#cite-n{n})[2](#cite-p1)，另见 。"
    note, text = answer["cites"]
    assert note["note"]["content"] == "箓气有白、青两色"
    # 原文只给位置，外加从那段整理出的笔记
    assert text["place"] == "第 1 章第 1 段" and text["notes"][0]["id"] == n
    # 原文和 key 都不能出现在发给页面的任何事件里
    assert ORIGINAL not in repr(events) and "sk-test" not in repr(events)


def test_explicit_stop(conn, monkeypatch) -> None:
    monkeypatch.setattr(ask, "GRAPH", FakeGraph(conn.note_id))
    stop = threading.Event()
    stop.set()
    assert list(ask.run("问题", 1, "sk-test", stop)) == []


def test_friendly_errors() -> None:
    class Err(Exception):
        def __init__(self, status: int) -> None:
            self.status_code = status

    assert "key 无效" in ask._friendly(Err(401))
    assert "余额不足" in ask._friendly(Err(402))
    assert ask._friendly(RuntimeError("内部细节 sk-xxx")) == "回答过程中出错了，请稍后再试。"


def test_rate_limit(monkeypatch) -> None:
    monkeypatch.setattr(ask, "_recent", ask.defaultdict(ask.deque))
    for _ in range(ask.PER_HOUR):
        ask._check_rate("1.2.3.4")
    with pytest.raises(HTTPException):
        ask._check_rate("1.2.3.4")
    ask._check_rate("5.6.7.8")  # 别的 IP 不受影响
    ask._check_rate("1.2.3.4", "test")  # 测试连接单独计数，不占提问次数


@pytest.mark.parametrize(
    "url",
    [
        "http://api.deepseek.com",
        "https://127.0.0.1",
        "https://localhost:19530",
        "https://10.0.0.8/v1",
        "https://user:pw@api.deepseek.com",
        "ftp://x.com",
    ],
)
def test_base_url_cannot_point_inside(url: str) -> None:
    with pytest.raises(HTTPException):
        ask.check_base_url(url)


def test_public_base_url_is_kept(monkeypatch) -> None:
    monkeypatch.setattr(
        ask.socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, "", ("8.8.8.8", 443))]
    )
    assert ask.check_base_url(" https://api.deepseek.com/ ") == "https://api.deepseek.com"


class FakeResponse:
    def __init__(self, status: int, data: dict | None = None) -> None:
        self.status_code = status
        self.data = data or {}

    def json(self) -> dict:
        return self.data


@pytest.mark.parametrize(
    ("response", "ok", "says"),
    [
        (FakeResponse(200, {"data": [{"id": "deepseek-flash"}]}), True, "连接成功"),
        (FakeResponse(200, {"data": [{"id": "别的模型"}]}), False, "没有问答要用的模型"),
        (FakeResponse(401), False, "key 无效"),
        (FakeResponse(200, {"oops": 1}), False, "没有问答要用的模型"),
    ],
)
def test_connection(monkeypatch, response, ok, says) -> None:
    monkeypatch.setattr(ask, "_recent", ask.defaultdict(ask.deque))
    monkeypatch.setattr(ask, "model_name", lambda: "deepseek-flash")
    monkeypatch.setattr(ask.httpx, "get", lambda *a, **k: response)

    class Req:
        headers: dict = {}
        client = None

    result = ask.test_connection(ask.Probe(api_key="sk-test-key"), Req())  # type: ignore[arg-type]
    assert result["ok"] is ok and says in result["message"]


def test_lookup_limit_is_bounded() -> None:
    from pydantic import ValidationError

    base = {"question": "仙基是什么", "api_key": "sk-test-key"}
    assert ask.Ask(**base, max_lookups=150).max_lookups == 150
    for bad in (0, 5, 100000):
        with pytest.raises(ValidationError):
            ask.Ask(**base, max_lookups=bad)


def test_limit_is_passed_to_the_agent(conn, monkeypatch) -> None:
    seen = {}

    class Spy(FakeGraph):
        def stream(self, inputs, config, stream_mode):
            seen["max"] = config["configurable"]["max_lookups"]
            yield from super().stream(inputs, config, stream_mode)

    monkeypatch.setattr(ask, "GRAPH", Spy(conn.note_id))
    list(ask.run("问题", 1, "sk-test", threading.Event(), None, 150))
    assert seen["max"] == 150


def test_client_ip_ignores_forged_forwarded_for() -> None:
    class Req:
        def __init__(self, headers: dict) -> None:
            self.headers = headers
            self.client = type("C", (), {"host": "127.0.0.1"})()

    # 访客自己写的 X-Forwarded-For 不算：不然换个假 IP 就能绕过限频
    assert ask._client_ip(Req({"x-forwarded-for": "6.6.6.6"})) == "127.0.0.1"  # type: ignore[arg-type]
    assert ask._client_ip(Req({"x-real-ip": "1.2.3.4"})) == "1.2.3.4"  # type: ignore[arg-type]


def test_background_run_reconnect_and_session_memory(tmp_path, monkeypatch) -> None:
    store = AskStore(tmp_path / "ask.sqlite3")
    monkeypatch.setattr(ask, "get_store", lambda: store)
    monkeypatch.setattr(ask, "_prepare", lambda body, req: (body.chapter or 2, None))
    monkeypatch.setattr(ask, "_running", ask.asyncio.Semaphore(1))
    started, release = threading.Event(), threading.Event()
    inputs = []

    def fake_run(question, chapter, key, stop, base, limit, history):
        inputs.append((question, history))
        yield {"type": "start", "chapter": chapter, "persons": []}
        if question == "第一问":
            started.set()
            assert release.wait(5)
        if question == "停止测试":
            started.set()
            assert stop.wait(5)
        yield {"type": "answer", "answer": "回答：" + question}

    monkeypatch.setattr(ask, "run", fake_run)
    session = {"X-Ask-Session": str(uuid4())}
    stranger = {"X-Ask-Session": str(uuid4())}

    def submit(client, question, chapter=2, run_id=None, headers=session):
        run_id = run_id or str(uuid4())
        res = client.post(
            "/api/ask/runs",
            headers=headers,
            json={
                "run_id": run_id,
                "question": question,
                "chapter": chapter,
                "api_key": "sk-test-key",
            },
        )
        assert res.status_code == 202, res.text
        return f"/api/ask/runs/{run_id}"

    def completed(client, url, after=0, headers=session):
        for _ in range(100):
            res = client.get(url, params={"after": after}, headers=headers)
            assert res.status_code == 200, res.text
            result = res.json()
            if result["done"]:
                return result["events"]
            time.sleep(0.01)
        pytest.fail("后台任务未完成")

    with TestClient(app) as client:
        url = submit(client, "第一问")
        try:
            assert started.wait(5)
            first = client.get(url, headers=session).json()
            assert not first["done"]
            assert [event["type"] for event in first["events"]] == ["start"]
            assert client.get(url, headers=stranger).status_code == 404
            assert client.delete(url, headers=stranger).status_code == 404
            assert client.delete("/api/ask/session", headers=session).status_code == 409
            assert submit(client, "第一问", run_id=url.split("/")[-1]) == url
            queued = submit(client, "另一位读者", headers=stranger)
            waiting = client.get(queued, headers=stranger).json()
            assert not waiting["done"]
            assert [event["type"] for event in waiting["events"]] == ["queued"]
        finally:
            release.set()
        rest = completed(client, url, after=first["events"][-1]["id"])
        assert [event["type"] for event in rest] == ["answer"]
        events = completed(client, queued, headers=stranger)
        assert [event["type"] for event in events] == ["queued", "start", "answer"]
        assert "sk-test-key" not in repr(
            store.events(session["X-Ask-Session"], url.split("/")[-1], 0)
        )

        completed(client, submit(client, "接着追问"))
        assert inputs[-1] == ("接着追问", [("第一问", "回答：第一问")])
        completed(client, submit(client, "调低章节", chapter=1))
        assert inputs[-1] == ("调低章节", [])

        started.clear()
        stopping = submit(client, "停止测试")
        assert started.wait(5)
        assert client.delete(stopping, headers=session).status_code == 204
        assert completed(client, stopping)[-1]["message"] == "已停止。"

        assert client.delete("/api/ask/session", headers=session).status_code == 204
        assert client.get(url, headers=session).status_code == 404
        completed(client, submit(client, "清空后重问"))
        assert inputs[-1] == ("清空后重问", [])


def test_persisted_run_survives_restart(tmp_path) -> None:
    path = tmp_path / "ask.sqlite3"
    store = AskStore(path)
    store.create("session", "finished", "第一问", 2)
    store.append("finished", {"type": "answer", "answer": "第一答"})
    store.create("session", "unfinished", "下一问", 2)

    restarted = AskStore(path)
    assert restarted.history("session", 2) == [("第一问", "第一答")]
    events = restarted.events("session", "unfinished", 0)
    assert events is not None
    assert {k: v for k, v in events[-1].items() if k != "id"} == INTERRUPTED
    assert not restarted.pending("session")


def test_trial_quota_is_atomic_and_survives_clearing_or_restart(tmp_path) -> None:
    path = tmp_path / "ask.sqlite3"
    store = AskStore(path)

    def submit(index: int) -> bool:
        try:
            store.create(str(index), str(index), "试用问题", 2, trial_network="network-a")
        except TrialExhausted:
            return False
        return True

    with ThreadPoolExecutor(max_workers=6) as pool:
        accepted = list(pool.map(submit, range(6)))
    assert sum(accepted) == 2
    for index in range(6):
        store.clear(str(index))
    assert AskStore(path).trial_remaining("network-a") == 0
    assert store.trial_remaining("network-b") == 2


def test_trial_uses_site_key_and_ignores_forged_headers(tmp_path, monkeypatch) -> None:
    store = AskStore(tmp_path / "ask.sqlite3")
    monkeypatch.setattr(ask, "get_store", lambda: store)
    monkeypatch.setattr(ask, "_prepare", lambda body, req: (2, None))
    monkeypatch.setattr(ask, "_trial_key", lambda: "sk-site-test")
    monkeypatch.setattr(ask, "latest_chapter", lambda conn: 2)
    monkeypatch.setattr(ask, "connect", store.connect)
    monkeypatch.setattr(ask, "_running", ask.asyncio.Semaphore(2))
    calls = []

    def fake_run(question, chapter, key, stop, base, limit, history):
        calls.append((key, base, limit))
        yield {"type": "answer", "answer": "回答"}

    monkeypatch.setattr(ask, "run", fake_run)

    def submit(client, *, run_id=None, session=None, fake_ip="8.8.8.8", **fields):
        return client.post(
            "/api/ask/runs",
            headers={"X-Ask-Session": session or str(uuid4()), "X-Real-IP": fake_ip},
            json={"run_id": run_id or str(uuid4()), "question": "试用问题", **fields},
        )

    with TestClient(app, client=("2001:db8:1:2::8", 1234)) as client:
        info = client.get("/api/ask/info").json()
        assert info["trial_remaining"] == 2
        assert info["trial_max_lookups"] == 180
        assert submit(client, base_url="https://example.com").status_code == 400
        assert client.post("/api/ask", json={"question": "试用问题"}).status_code == 400
        run_id, session = str(uuid4()), str(uuid4())
        assert submit(client, run_id=run_id, session=session, max_lookups=300).status_code == 202
        assert submit(client, run_id=run_id, session=session).status_code == 202
        assert store.trial_remaining("2001:db8:1:2::/64") == 1
        assert submit(client, fake_ip="1.1.1.1").status_code == 202
        assert submit(client, fake_ip="9.9.9.9").status_code == 429
        assert submit(client, api_key="sk-personal").status_code == 202
        response = client.get("/api/ask/info")
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["trial_remaining"] == 0
        assert "sk-site-test" not in response.text
        for _ in range(100):
            if len(calls) == 3:
                break
            time.sleep(0.01)
        assert calls.count(("sk-site-test", None, ask.TRIAL_MAX_LOOKUPS)) == 2
        assert ("sk-personal", None, ask.WEB_MAX_LOOKUPS) in calls

    with TestClient(app, client=("2001:db8:1:2::9", 1234)) as client:
        assert client.get("/api/ask/info").json()["trial_remaining"] == 0
