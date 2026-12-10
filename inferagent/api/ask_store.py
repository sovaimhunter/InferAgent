"""问道的运行记录与会话历史。文件独立于小说数据库，更新书库时不用替换它。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from inferagent.settings import get_settings

TERMINAL = {"answer", "error"}
INTERRUPTED = {"type": "error", "message": "服务重启，这次查证已中断，请重新提问。"}
HISTORY_TURNS = 8
KEEP_RUNS = 30
TRIAL_LIMIT = 2


class TrialExhausted(Exception):
    pass


class AskStore:
    """部署使用单个 API 进程，进程重启后保留记录，并结束已失去执行者的任务。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    session TEXT NOT NULL,
                    question TEXT NOT NULL,
                    chapter INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                );
                CREATE INDEX IF NOT EXISTS runs_session ON runs(session);
                CREATE UNIQUE INDEX IF NOT EXISTS one_pending_run
                    ON runs(session) WHERE status = 'pending';
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_run ON events(run_id, id);
                CREATE TABLE IF NOT EXISTS trial_usage (
                    network TEXT PRIMARY KEY,
                    used INTEGER NOT NULL
                );
            """)
            for (run_id,) in db.execute("SELECT id FROM runs WHERE status = 'pending'").fetchall():
                self._append(db, run_id, INTERRUPTED)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path)
        try:
            with db:
                db.execute("PRAGMA foreign_keys = ON")
                yield db
        finally:
            db.close()

    def status(self, session: str, run_id: str) -> str | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT status FROM runs WHERE session = ? AND id = ?", (session, run_id)
            ).fetchone()
        return row[0] if row else None

    def pending(self, session: str) -> bool:
        with self.connect() as db:
            return (
                db.execute(
                    "SELECT 1 FROM runs WHERE session = ? AND status = 'pending'", (session,)
                ).fetchone()
                is not None
            )

    def trial_remaining(self, network: str) -> int:
        with self.connect() as db:
            row = db.execute(
                "SELECT used FROM trial_usage WHERE network = ?", (network,)
            ).fetchone()
        return TRIAL_LIMIT - row[0] if row else TRIAL_LIMIT

    def create(
        self,
        session: str,
        run_id: str,
        question: str,
        chapter: int,
        *,
        trial_network: str | None = None,
    ) -> None:
        with self.connect() as db:
            if trial_network is not None:
                debit = db.execute(
                    "INSERT INTO trial_usage (network, used) VALUES (?, 1)"
                    " ON CONFLICT(network) DO UPDATE SET used = used + 1 WHERE used < ?",
                    (trial_network, TRIAL_LIMIT),
                )
                if not debit.rowcount:
                    raise TrialExhausted
            db.execute(
                "INSERT INTO runs (id, session, question, chapter) VALUES (?, ?, ?, ?)",
                (run_id, session, question, chapter),
            )
            db.execute(
                "DELETE FROM runs WHERE rowid IN (SELECT rowid FROM runs WHERE session = ?"
                " ORDER BY rowid DESC LIMIT -1 OFFSET ?)",
                (session, KEEP_RUNS),
            )

    def append(self, run_id: str, event: dict) -> None:
        with self.connect() as db:
            self._append(db, run_id, event)

    @staticmethod
    def _append(db: sqlite3.Connection, run_id: str, event: dict) -> None:
        inserted = db.execute(
            "INSERT INTO events (run_id, payload)"
            " SELECT id, ? FROM runs WHERE id = ? AND status = 'pending'",
            (json.dumps(event, ensure_ascii=False), run_id),
        )
        if inserted.rowcount and event["type"] in TERMINAL:
            db.execute("UPDATE runs SET status = ? WHERE id = ?", (event["type"], run_id))

    def events(self, session: str, run_id: str, after: int) -> list[dict] | None:
        with self.connect() as db:
            if not db.execute(
                "SELECT 1 FROM runs WHERE session = ? AND id = ?", (session, run_id)
            ).fetchone():
                return None
            rows = db.execute(
                "SELECT id, payload FROM events WHERE run_id = ? AND id > ? ORDER BY id",
                (run_id, after),
            ).fetchall()
        return [{"id": seq, **json.loads(payload)} for seq, payload in rows]

    def history(self, session: str, chapter: int) -> list[tuple[str, str]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT r.question, (SELECT payload FROM events WHERE run_id = r.id"
                " ORDER BY id DESC LIMIT 1) FROM runs r"
                " WHERE r.session = ? AND r.status = 'answer' AND r.chapter <= ?"
                " ORDER BY r.rowid DESC LIMIT ?",
                (session, chapter, HISTORY_TURNS),
            ).fetchall()
        return [
            (question, json.loads(payload)["answer"][:2500]) for question, payload in reversed(rows)
        ]

    def clear(self, session: str) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM runs WHERE session = ?", (session,))


@lru_cache(maxsize=1)
def get_store() -> AskStore:
    return AskStore(get_settings().ask_db_path)
