"""Load an optional, user-curated chronology for event ordering."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import psycopg
from psycopg.types.json import Jsonb

from inferagent.db import connect
from inferagent.settings import get_settings

PRESENT = "正文"  # 其实是正文里发生的事
UNKNOWN = "待定"  # 放不进任何时代：列进报告给用户定，不硬塞


@dataclass
class Era:
    name: str
    track: str  # 并行时间线
    span: str  # 从什么起、到什么止
    note_ids: list[int]
    aliases: list[str] = field(default_factory=list)
    years: tuple[int | None, int | None] = (None, None)  # 约距正文多少年：（起，止）；不知道填 None
    doubt: str = ""


@dataclass
class Anchor:
    text: str  # 哪件事、距今多少年
    years: int  # 约距正文多少年（取下限）
    note_ids: list[int]


def load_framework() -> tuple[list[Era], list[Anchor]]:
    path = get_settings().chronology_path
    if path is None:
        return [], []
    config = json.loads(path.read_text(encoding="utf-8"))
    return [Era(**era) for era in config["eras"]], [Anchor(**a) for a in config.get("anchors", [])]


ERAS, ANCHORS = load_framework()
SEQ = {era.name: i for i, era in enumerate(ERAS)}


def era_names() -> list[str]:
    return [e.name for e in ERAS]


def framework_text() -> str:
    """写进 Agent 任务的时代框架：每个时代一行。"""
    lines = []
    for e in ERAS:
        alias = f"（又称 {'、'.join(e.aliases)}）" if e.aliases else ""
        doubt = f"；存疑：{e.doubt}" if e.doubt else ""
        lines.append(f"- {e.name}{alias}｜{e.track}｜{e.span}{doubt}")
    lines.append("")
    lines.append("年数锚点（约距正文）：")
    lines += [f"- {a.text}（笔记 #{', #'.join(map(str, a.note_ids))}）" for a in ANCHORS]
    return "\n".join(lines)


def seed(conn: psycopg.Connection) -> None:
    """框架写进数据库（writeups，kind = chrono），网页和报告从这里取。"""
    upto = conn.execute("SELECT coalesce(max(block_no), 0) FROM block_notes").fetchone()
    content = {"eras": [asdict(e) for e in ERAS], "anchors": [asdict(a) for a in ANCHORS]}
    conn.execute(
        """
        INSERT INTO writeups (kind, name, content, upto_block, model)
        VALUES ('chrono', '时代框架', %s, %s, '手工')
        ON CONFLICT (kind, name) DO UPDATE
          SET content = EXCLUDED.content, upto_block = EXCLUDED.upto_block, created_at = now()
        """,
        (Jsonb(content), upto[0] if upto else 0),
    )


def main() -> None:
    with connect() as conn:
        seed(conn)
        conn.commit()
    print(f"时代框架 {len(ERAS)} 个时代、{len(ANCHORS)} 个年数锚点已写进数据库")


if __name__ == "__main__":
    main()
