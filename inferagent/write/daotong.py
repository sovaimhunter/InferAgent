"""Import a user-curated term hierarchy and its evidence references."""

from __future__ import annotations

from dataclasses import dataclass, field

import psycopg

from inferagent.db import connect


@dataclass
class Node:
    name: str
    type: str  # 道统 / 德 / 势力
    parent: str | None = None
    note_ids: list[int] = field(default_factory=list)  # 上承的依据
    family: str | None = None  # 只有德：可选分类
    doubt: str | None = None
    reason: str | None = None  # 词头表里还没有这个词头时，新建用的理由


LINEAGES: list[Node] = []
VIRTUES: list[Node] = []
FACTIONS: list[Node] = []
MERGES: list[tuple[str, str]] = []
TREE = [*LINEAGES, *VIRTUES, *FACTIONS]


def apply(conn: psycopg.Connection) -> list[str]:
    """把树写进词头表，返回做了什么（打印用）。可以重复跑。"""
    upto = conn.execute("SELECT max(block_no) FROM block_notes").fetchone()
    upto_block = upto[0] if upto and upto[0] else 0
    done = []
    for keep, gone in MERGES:
        row = conn.execute("DELETE FROM headwords WHERE name = %s RETURNING aliases", (gone,))
        old = row.fetchone()
        if old is None:
            continue
        conn.execute(
            "UPDATE headwords SET aliases = ARRAY(SELECT DISTINCT unnest(aliases || %s))"
            " WHERE name = %s",
            ([gone, *old[0]], keep),
        )
        for name in [gone, *old[0]]:
            conn.execute(
                "INSERT INTO headword_names (name, headword) VALUES (%s, %s)"
                " ON CONFLICT (name) DO UPDATE SET headword = EXCLUDED.headword",
                (name, keep),
            )
        done.append(f"并入：{gone} → {keep}")

    for n in TREE:
        exists = conn.execute("SELECT 1 FROM headwords WHERE name = %s", (n.name,)).fetchone()
        if not exists:
            count = conn.execute(
                "SELECT count(*) FROM note_items WHERE content LIKE %s", (f"%{n.name}%",)
            ).fetchone()
            conn.execute(
                "INSERT INTO headwords (name, type, reason, note_ids, note_count, upto_block)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                (n.name, n.type, n.reason or "手工补入道统树", n.note_ids, count[0] if count else 0,
                 upto_block),
            )  # fmt: skip
            conn.execute(
                "INSERT INTO headword_names (name, headword) VALUES (%s, %s)"
                " ON CONFLICT (name) DO NOTHING",
                (n.name, n.name),
            )
            done.append(f"新加：{n.name}（{n.type}）")
        conn.execute(
            """
            UPDATE headwords SET type = %s, parent = %s, family = %s, parent_note_ids = %s,
                   doubt = %s, curated = true, status = 'approved'
             WHERE name = %s
            """,
            (n.type, n.parent, n.family, n.note_ids, n.doubt, n.name),
        )
    return done


def check_tree() -> list[str]:
    """上承必须指向树上的另一个节点（不能挂到不存在的名字上）。"""
    names = {n.name for n in TREE}
    return [
        f"{n.name} 的上承「{n.parent}」不在树上" for n in TREE if n.parent and n.parent not in names
    ]


def main() -> None:
    problems = check_tree()
    if problems:
        raise SystemExit("\n".join(problems))
    with connect() as conn:
        done = apply(conn)
        conn.commit()
    for line in done:
        print(line)
    counts = f"道统 {len(LINEAGES)}、德 {len(VIRTUES)}、势力 {len(FACTIONS)}"
    print(f"道统树写入 {len(TREE)} 个节点：{counts}")


if __name__ == "__main__":
    main()
