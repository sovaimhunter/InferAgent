"""把原文窗口和笔记写进 Milvus。

原文窗口在 Milvus 里的编号就是窗口第一段的段落号（窗口的起点严格递增，不会重复），
所以同一个窗口重算出来编号不变；写入是"有就覆盖"，重跑不会产生重复。
建到了哪里记在 PostgreSQL 的 vector_progress 表里，导入流水线用 index_raw_after 从那里接着建。

用法：
    uv run python -m inferagent.index_vectors raw --blocks 1-3              原文窗口（重建集合）
    uv run python -m inferagent.index_vectors raw --blocks 1-3 --size 500   换窗口大小
    uv run python -m inferagent.index_vectors notes --blocks 1-2            已有的笔记
    加 --model bge-m3 换向量模型；不加就用 .env 里的 EMBEDDING_MODEL

写笔记的流程里，每块存库后会自动调用 index_notes()，不需要手动跑 notes。
"""

from __future__ import annotations

import argparse
import time

import psycopg
from pymilvus import MilvusClient

from inferagent.db import connect
from inferagent.settings import get_settings
from inferagent.vectors import Record, client, collection_name, create_collection, insert
from inferagent.windows import WINDOW_SIZE, WINDOW_STEP, make_windows

BATCH = 512  # 每写这么多个窗口记一次进度：全书要建很久，中途断了下次从这里接着建


def block_range(conn: psycopg.Connection, first_block: int, last_block: int) -> tuple[int, int]:
    """第 first_block 到 last_block 块覆盖的段落范围 (first_pid, last_pid)。"""
    row = conn.execute(
        "SELECT min(first_pid), max(last_pid) FROM blocks WHERE block_no BETWEEN %s AND %s",
        (first_block, last_block),
    ).fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"没有第 {first_block}–{last_block} 块")
    return row[0], row[1]


def _save_progress(conn: psycopg.Connection, name: str, last_window_start: int) -> None:
    """记下建到了哪里，并立刻提交。

    不能用 conn.transaction()：调用方的连接前面查询时已经开了事务，transaction() 只会建一个
    保存点，要等整个建索引结束才提交，中途断了进度就丢了。
    """
    conn.execute(
        "INSERT INTO vector_progress (collection, last_window_start) VALUES (%s, %s)"
        " ON CONFLICT (collection)"
        " DO UPDATE SET last_window_start = EXCLUDED.last_window_start",
        (name, last_window_start),
    )
    conn.commit()


def _write_windows(
    conn: psycopg.Connection,
    mc: MilvusClient,
    model: str,
    name: str,
    paragraphs: list[tuple[int, str]],
    size: int,
    step: int,
) -> int:
    """把段落切成窗口写进集合，分批写、每批记一次进度。返回窗口数。"""
    windows = make_windows(paragraphs, size, step)
    records = [Record(w.first_pid, 0, w.first_pid, w.last_pid, w.text) for w in windows]
    for i in range(0, len(records), BATCH):
        batch = records[i : i + BATCH]
        insert(mc, name, model, batch)
        _save_progress(conn, name, batch[-1].id)
    mc.flush(name)
    return len(records)


def index_raw(
    conn: psycopg.Connection,
    mc: MilvusClient,
    model: str,
    blocks: tuple[int, int],
    size: int = WINDOW_SIZE,
    step: int = WINDOW_STEP,
) -> tuple[str, int, float]:
    """把指定块的原文切成窗口写进 Milvus（先删掉同名旧集合）。返回 (集合名, 窗口数, 秒数)。"""
    first_pid, last_pid = block_range(conn, *blocks)
    paragraphs = conn.execute(
        "SELECT pid, text FROM paragraphs WHERE pid BETWEEN %s AND %s ORDER BY pid",
        (first_pid, last_pid),
    ).fetchall()
    name = collection_name("raw", model, size)
    create_collection(mc, name, model, reset=True)
    started = time.perf_counter()
    count = _write_windows(conn, mc, model, name, paragraphs, size, step)
    return name, count, time.perf_counter() - started


def index_raw_after(
    conn: psycopg.Connection,
    mc: MilvusClient,
    model: str,
    size: int = WINDOW_SIZE,
    step: int = WINDOW_STEP,
) -> int:
    """从上次建到的位置接着建原文窗口，直到全书最后一段。返回这次写了几个窗口。

    从上次的最后一个窗口重新建起：书末的最后一个窗口当时可能不满 size 字，
    现在后面有了新段落，要把它补满，跨在新旧交界上的窗口也就建好了。
    集合不存在（首次，或被删了）就从第一段开始全部重建。
    """
    name = collection_name("raw", model, size)
    row = conn.execute(
        "SELECT last_window_start FROM vector_progress WHERE collection = %s", (name,)
    ).fetchone()
    if row is None or not mc.has_collection(name):
        create_collection(mc, name, model, reset=True)
        start = 1
    else:
        start = row[0]
        mc.delete(name, filter=f"id >= {int(start)}")
    paragraphs = conn.execute(
        "SELECT pid, text FROM paragraphs WHERE pid >= %s ORDER BY pid", (start,)
    ).fetchall()
    return _write_windows(conn, mc, model, name, paragraphs, size, step)


def refresh_windows(
    conn: psycopg.Connection, mc: MilvusClient, model: str, pids: list[int], size: int = WINDOW_SIZE
) -> int:
    """段落改了字（段落号不变）之后，重算包含这些段落的窗口：范围不变，只换原文和向量。"""
    name = collection_name("raw", model, size)
    if not pids or not mc.has_collection(name):
        return 0
    found: dict[int, tuple[int, int]] = {}
    for pid in sorted(set(pids)):
        for hit in mc.query(
            name,
            filter=f"first_pid <= {int(pid)} and last_pid >= {int(pid)}",
            output_fields=["id", "first_pid", "last_pid"],
        ):
            found[hit["id"]] = (hit["first_pid"], hit["last_pid"])
    records = []
    for window_id, (first, last) in sorted(found.items()):
        texts = conn.execute(
            "SELECT text FROM paragraphs WHERE pid BETWEEN %s AND %s ORDER BY pid", (first, last)
        ).fetchall()
        records.append(Record(window_id, 0, first, last, "\n".join(t for (t,) in texts)))
    insert(mc, name, model, records)
    mc.flush(name)
    return len(records)


def index_notes(conn: psycopg.Connection, mc: MilvusClient, model: str, block_no: int) -> int:
    """把第 block_no 块的笔记条目写进 Milvus。同一块重跑时先删掉旧的。返回条目数。"""
    name = collection_name("notes", model)
    create_collection(mc, name, model)
    mc.delete(name, filter=f"block_no == {int(block_no)}")
    rows = conn.execute(
        "SELECT id, content, pids FROM note_items WHERE block_no = %s ORDER BY ordinal",
        (block_no,),
    ).fetchall()
    records = [
        Record(id=item_id, block_no=block_no, first_pid=min(pids), last_pid=max(pids), text=text)
        for item_id, text, pids in rows
    ]
    insert(mc, name, model, records)
    return len(records)


def parse_blocks(text: str) -> tuple[int, int]:
    """ "1-3" → (1, 3)；"5" → (5, 5)"""
    first, _, last = text.partition("-")
    return int(first), int(last or first)


def main() -> None:
    parser = argparse.ArgumentParser(description="把原文窗口或笔记写进 Milvus")
    parser.add_argument("what", choices=["raw", "notes"])
    parser.add_argument("--blocks", required=True, help="块范围，例如 1-3")
    parser.add_argument("--model", default=get_settings().embedding_model)
    parser.add_argument("--size", type=int, default=WINDOW_SIZE, help="原文窗口字数")
    parser.add_argument("--step", type=int, default=WINDOW_STEP, help="原文窗口步长")
    args = parser.parse_args()
    blocks = parse_blocks(args.blocks)
    mc = client()

    with connect() as conn:
        if args.what == "raw":
            name, count, seconds = index_raw(conn, mc, args.model, blocks, args.size, args.step)
            print(f"{name}：{count} 个窗口，用时 {seconds:.1f} 秒（{count / seconds:.1f} 个/秒）")
        else:
            numbers = range(blocks[0], blocks[1] + 1)
            total = sum(index_notes(conn, mc, args.model, b) for b in numbers)
            print(f"{collection_name('notes', args.model)}：写入 {total} 条笔记")


if __name__ == "__main__":
    main()
