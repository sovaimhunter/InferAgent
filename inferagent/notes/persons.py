"""笔记里的人物：已知人名、在一段文字里找人名、每条笔记关联哪些人。

已知人名：笔记的状态人名（state_person）和称呼判断出的身份（mention 的 identity）。prompt 规定
这两处写本名，但实际会混进别的东西，所以先整理（split_names）：
- 多人写在一起（"陈遥、林川"）→ 拆开
- 括号里的另一个名字（"顾行远（顾行舟）"）→ 两个都算
- 描述（"陈昭之妻"）、两个字的称呼（"阿叔"）、家族（"目标家族"）→ 不算人名

在文字里找人名（find_names）：长名字优先，已经匹配过的位置不再匹配（"陈雨川"不会再被算成
"陈雨"）。只认本名，"二哥""家主"这类称呼仍然交给模型判断。

用法：
    uv run python -m inferagent.notes.persons      给已经写好的笔记补上人物对应（可重复运行）
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

import psycopg

MIN_NAME = 2  # 人名至少几个字

_SPLIT = re.compile(r"[、，,/／]")
_PAREN = re.compile(r"[（(]([^（）()]*)[）)]")
_RELATION = re.compile(r"之(父|母|妻|夫|子|女|兄|弟|姐|妹)$")  # 陈昭之妻
_KINSHIP = re.compile(r"^.(叔|伯|哥|姐|弟|妹|爷|奶|婆|娘|舅|姨)$")  # 阿叔
_FAMILY = re.compile(r"^.家$")  # 目标家族


def is_name(text: str) -> bool:
    return len(text) >= MIN_NAME and not (
        _RELATION.search(text) or _KINSHIP.match(text) or _FAMILY.match(text)
    )


def split_names(raw: str | None) -> list[str]:
    """把一个人名字段整理成本名列表（见模块说明）。"""
    if not raw:
        return []
    names: list[str] = []
    for piece in _SPLIT.split(raw):
        names += [_PAREN.sub("", piece).strip(), *(x.strip() for x in _PAREN.findall(piece))]
    return [n for n in dict.fromkeys(names) if is_name(n)]


def find_names(text: str, names: Iterable[str]) -> Counter[str]:
    """text 里每个已知人名出现了几次。长名字优先，匹配过的位置不再匹配。"""
    ordered = sorted({n for n in names if len(n) >= MIN_NAME}, key=len, reverse=True)
    if not ordered:
        return Counter()
    pattern = re.compile("|".join(map(re.escape, ordered)))
    return Counter(m.group(0) for m in pattern.finditer(text))


def known_names(conn: psycopg.Connection, upto_block: int) -> set[str]:
    """第 upto_block 块（含）之前的笔记里出现过的本名。"""
    rows = conn.execute(
        """
        SELECT state_person FROM note_items
         WHERE block_no <= %(b)s AND state_person IS NOT NULL
        UNION
        SELECT m->>'identity' FROM note_items, jsonb_array_elements(mentions) m
         WHERE block_no <= %(b)s AND m->>'identity' IS NOT NULL
        """,
        {"b": upto_block},
    )
    return {name for (raw,) in rows for name in split_names(raw)}


def persons_of(
    state_person: str | None,
    mentions: list[dict],
    speaker_name: str | None,
    content: str,
    names: set[str],
) -> set[str]:
    """一条笔记关联的人：状态人名、称呼判断出的身份、说话人（只认已知人名）、正文里提到的已知人名。"""
    persons = set(split_names(state_person))
    for m in mentions:
        persons.update(split_names(m.get("identity")))
    persons.update(n for n in split_names(speaker_name) if n in names)
    persons.update(find_names(content, names))
    return persons


def link_block(conn: psycopg.Connection, block_no: int) -> int:
    """重写第 block_no 块每条笔记的人物对应（先删后写）。返回写了几行。"""
    names = known_names(conn, block_no)
    items = conn.execute(
        "SELECT id, state_person, mentions, speaker_name, content FROM note_items"
        " WHERE block_no = %s",
        (block_no,),
    ).fetchall()
    rows = [
        (note_id, person)
        for note_id, state_person, mentions, speaker, content in items
        for person in sorted(persons_of(state_person, mentions, speaker, content, names))
    ]
    rows += _link_earlier(conn, block_no, names - known_names(conn, block_no - 1), names)
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM note_persons WHERE note_id IN"
            " (SELECT id FROM note_items WHERE block_no = %s)",
            (block_no,),
        )
        cur.executemany(
            "INSERT INTO note_persons (note_id, person) VALUES (%s, %s) ON CONFLICT DO NOTHING",
            rows,
        )
    return len(rows)


def _link_earlier(
    conn: psycopg.Connection, block_no: int, new: set[str], names: set[str]
) -> list[tuple[int, str]]:
    """这一块让一些名字第一次成为已知人名：回头把前面提到这些名字的笔记也关联上。

    不然一个人在成为已知人名之前的笔记（往往正是交代他是谁的那几条）永远关联不上，
    卡片里"首次出场"会偏晚、档案会缺。这不会泄露后文：给第 n 块拼卡片时，只有第 n 块之前
    就已知的人才有卡片，补上的关联用的都是更早的笔记。
    （同一块重跑时，后面的块给它补的关联会跟着删掉；跑一次补数据命令就能补回来。）
    """
    if not new:
        return []
    earlier = conn.execute(
        "SELECT id, speaker_name, content FROM note_items"
        " WHERE block_no < %s AND (content LIKE ANY(%s) OR speaker_name LIKE ANY(%s))",
        (block_no, [f"%{n}%" for n in new], [f"%{n}%" for n in new]),
    ).fetchall()
    return [
        (note_id, person)
        for note_id, speaker, content in earlier
        for person in sorted(persons_of(None, [], speaker, content, names) & new)
    ]


def main() -> None:
    from inferagent.db import connect

    with connect() as conn:
        blocks = [r[0] for r in conn.execute("SELECT block_no FROM block_notes ORDER BY 1")]
        total = sum(link_block(conn, b) for b in blocks)
    print(f"给 {len(blocks)} 块笔记补上人物对应：{total} 行")


if __name__ == "__main__":
    main()
