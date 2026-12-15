"""展示网站用到的查询：笔记列表、人物列表、人物页。只读，不调用模型。

**只返回笔记（我们自己转述的话）和章节号，不返回原文。** 原文有版权，段落表只用来把段落号
换算成章节号。笔记的章节 = 它依据的第一个段落所在的章。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import psycopg

from inferagent.api.realm import death_state, level_of, stage_name
from inferagent.notes.context import STATE_LABELS
from inferagent.notes.persons import split_names

KINDS = [
    "道论说法",
    "人物变化",
    "人物档案",
    "往事历史",
    "法宝功法",
    "世界设定",
    "重要地点",
    "情节事件",
]
PAGE_SIZE = 50
MAX_PAGE_SIZE = 200

# 笔记 + 章节号 + 涉及的人物
_NOTE_COLUMNS = """
    i.id, i.kind, i.content, i.speaker_type, i.speaker_name,
    (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1]) AS chapter,
    COALESCE((SELECT array_agg(person ORDER BY person) FROM note_persons WHERE note_id = i.id),
             '{}') AS persons
"""


@dataclass
class Note:
    id: int
    kind: str
    content: str
    speaker_type: str
    speaker_name: str | None
    chapter: int | None
    persons: list[str]


@dataclass
class NotePage:
    total: int
    items: list[Note]


@dataclass
class NoteFilter:
    kinds: list[str] = field(default_factory=list)
    person: str | None = None
    q: str | None = None  # 关键词，在笔记内容和说话人里找
    chapter_from: int | None = None
    chapter_to: int | None = None


def _pid_bounds(conn: psycopg.Connection, f: NoteFilter) -> tuple[int | None, int | None]:
    """章节范围换算成段落号范围（先算好，比在每一行里算快得多）。"""
    lo = hi = None
    if f.chapter_from is not None:
        row = conn.execute(
            "SELECT min(pid) FROM paragraphs WHERE chapter_no >= %s", (f.chapter_from,)
        ).fetchone()
        lo = row[0] if row and row[0] is not None else 1 << 30  # 超出全书：什么也不返回
    if f.chapter_to is not None:
        row = conn.execute(
            "SELECT max(pid) FROM paragraphs WHERE chapter_no <= %s", (f.chapter_to,)
        ).fetchone()
        hi = row[0] if row and row[0] is not None else 0
    return lo, hi


def _where(f: NoteFilter, lo: int | None, hi: int | None) -> tuple[str, list]:
    clauses, params = ["TRUE"], []
    if f.kinds:
        clauses.append("i.kind = ANY(%s)")
        params.append(f.kinds)
    if f.person:
        clauses.append(
            "EXISTS (SELECT 1 FROM note_persons p WHERE p.note_id = i.id AND p.person = %s)"
        )
        params.append(f.person)
    if f.q:
        clauses.append("(i.content ILIKE %s OR i.speaker_name ILIKE %s)")
        like = "%" + f.q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        params += [like, like]
    if lo is not None:
        clauses.append("i.pids[1] >= %s")
        params.append(lo)
    if hi is not None:
        clauses.append("i.pids[1] <= %s")
        params.append(hi)
    return " AND ".join(clauses), params


def notes(
    conn: psycopg.Connection, f: NoteFilter, page: int = 1, size: int = PAGE_SIZE
) -> NotePage:
    """按条件筛笔记，按书里的先后排。page 从 1 开始。"""
    size = max(1, min(size, MAX_PAGE_SIZE))
    # where 只由 _where 里写死的片段拼成，用户给的值都走参数
    where, params = _where(f, *_pid_bounds(conn, f))
    count_sql = f"SELECT count(*) FROM note_items i WHERE {where}"
    total = conn.execute(count_sql, params).fetchone()  # type: ignore[arg-type]
    rows = conn.execute(
        f"SELECT {_NOTE_COLUMNS} FROM note_items i WHERE {where}"  # type: ignore[arg-type]
        " ORDER BY i.block_no, i.ordinal LIMIT %s OFFSET %s",
        [*params, size, (max(page, 1) - 1) * size],
    ).fetchall()
    return NotePage(total[0] if total else 0, [Note(*r) for r in rows])


@dataclass
class Overview:
    notes: int
    persons: int
    last_chapter: int | None  # 笔记目前写到第几章
    kinds: dict[str, int]


def overview(conn: psycopg.Connection) -> Overview:
    kinds = dict(conn.execute("SELECT kind, count(*) FROM note_items GROUP BY kind").fetchall())
    last = conn.execute(
        "SELECT p.chapter_no FROM blocks b JOIN paragraphs p ON p.pid = b.last_pid"
        " WHERE b.block_no = (SELECT max(block_no) FROM block_notes)"
    ).fetchone()
    persons = conn.execute("SELECT count(DISTINCT person) FROM note_persons").fetchone()
    return Overview(
        notes=sum(kinds.values()),
        persons=persons[0] if persons else 0,
        last_chapter=last[0] if last else None,
        kinds={k: kinds.get(k, 0) for k in KINDS},
    )


@dataclass
class PersonBrief:
    name: str
    notes: int
    first_chapter: int | None


def persons(conn: psycopg.Connection, q: str | None = None, limit: int = 100) -> list[PersonBrief]:
    """人物列表，按相关笔记多少排。"""
    rows = conn.execute(
        """
        SELECT p.person, count(*),
               (SELECT chapter_no FROM paragraphs WHERE pid = min(i.pids[1]))
          FROM note_persons p JOIN note_items i ON i.id = p.note_id
         WHERE %s::text IS NULL OR p.person LIKE '%%' || %s || '%%'
         GROUP BY p.person
         ORDER BY count(*) DESC, p.person
         LIMIT %s
        """,
        (q or None, q or None, max(1, min(limit, 1000))),
    ).fetchall()
    return [PersonBrief(*r) for r in rows]


@dataclass
class StateStep:
    value: str
    chapter: int | None
    note_id: int


@dataclass
class VerifiedFact:
    field: str
    value: str | None
    chapter: int | None
    verdict: str
    previous: str | None
    reason: str
    note_ids: list[int]
    pids: list[int]


@dataclass
class Person:
    name: str
    notes: int
    first_chapter: int | None
    last_chapter: int | None
    kinds: dict[str, int]
    # 状态时间线：修为 / 身份 / 生死 / 所在势力，每项按先后列出每次变化
    states: dict[str, list[StateStep]]
    # Agent 核实后的当前值；查不到时 value 为空，网页沿用上面的笔记时间线
    facts: dict[str, VerifiedFact] = field(default_factory=dict)


def verified_facts(conn: psycopg.Connection, name: str) -> dict[str, VerifiedFact]:
    rows = conn.execute(
        "SELECT field, value, chapter, verdict, previous, reason, note_ids, pids"
        " FROM person_facts WHERE name = %s ORDER BY field",
        (name,),
    ).fetchall()
    return {r[0]: VerifiedFact(*r) for r in rows}


def person(conn: psycopg.Connection, name: str) -> Person | None:
    rows = conn.execute(
        """
        SELECT i.id, i.kind, i.state_person, i.state_attribute, i.state_value,
               (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1])
          FROM note_persons p JOIN note_items i ON i.id = p.note_id
         WHERE p.person = %s
         ORDER BY i.block_no, i.ordinal
        """,
        (name,),
    ).fetchall()
    if not rows:
        return None
    kinds = {k: 0 for k in KINDS}
    states: dict[str, list[StateStep]] = {label: [] for label in STATE_LABELS.values()}
    for note_id, kind, state_person, attribute, value, chapter in rows:
        kinds[kind] = kinds.get(kind, 0) + 1
        # 状态要确实是这个人的（一条笔记可能涉及几个人，状态只属于其中一个）
        if attribute in STATE_LABELS and name in split_names(state_person):
            steps = states[STATE_LABELS[attribute]]
            if not steps or steps[-1].value != value:
                steps.append(StateStep(value, chapter, note_id))
    chapters = [r[5] for r in rows if r[5] is not None]
    return Person(
        name=name,
        notes=len(rows),
        first_chapter=min(chapters, default=None),
        last_chapter=max(chapters, default=None),
        kinds=kinds,
        states=states,
        facts=verified_facts(conn, name),
    )


# ---------------------------------------------------------------------------
# 列传（撰写 Agent 写的，存在 writeups 表）
# ---------------------------------------------------------------------------


@dataclass
class Cited:
    """人物介绍里一个角标指向的笔记：内容 + 章节 + 谁说的。"""

    id: int
    kind: str
    content: str
    speaker_type: str
    speaker_name: str | None
    chapter: int | None


@dataclass
class RealmStep:
    stage: str
    chapter: int | None  # 笔记第一次记到这一级的章节
    level: int | None = None  # None：笔记没记到的一整个大境界（只标"未记"，不编章节）
    kind: str = "stage"  # stage / unrecorded / death


@dataclass
class Biography:
    name: str
    epithet: str
    epithet_note_ids: list[int]
    summary: list[dict]  # 概述
    life: list[dict]  # 人物生平，每段 {sentences}
    appraisals: list[dict]  # 书中评价 {who, text, note_ids}
    relations: list[dict]
    notes: dict[int, Cited]
    places: dict[int, str]  # 原文依据：段落号 → 「第几章第几段」（不给原文）
    realm: list[RealmStep]  # 修行历程：记到的每一级 + 跳过的大境界 + 身陨
    top_stage: str | None  # 笔记记到的最高境界
    first_chapter: int | None
    last_chapter: int | None
    upto_chapter: int | None  # 写介绍时笔记读到第几章


@dataclass
class BiographyBrief:
    name: str
    epithet: str
    realm: str | None  # 最高到过的境界
    dead: bool


def _realm(conn: psycopg.Connection, name: str) -> tuple[list[RealmStep], str | None]:
    """按证据记录逐次达到的等级和生死状态。"""
    p = person(conn, name)
    if p is None:
        return [], None
    steps: list[RealmStep] = []
    top: int | None = None
    for s in p.states.get("修为", []):
        level = level_of(s.value)
        if level is None or (top is not None and level <= top):
            continue
        steps.append(RealmStep(stage_name(level), s.chapter, level))
        top = level
    life = p.states.get("生死", [])
    if (i := death_state([s.value for s in life])) is not None:
        steps.append(RealmStep(life[i].value, life[i].chapter, None, "death"))
    facts = p.facts
    realm = facts.get("境界")
    if realm and realm.value and (level := level_of(realm.value)) is not None:
        if top is None or level > top:
            steps.append(RealmStep(stage_name(level), realm.chapter, level))
        top = max(top or level, level)
    life_fact = facts.get("生死")
    if life_fact and life_fact.value:
        steps = [s for s in steps if s.kind != "death"]
        if life_fact.value == "陨落":
            steps.append(RealmStep("陨落", life_fact.chapter, None, "death"))
    return steps, stage_name(top) if top else None


def biography(conn: psycopg.Connection, name: str) -> Biography | None:
    row = conn.execute(
        "SELECT content, upto_block FROM writeups WHERE kind = 'person' AND name = %s", (name,)
    ).fetchone()
    if row is None:
        return None
    content, upto_block = row
    sentences = [*content["summary"], *(s for para in content["life"] for s in para["sentences"])]
    ids = {
        i
        for s in [*sentences, *content["appraisals"], *content["relations"]]
        for i in s["note_ids"]
    }
    ids |= set(content.get("epithet_note_ids", []))
    pids = {p for s in [*sentences, *content["appraisals"]] for p in s.get("pids", [])}
    notes = {
        r[0]: Cited(*r)
        for r in conn.execute(
            "SELECT i.id, i.kind, i.content, i.speaker_type, i.speaker_name,"
            " (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1])"
            " FROM note_items i WHERE i.id = ANY(%s)",
            (list(ids),),
        )
    }
    upto = conn.execute(
        "SELECT p.chapter_no FROM blocks b JOIN paragraphs p ON p.pid = b.last_pid"
        " WHERE b.block_no = %s",
        (upto_block,),
    ).fetchone()
    brief = person(conn, name)
    realm, top = _realm(conn, name)
    return Biography(
        name=name,
        epithet=content["epithet"],
        epithet_note_ids=content.get("epithet_note_ids", []),
        summary=content["summary"],
        life=content["life"],
        appraisals=content["appraisals"],
        relations=content["relations"],
        notes=notes,
        places=places(conn, pids),
        realm=realm,
        top_stage=top,
        first_chapter=brief.first_chapter if brief else None,
        last_chapter=brief.last_chapter if brief else None,
        upto_chapter=upto[0] if upto else None,
    )


def biographies(conn: psycopg.Connection) -> list[BiographyBrief]:
    rows = conn.execute(
        "SELECT name, content->>'epithet' FROM writeups WHERE kind = 'person' ORDER BY name"
    ).fetchall()
    out = []
    for name, epithet in rows:
        realm, top = _realm(conn, name)
        out.append(BiographyBrief(name, epithet, top, any(r.kind == "death" for r in realm)))
    return out


# ---------------------------------------------------------------------------
# 势力志（撰写 Agent 写的，存在 writeups 表，kind = faction）
# ---------------------------------------------------------------------------


@dataclass
class FactionBrief:
    name: str
    type: str  # 家族 / 宗门 / 道统
    epithet: str


@dataclass
class Faction:
    name: str
    type: str
    epithet: str
    epithet_note_ids: list[int]
    summary: list[dict]
    periods: list[dict]  # {title, sentences, chapters: [起, 止] | None}
    base: list[dict]
    legacy: list[dict]
    rules: list[dict]
    leaders: list[dict]  # {name, role, note_ids}
    relations: list[dict]  # {name, relation, note_ids}
    appraisals: list[dict]
    notes: dict[int, Cited]
    places: dict[int, str]  # 原文依据：段落号 → 「第几章第几段」（不给原文）
    upto_chapter: int | None


def places(conn: psycopg.Connection, pids: set[int]) -> dict[int, str]:
    """原文依据只给出处「第几章第几段」，不给原文（版权）。"""
    if not pids:
        return {}
    return {
        pid: f"{chapter}第{idx}段"
        for pid, chapter, idx in conn.execute(
            "SELECT pid, chapter, idx FROM paragraphs WHERE pid = ANY(%s)", (sorted(pids),)
        )
    }


def cited_notes(conn: psycopg.Connection, ids: set[int]) -> dict[int, Cited]:
    return {
        r[0]: Cited(*r)
        for r in conn.execute(
            "SELECT i.id, i.kind, i.content, i.speaker_type, i.speaker_name,"
            " (SELECT chapter_no FROM paragraphs WHERE pid = i.pids[1])"
            " FROM note_items i WHERE i.id = ANY(%s)",
            (list(ids),),
        )
    }


def block_chapter(conn: psycopg.Connection, block_no: int) -> int | None:
    row = conn.execute(
        "SELECT p.chapter_no FROM blocks b JOIN paragraphs p ON p.pid = b.last_pid"
        " WHERE b.block_no = %s",
        (block_no,),
    ).fetchone()
    return row[0] if row else None


def faction(conn: psycopg.Connection, name: str) -> Faction | None:
    row = conn.execute(
        "SELECT content, upto_block FROM writeups WHERE kind = 'faction' AND name = %s", (name,)
    ).fetchone()
    if row is None:
        return None
    c, upto_block = row
    sentences = [
        *c["summary"],
        *(s for p in c["periods"] for s in p["sentences"]),
        *c["base"],
        *c["legacy"],
        *c["rules"],
        *c["leaders"],
        *c["relations"],
        *c["appraisals"],
    ]
    ids = {i for s in sentences for i in s["note_ids"]} | set(c["epithet_note_ids"])
    pids = {p for s in sentences for p in s.get("pids", [])}
    return Faction(
        name=name,
        type=c.get("type", ""),
        epithet=c["epithet"],
        epithet_note_ids=c["epithet_note_ids"],
        summary=c["summary"],
        periods=c["periods"],
        base=c["base"],
        legacy=c["legacy"],
        rules=c["rules"],
        leaders=c["leaders"],
        relations=c["relations"],
        appraisals=c["appraisals"],
        notes=cited_notes(conn, ids),
        places=places(conn, pids),
        upto_chapter=block_chapter(conn, upto_block),
    )


def factions(conn: psycopg.Connection) -> list[FactionBrief]:
    rows = conn.execute(
        "SELECT name, content->>'type', content->>'epithet' FROM writeups"
        " WHERE kind = 'faction' ORDER BY name"
    ).fetchall()
    return [FactionBrief(*r) for r in rows]


# ---------------------------------------------------------------------------
# 设定索引和传承关系。
# 树是手工按笔记定的（inferagent/write/daotong.py），这里只读 curated 的词头。
# ---------------------------------------------------------------------------


@dataclass
class DaoNode:
    name: str
    type: str  # 道统 / 德 / 势力
    parent: str | None
    family: str | None
    doubt: str | None  # 存疑：书里另有说法、或只是人物推测
    aliases: list[str]
    note_ids: list[int]  # 上承的依据
    note_count: int
    writeup: bool  # 已经写成势力志
    entry: bool  # 已经写成道论词条


@dataclass
class Daolun:
    nodes: list[DaoNode]
    notes: dict[int, Cited]


def daolun(conn: psycopg.Connection) -> Daolun:
    rows = conn.execute(
        "SELECT h.name, h.type, h.parent, h.family, h.doubt, h.aliases, h.parent_note_ids,"
        "       h.note_count,"
        "       EXISTS (SELECT 1 FROM writeups w WHERE w.kind = 'faction' AND w.name = h.name),"
        "       EXISTS (SELECT 1 FROM writeups w WHERE w.kind = 'dao' AND w.name = h.name)"
        "  FROM headwords h WHERE h.curated ORDER BY h.note_count DESC, h.name"
    ).fetchall()
    nodes = [DaoNode(*r) for r in rows]
    ids = {i for n in nodes for i in n.note_ids}
    ids |= {int(i) for n in nodes for i in re.findall(r"#(\d+)", n.doubt or "")}  # 存疑里引的笔记
    return Daolun(nodes=nodes, notes=cited_notes(conn, ids))


@dataclass
class DaoEntry:
    """道论词条（撰写 Agent 写的，writeups 表 kind = dao）。结构见 inferagent/write/schema.py。"""

    name: str
    epithet: str
    epithet_note_ids: list[int]
    summary: list[dict]
    origin: list[dict]
    teachings: list[dict]
    events: list[dict]
    holders: list[dict]  # {name, role, note_ids}
    sayings: list[dict]  # {who, text, note_ids, pids}
    related: list[dict]  # {name, relation, note_ids}
    notes: dict[int, Cited]
    places: dict[int, str]
    upto_chapter: int | None


def dao_entry(conn: psycopg.Connection, name: str) -> DaoEntry | None:
    row = conn.execute(
        "SELECT content, upto_block FROM writeups WHERE kind = 'dao' AND name = %s", (name,)
    ).fetchone()
    if row is None:
        return None
    c, upto_block = row
    sentences = [
        *c["summary"],
        *c["origin"],
        *c["teachings"],
        *c["events"],
        *c["holders"],
        *c["sayings"],
        *c["related"],
    ]
    ids = {i for s in sentences for i in s["note_ids"]} | set(c["epithet_note_ids"])
    pids = {p for s in sentences for p in s.get("pids", [])}
    return DaoEntry(
        name=name,
        epithet=c["epithet"],
        epithet_note_ids=c["epithet_note_ids"],
        summary=c["summary"],
        origin=c["origin"],
        teachings=c["teachings"],
        events=c["events"],
        holders=c["holders"],
        sayings=c["sayings"],
        related=c["related"],
        notes=cited_notes(conn, ids),
        places=places(conn, pids),
        upto_chapter=block_chapter(conn, upto_block),
    )


EVENT_FIELDS = (
    "id", "text", "kind", "who", "note_ids", "pids", "chapter", "source", "tier",
    "ago", "after_text", "doubt", "merged", "added",
)  # fmt: skip


@dataclass
class Timeline:
    events: list[dict]  # 已排好先后：先往事（正文以前），后正文
    links: dict[str, str]  # 涉及的名字 → 站内页面（有列传、势力志、道论词条的才有）
    notes: dict[int, Cited]
    places: dict[int, str]
    upto_chapter: int | None


def timeline(conn: psycopg.Connection) -> Timeline | None:
    row = conn.execute(
        "SELECT content, upto_block FROM writeups WHERE kind = 'timeline' AND name = '大事件线'"
    ).fetchone()
    if row is None:
        return None
    content, upto_block = row
    events = [
        {k: e.get(k) for k in EVENT_FIELDS}
        | {"source": "往事" if e.get("source") == "往事" else "正文"}
        | {"era": (e.get("coord") or {}).get("era")}
        for e in content["events"]
    ]
    pages = {
        (kind, name)
        for kind, name in conn.execute(
            "SELECT kind, name FROM writeups WHERE kind IN ('person', 'faction', 'dao')"
        )
    }
    base = {
        "person": "/biography/",
        "faction": "/factions/",
        "dao": "/daolun/",
    }
    links = {}
    for name in {w for e in events for w in e["who"] or []}:
        for kind, key in (
            ("person", name),
            ("faction", name),
            ("dao", name),
        ):
            if (kind, key) in pages:
                links[name] = base[kind] + key
                break
    ids: set[int] = {i for e in content["events"] for i in e.get("note_ids") or []}
    pids: set[int] = {p for e in content["events"] for p in e.get("pids") or []}
    return Timeline(
        events=events,
        links=links,
        notes=cited_notes(conn, ids),
        places=places(conn, pids),
        upto_chapter=block_chapter(conn, upto_block),
    )
