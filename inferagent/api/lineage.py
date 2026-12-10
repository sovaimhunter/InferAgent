"""世系：把 kinship 表里的亲属关系排成目标家族的家族树（给网站画图）。

每个人分三种，网页上用不同的透明度区分：
    血脉   目标家族血脉（符合配置的姓氏、在树上有目标家族的父母，或是没有父母记载的祖先）    不透明
    嫁出   目标家族血脉的女儿、嫁给了外姓                                     75%
    配偶   娶进来、嫁进来或入赘的外姓人                                   50%

可指定族谱的起始人物。
过继的人画在嗣父名下，注明亲生父亲。
远支（只知道是某位祖先这一脉、中间几代没写）挂在祖先下面，中间画一个「几代未载」。
书里查不到写明的句子、照书友世系表补上的关系（source = 书友），网页上标「据书友整理」。
已采用（approved）和待核（pending）的关系都用于公开世系骨架；不采用（rejected）的关系不画。
review=True 只额外显示待核标记和依据，不决定树里有哪些人。
排法：每个血脉成员挂在父亲下面（没有父亲记载就挂在母亲下面），子女按第一次出场的章节排；
只知道是谁的兄弟、不知道父母的，挂到那位兄弟的父母下面；配偶画在本人旁边。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import psycopg

from inferagent.api.queries import Cited, cited_notes, person
from inferagent.api.realm import death_state, level_of, stage_name

from inferagent.settings import get_settings


def in_family(name: str) -> bool:
    surname = get_settings().lineage_surname
    return not surname or name.startswith(surname)
type Link = tuple[str, list[int], str, list[int], str]


@dataclass
class Spouse:
    name: str
    form: str  # 正妻 / 妾室 / 入赘 / 不明 / 夫家（目标家族女儿嫁出去的对象）
    note_ids: list[int]
    pids: list[int]  # 原文依据（只给段落号，网页显示成章节）
    status: str
    source: str  # 书 / 书友（书里查不到，据书友整理）


@dataclass
class Member:
    name: str
    role: str  # 血脉 / 嫁出
    sex: str  # 儿子 / 女儿 / 不明
    stage: str | None  # 笔记记到的最高修为
    dead: bool
    title: str | None  # 核实过的最新主要称号
    first_chapter: int | None
    parent_note_ids: list[int]  # 挂到父母下面的依据（笔记）
    parent_pids: list[int]  # 挂到父母下面的依据（原文段落号）
    parent_status: str | None  # 这层父子关系核对过没有（祖先为 None）
    parent_source: str | None  # 这层父子关系的来源：书 / 书友（据书友整理）
    via_sibling: str | None  # 父母不明、按兄弟姐妹挂上来的：是哪位兄弟
    adopted_from: str | None  # 过继来的：亲生父亲是谁（人挂在嗣父下面）
    gap: str | None  # 远支：挂在祖先下面，中间几代书里没写（「中间 1 代未载」「代数不明」）
    spouses: list[Spouse] = field(default_factory=list)
    children: list[Member] = field(default_factory=list)


@dataclass
class Lineage:
    roots: list[Member]
    members: int
    pending: int  # 树中待核的关系条数
    notes: dict[int, Cited]  # 关系依据的笔记（review 时才带）
    places: dict[int, str]  # 原文依据的段落号 → 「第几章第几段」（review 时才带，不带原文）


def _top_stage(
    conn: psycopg.Connection, name: str
) -> tuple[str | None, bool, str | None, int | None]:
    p = person(conn, name)
    if p is None:
        return None, False, None, None
    levels = [lv for s in p.states.get("修为", []) if (lv := level_of(s.value)) is not None]
    dead = death_state([s.value for s in p.states.get("生死", [])]) is not None
    stage = stage_name(max(levels)) if levels else None
    title = None
    if fact := p.facts.get("境界"):
        stage = fact.value or stage
    if fact := p.facts.get("生死"):
        dead = fact.value == "陨落" if fact.value else dead
    if fact := p.facts.get("身份"):
        title = fact.value
    return stage, dead, title, p.first_chapter


def lineage(conn: psycopg.Connection, review: bool = False) -> Lineage:
    rows = conn.execute(
        "SELECT kind, a, b, role, b_sex, note_ids, status, pids, source FROM kinship"
        " WHERE status = ANY(%s)",
        (["approved", "pending"],),
    ).fetchall()

    fathers: dict[str, Link] = {}
    mothers: dict[str, Link] = {}
    adopted: dict[str, Link] = {}  # 过继：子 → 嗣父
    descents: dict[str, tuple[Link, str]] = {}  # 远支：后人 → (祖先, 「中间几代未载」)
    sex: dict[str, str] = {}
    marriages: list[tuple[str, str, str, list[int], str, list[int], str]] = []
    siblings: list[tuple[str, str]] = []
    for kind, a, b, role, b_sex, ids, status, pids, source in rows:
        if kind == "parent" and role == "嗣父":
            adopted[b] = (a, ids, status, pids, source)
        elif kind == "parent":
            (fathers if role == "父亲" else mothers)[b] = (a, ids, status, pids, source)
            sex[a] = "儿子" if role == "父亲" else "女儿"
            if b_sex in ("儿子", "女儿"):
                sex[b] = b_sex
        elif kind == "descent":
            descents[b] = ((a, ids, status, pids, source), role)
        elif kind == "marriage":
            marriages.append((a, b, role, ids, status, pids, source))
            sex.setdefault(a, "儿子")
            sex.setdefault(b, "女儿")
        else:
            siblings.append((a, b))

    # 谁是目标家族血脉：符合配置的姓氏，而且（有目标家族父母，或者是没有父母记载的祖先）；
    # 嫁进来的目标姓氏媳妇（只以妻子身份出现、没有目标家族父母的）不算
    wives = {m[1] for m in marriages}
    people = set(fathers) | set(mothers) | set(adopted) | {x for pair in siblings for x in pair}
    people |= {p[0] for d in (fathers, mothers, adopted) for p in d.values()}
    people |= set(descents) | {link[0] for link, _ in descents.values()}
    people |= {m[0] for m in marriages} | wives

    def parent_of(name: str) -> Link | None:
        """挂在谁下面：过继的挂嗣父；否则挂目标家族那一方——一般是父亲，
        入赘的（父亲外姓、母亲是目标家族女儿）挂母亲；都不是目标家族人就按父亲、母亲的顺序。"""
        if name in adopted:
            return adopted[name]
        f, m = fathers.get(name), mothers.get(name)
        for p in (f, m):
            if p and in_family(p[0]):
                return p
        if f or m:
            return f or m
        # 父母都没记载，但知道是哪位祖先这一脉的：挂到祖先下面（中间画「几代未载」）
        return descents[name][0] if name in descents else None

    blood: set[str] = set()
    for name in people:
        if not in_family(name):
            continue
        p = parent_of(name)
        if (p and in_family(p[0])) or (not p and name not in wives):
            blood.add(name)

    # 父母不明、只知道是谁的兄弟姐妹：挂到那位兄弟姐妹的父母下面
    via: dict[str, str] = {}
    for a, b in siblings:
        for x, y in ((a, b), (b, a)):
            if x in blood and not parent_of(x) and parent_of(y) and x not in via:
                via[x] = y

    info = {n: _top_stage(conn, n) for n in blood}
    members: dict[str, Member] = {}
    for n in blood:
        stage, dead, title, first = info[n]
        p = parent_of(via.get(n, n))
        members[n] = Member(
            name=n,
            role="血脉",
            sex=sex.get(n, "不明"),
            stage=stage,
            dead=dead,
            title=title,
            first_chapter=first,
            parent_note_ids=p[1] if p and n not in via else [],
            parent_pids=p[3] if p and n not in via else [],
            parent_status=p[2] if p else None,
            parent_source=p[4] if p and n not in via else None,
            via_sibling=via.get(n),
            adopted_from=fathers[n][0] if n in adopted and n in fathers else None,
            gap=descents[n][1]
            if n in descents
            and n not in via
            and not any(n in d for d in (adopted, fathers, mothers))
            else None,
        )

    for husband, wife, form, ids, status, pids, source in marriages:
        if husband in members:
            members[husband].spouses.append(Spouse(wife, form, ids, pids, status, source))
        if wife in members:
            side = "入赘" if form == "入赘" else "夫家"
            members[wife].spouses.append(Spouse(husband, side, ids, pids, status, source))
            if form != "入赘" and not in_family(husband):
                members[wife].role = "嫁出"

    roots: list[Member] = []
    children: dict[str, list[Member]] = defaultdict(list)
    for n, m in members.items():
        p = parent_of(via.get(n, n))
        if p and p[0] in members:
            children[p[0]].append(m)
        else:
            roots.append(m)

    def order(ms: list[Member]) -> list[Member]:
        return sorted(ms, key=lambda m: (m.first_chapter or 10**6, m.name))

    for n, kids in children.items():
        members[n].children = order(kids)
    root = get_settings().lineage_root
    if root:
        main = members.get(root)
        roots = [main] if main else []

    def count(m: Member) -> int:
        return 1 + sum(count(c) for c in m.children)

    ids = {i for r in rows for i in r[5]} if review else set()
    pids = sorted({p for r in rows for p in r[7]}) if review else []
    places = (
        {
            pid: f"{chapter}第{idx}段"
            for pid, chapter, idx in conn.execute(
                "SELECT pid, chapter, idx FROM paragraphs WHERE pid = ANY(%s)", (pids,)
            )
        }
        if pids
        else {}
    )
    return Lineage(
        roots=order(roots),
        members=sum(count(root) for root in roots),
        pending=sum(1 for r in rows if r[6] == "pending"),
        notes=cited_notes(conn, ids) if ids else {},
        places=places,
    )
