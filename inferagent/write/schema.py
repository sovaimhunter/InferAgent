"""人物介绍的结构，和代码检查。

体例参照百度百科的历史人物词条（概述 → 人物生平 → 历史评价 → 人际关系），
写法参照《史记》的"寓论断于序事"：叙述只写做了什么、发生了什么、说过什么，第三人称、站在外面写，
不进人物的心里，不夹作者的评语；对他的评价单独一栏，而且只收书中人物说过的，注明是谁说的。

每句话都要带依据的笔记编号，编号必须是这次给它的材料里的——编不出来的句子就不能写。
"""

from __future__ import annotations

import difflib
import re

from pydantic import BaseModel, Field

SUMMARY_CHARS = 200  # 概述最多几个字（百科的概述一般控制在 200 字以内）
LIFE_PARAGRAPHS = (1, 3)
LIFE_SENTENCES = 12  # 生平最多几句：再多就成了流水账
APPRAISALS = (0, 6)  # 角标交代把看法、推断都移到评价里，比原来多留两条
RELATIONS = (0, 8)

# 叙述里不该出现的：钻进人物心里的写法
_INNER = re.compile(r"心想|暗想|暗忖|暗道|心道|心中想|自忖|思忖|暗自")
# 引号、书名号、法宝名括号里的是原话或名字（如匾额「丹祀须听我」），不算叙述
_QUOTED = re.compile(r"「[^」]*」|“[^”]*”|『[^』]*』|‘[^’]*’|【[^】]*】|《[^》]*》")
# 依据全是人物说法的句子，要有表明来源的字眼（「据当事人说」「后人奉为」「号称」）
_ATTRIBUTED = re.compile(r"据|称|传|言|说|号|谓|奉|嘱|告|视为|认为|以为|看来|自述|自承|所记|口中")
_QUALIFIED = re.compile(
    r"可能|或许|大概|看来|似乎|或与|或是|有迹象|尚无定论|未能确定|未见确证|相传|传闻"
)
_SOURCE_LED = re.compile(
    r"^(?:据(?!现有|现存|所见|这些|后世|流传|线索|书中|多处)|"
    r"[^，。；：]{2,12}(?:所说|所述|所言|说|称|认为|推断|判断|转述|记得)[，：])"
)


class Sentence(BaseModel):
    text: str = Field(description="一句话，第三人称，用自己的话写，不要照抄笔记或原文")
    note_ids: list[int] = Field(
        description="这句话依据的笔记编号（材料里的「#编号」或查到的「笔记#编号」）；没有就填空列表"
    )
    pids: list[int] = Field(
        description="这句话依据的原文段落号（搜原文、读原文查到的「段落 编号」）；没有就填空列表。"
        "笔记编号和段落号至少要有一样"
    )
    why: str = Field(
        default="",
        description="依据只有书中人物说法（没有旁白、没有原文段落）的句子必填：二十字以内，"
        "说明为什么照事实写，例如「当事人自述，无旁证」「两位目击者说法一致」「规则由叙述者说明」；"
        "有旁白或原文依据的句子填空",
    )


class Paragraph(BaseModel):
    sentences: list[Sentence] = Field(description="这一段的句子")


class Appraisal(BaseModel):
    who: str = Field(description="谁说的（书中人物名，或「时人」「坊间」）")
    text: str = Field(description="他怎么评价此人，转述，一句话")
    note_ids: list[int] = Field(description="依据的笔记编号；没有就填空列表")
    pids: list[int] = Field(description="依据的原文段落号；没有就填空列表。两样至少有一样")


class Relation(BaseModel):
    name: str = Field(description="对方的名字（本名）")
    relation: str = Field(description="和此人的关系，两到六个字，例如「兄长」「师父」「宿敌」")
    note_ids: list[int] = Field(description="依据的笔记编号，至少一个")


class Biography(BaseModel):
    epithet: str = Field(description="一句话定位，二十字以内")
    epithet_note_ids: list[int] = Field(description="定位依据的笔记编号，至少一个")
    summary: list[Sentence] = Field(
        description="概述：身份、一生中最重要的事、结局，合计 200 字以内"
    )
    life: list[Paragraph] = Field(
        description="人物生平：按时间先后，只写决定他一生的几件事，一到三段"
    )
    appraisals: list[Appraisal] = Field(
        description="书中评价：书中人物对他的评价，注明是谁说的；没有就填空列表"
    )
    relations: list[Relation] = Field(description="最重要的几个人：亲属、师友、对手，按重要程度排")


def check_biography(
    b: Biography,
    material: dict[int, str],
    seen_pids: set[int] | frozenset[int] = frozenset(),
    *,
    style: str = "史笔",
) -> list[str]:
    """material：看到过的笔记编号 → 谁说的（旁白 / 对话 / 心理）；seen_pids：看到过的原文段落。
    style：史笔 / 考证（见 inferagent/write/style.py），决定来源怎么查。"""
    problems: list[str] = []

    def count(what: str, n: int, bounds: tuple[int, int]) -> None:
        if not bounds[0] <= n <= bounds[1]:
            problems.append(f"{what}要 {bounds[0]} 到 {bounds[1]} 条，现在 {n} 条")

    summary_chars = sum(len(s.text) for s in b.summary)
    if not b.summary or summary_chars > SUMMARY_CHARS:
        problems.append(f"概述要有，而且合计不超过 {SUMMARY_CHARS} 字，现在 {summary_chars} 字")
    count("生平段落", len(b.life), LIFE_PARAGRAPHS)
    life_sentences = [s for p in b.life for s in p.sentences]
    if len(life_sentences) > LIFE_SENTENCES:
        problems.append(
            f"生平一共 {len(life_sentences)} 句，最多 {LIFE_SENTENCES} 句：不是生平流水账，"
            "只留决定他一生的事"
        )
    count("书中评价", len(b.appraisals), APPRAISALS)
    count("主要关系", len(b.relations), RELATIONS)

    problems += narration_problems([*b.summary, *life_sentences])
    told = [*b.summary, *life_sentences]
    cited = [(b.epithet, b.epithet_note_ids)] + [(s.text, s.note_ids) for s in told]
    problems += source_problems(style, cited, material)
    if style == "角标交代":
        problems += why_problems(told, material)
    problems += evidence_problems(
        [(s.text, s.note_ids, s.pids) for s in told]
        + [(f"{a.who}的评价", a.note_ids, a.pids) for a in b.appraisals],
        material,
        seen_pids,
    )
    problems += id_problems(
        [(b.epithet, b.epithet_note_ids)]
        + [(f"{r.name}（{r.relation}）", r.note_ids) for r in b.relations],
        material,
    )
    return problems[:20]


# —— 人物介绍、势力志共用的检查 ——


def narration_problems(sentences: list[Sentence]) -> list[str]:
    """叙述要中立：第三人称，不进人物心里（引号里是人物原话，不算）。"""
    problems = []
    for s in sentences:
        bare = _QUOTED.sub("", s.text)
        if "我" in bare:
            problems.append(f"「{s.text[:20]}」用了第一人称，要用第三人称叙述")
        if _INNER.search(bare):
            problems.append(f"「{s.text[:20]}」写了人物的心理活动，叙述只写做了什么、说了什么")
    return problems


MAX_GUESSES = 3  # 角标交代：整篇最多几处「可能」（只留给模型自己把几条线索拼起来的推断）
_GUESS = re.compile(r"可能|或许|大概|似乎|或与|或是")
_INLINE_SOURCE = re.compile(
    r"相传|传闻|据说|据传|号称"
    r"|据[^，。；]{1,10}?(?:说|称|所说|所言|所述|转述|回忆|透露|所记|自述|口中)"
    r"|在[^，。；]{1,10}看来|认为|以为|推断"
)


def source_problems(
    style: str, cited: list[tuple[str, list[int]]], material: dict[int, str]
) -> list[str]:
    """来源怎么交代，按写法各查各的（写法见 inferagent/write/style.py）。"""
    if style == "考证":
        return research_problems(cited, material)
    if style == "角标交代":
        return corner_problems(cited)
    return hearsay_problems(cited, material)


WHY_CHARS = 20


def why_problems(sentences: list[Sentence], material: dict[int, str]) -> list[str]:
    """角标交代：依据只有人物说法的句子，要在 why 里说明为什么照事实写（网页点开角标时显示）。"""
    problems = []
    for s in sentences:
        known = [material[i] for i in s.note_ids if i in material]
        hearsay = bool(known) and not s.pids and "旁白" not in known
        why = s.why.strip()
        if hearsay and not why:
            problems.append(
                f"「{s.text[:20]}」的依据只有书中人物的说法，正文照事实写了，"
                f"要在 why 里用 {WHY_CHARS} 字以内说明为什么能这么写"
                "（谁说的、有没有旁证、几人说法一致）"
            )
        elif len(why) > WHY_CHARS:
            problems.append(f"「{s.text[:20]}」的 why 有 {len(why)} 字，最多 {WHY_CHARS} 字")
    return problems


def corner_problems(cited: list[tuple[str, list[int]]]) -> list[str]:
    """角标交代：句子里不交代来源（来源和理由在角标里）；「可能」只留给自己的推断，整篇有上限。"""
    problems = []
    guesses = 0
    for text, _ in cited:
        bare = _QUOTED.sub("", text)
        if _SOURCE_LED.search(bare) or _INLINE_SOURCE.search(bare):
            problems.append(
                f"「{text[:20]}」在句子里交代了来源（据某某说、相传、在某某看来、某某认为……）。"
                "没有争议的事照事实写，是谁说的、为什么照事实写，写进这句的 why；某人的看法、推断、"
                "互相矛盾的说法，移到评价（各家说法 / 书中评价）里，注明是谁说的"
            )
        guesses += len(_GUESS.findall(bare))
    if guesses > MAX_GUESSES:
        problems.append(
            f"全篇用了 {guesses} 处「可能」「或许」之类，最多 {MAX_GUESSES} 处："
            "书中人物说的设定照事实写，只有你自己把几条线索拼起来的推断才写「可能」"
        )
    return problems


def research_problems(cited: list[tuple[str, list[int]]], material: dict[int, str]) -> list[str]:
    """考证写法：以人物或事件开头，来源留在角标；只有人物说法的，用「可能」「相传」标出没坐实的。"""
    problems = []
    for text, ids in cited:
        bare = _QUOTED.sub("", text)
        known = [material[i] for i in ids if i in material]
        if _SOURCE_LED.search(bare):
            problems.append(f"「{text[:20]}」请以人物或事件开头，来源留在角标。")
        elif known and "旁白" not in known and not _QUALIFIED.search(bare):
            problems.append(
                f"「{text[:20]}」只有人物说法。请补查旁白，或以「可能」「相传」"
                "等措辞标出尚未坐实的部分，来源留在角标。"
            )
    return problems


def hearsay_problems(cited: list[tuple[str, list[int]]], material: dict[int, str]) -> list[str]:
    """依据全是人物说法（对话、心理）的，不能写成事实，要说明是谁说的。"""
    problems = []
    for text, ids in cited:
        known = [material[i] for i in ids if i in material]
        if known and "旁白" not in known and not _ATTRIBUTED.search(_QUOTED.sub("", text)):
            problems.append(
                f"「{text[:20]}」的依据全是书中人物的说法（对话或心理），不能写成事实，"
                "要写明是谁说的，例如「据某某说」「后人称」"
            )
    return problems


def id_problems(cited: list[tuple[str, list[int]]], material: dict[int, str]) -> list[str]:
    """每一处都要有依据编号，而且编号在这次给的材料里。"""
    problems = []
    for text, ids in cited:
        if not ids:
            problems.append(f"「{text[:20]}」没有依据编号")
        unknown = sorted(set(ids) - material.keys())
        if unknown:
            problems.append(f"「{text[:20]}」的编号 {unknown} 不在材料里")
    return problems


def evidence_problems(
    cited: list[tuple[str, list[int], list[int]]],
    material: dict[int, str],
    seen_pids: set[int] | frozenset[int],
) -> list[str]:
    """依据可以是笔记编号或原文段落号，至少一样；都必须是看到过的。"""
    problems = []
    for text, ids, pids in cited:
        if not ids and not pids:
            problems.append(f"「{text[:20]}」没有依据：笔记编号或原文段落号至少要有一样")
        unknown = sorted(set(ids) - material.keys())
        if unknown:
            problems.append(f"「{text[:20]}」的编号 {unknown} 不在材料里")
        unseen = sorted(set(pids) - seen_pids)
        if unseen:
            problems.append(f"「{text[:20]}」的段落 {unseen} 没有查到过，只能填查到过的段落号")
    return problems


# —— 势力志 ——
# 体例参照百度百科的门派、朝代、世家词条（概述 → 历史沿革分期 → 疆域/祖庭 → 武学/教义/家学
# → 历代掌门 → 关系），写法同人物介绍：寓论断于序事，评价只收书中人物说的。
# 各栏缺材料就留空，不硬凑；沿革每个时期的起止章节由代码按引用的笔记算，不让模型填。

FACTION_PERIODS = (1, 5)
FACTION_SENTENCES = 20  # 沿革最多几句
FACTION_SECTION = 5  # 根基、传承每栏最多几句
FACTION_RULES = 3
FACTION_LEADERS = 12
FACTION_RELATIONS = 8


class Period(BaseModel):
    title: str = Field(description="这个时期的名字，二到八个字，例如「创建初期」「北迁」「鼎盛」")
    sentences: list[Sentence] = Field(description="这个时期决定兴衰的几件事，按先后")


class Leader(BaseModel):
    name: str = Field(description="主事人的名字（本名）")
    role: str = Field(description="身份，例如「掌门」「家主」「宗主」「道主」「代掌门」")
    note_ids: list[int] = Field(description="依据的笔记编号，至少一个")


class Ally(BaseModel):
    name: str = Field(description="对方势力的名字")
    relation: str = Field(description="和本势力的关系，二到六个字，例如「姻亲」「附庸」「宿敌」")
    note_ids: list[int] = Field(description="依据的笔记编号，至少一个")


class Faction(BaseModel):
    epithet: str = Field(description="一句话定位，二十五字以内")
    epithet_note_ids: list[int] = Field(description="定位依据的笔记编号，至少一个")
    summary: list[Sentence] = Field(
        description="概述：来历、根据地、最盛时的样子、材料写到最后时的处境，合计 200 字以内"
    )
    periods: list[Period] = Field(description="沿革：分一到五个时期，按先后，只写决定兴衰的事")
    base: list[Sentence] = Field(description="根基：地盘、山门或祖地、下属的地方；没有就填空列表")
    legacy: list[Sentence] = Field(
        description="传承：宗门写功法道统，家族写家传功法和法宝，道统写修行要旨；没有就填空列表"
    )
    rules: list[Sentence] = Field(description="门规家训：只收材料里写到的；没有就填空列表")
    leaders: list[Leader] = Field(description="历代主事：掌门、家主、道主，按先后；没有就填空列表")
    relations: list[Ally] = Field(description="与其他势力：联姻、附庸、盟友、宿敌，按重要程度")
    appraisals: list[Appraisal] = Field(
        description="书中评价：书中人物对这个势力的评价，注明是谁说的；没有就填空列表"
    )


def check_faction(
    f: Faction,
    material: dict[int, str],
    seen_pids: set[int] | frozenset[int] = frozenset(),
    *,
    style: str = "史笔",
) -> list[str]:
    """material：看到过的笔记编号 → 谁说的（旁白 / 对话 / 心理）；seen_pids：看到过的原文段落。
    style：来源怎么查（见 inferagent/write/style.py）。"""
    problems: list[str] = []

    def count(what: str, n: int, bounds: tuple[int, int]) -> None:
        if not bounds[0] <= n <= bounds[1]:
            problems.append(f"{what}要 {bounds[0]} 到 {bounds[1]} 条，现在 {n} 条")

    summary_chars = sum(len(s.text) for s in f.summary)
    if not f.summary or summary_chars > SUMMARY_CHARS:
        problems.append(f"概述要有，而且合计不超过 {SUMMARY_CHARS} 字，现在 {summary_chars} 字")
    count("沿革时期", len(f.periods), FACTION_PERIODS)
    history = [s for p in f.periods for s in p.sentences]
    if len(history) > FACTION_SENTENCES:
        problems.append(
            f"沿革一共 {len(history)} 句，最多 {FACTION_SENTENCES} 句："
            "只留决定兴衰的事，不是大事年表"
        )
    for p in f.periods:
        if not p.sentences:
            problems.append(f"时期「{p.title}」没有内容")
    count("根基", len(f.base), (0, FACTION_SECTION))
    count("传承", len(f.legacy), (0, FACTION_SECTION))
    count("门规家训", len(f.rules), (0, FACTION_RULES))
    count("历代主事", len(f.leaders), (0, FACTION_LEADERS))
    count("与其他势力", len(f.relations), (0, FACTION_RELATIONS))
    count("书中评价", len(f.appraisals), APPRAISALS)

    narrated = [*f.summary, *history, *f.base, *f.legacy, *f.rules]
    problems += narration_problems(narrated)
    cited = [(f.epithet, f.epithet_note_ids)] + [(s.text, s.note_ids) for s in narrated]
    problems += source_problems(style, cited, material)
    if style == "角标交代":
        problems += why_problems(narrated, material)
    problems += evidence_problems(
        [(s.text, s.note_ids, s.pids) for s in narrated]
        + [(f"{a.who}的评价", a.note_ids, a.pids) for a in f.appraisals],
        material,
        seen_pids,
    )
    problems += id_problems(
        [(f.epithet, f.epithet_note_ids)]
        + [(f"{x.name}（{x.role}）", x.note_ids) for x in f.leaders]
        + [(f"{x.name}（{x.relation}）", x.note_ids) for x in f.relations],
        material,
    )
    return problems[:20]


# —— 分期小传（人物材料太长时，先按章节分期，每期写一份，再合成最终介绍）——
# 比最终介绍宽：这是给合成那一步用的中间材料，宁可多记，合成时再取舍。

PERIOD_SENTENCES = (1, 20)


class PeriodBio(BaseModel):
    sentences: list[Sentence] = Field(
        description="这一期里他做了什么、身份修为怎么变、和谁结下什么关系、结局（如果在这一期），"
        "按先后，最多 20 句，每句带依据"
    )


def check_period(
    p: PeriodBio, material: dict[int, str], seen_pids: set[int] | frozenset[int] = frozenset()
) -> list[str]:
    problems: list[str] = []
    lo, hi = PERIOD_SENTENCES
    if not lo <= len(p.sentences) <= hi:
        problems.append(f"小传要 {lo} 到 {hi} 句，现在 {len(p.sentences)} 句")
    problems += narration_problems(p.sentences)
    problems += hearsay_problems([(s.text, s.note_ids) for s in p.sentences], material)
    problems += evidence_problems(
        [(s.text, s.note_ids, s.pids) for s in p.sentences], material, seen_pids
    )
    return problems[:20]


# —— 道论词条（道统、德）——
# 体例参照百科的宗教、学派词条：
#   概述 → 位次与来历 → 要旨 → 书中要事 → 执掌与传人 → 各家说法 → 相关。
# 道统、德讲的是设定，用角标交代写法（corner_problems、why_problems；
# 写法怎么选见 inferagent/write/style.py）。
# 归属（属哪一家、承哪一支）是手工定的道统树，写在任务里给模型；代码再查正文有没有说反。

DAO_ORIGIN = 6  # 位次与来历最多几句
DAO_TEACHINGS = 6  # 要旨最多几句
DAO_EVENTS = 8  # 书中要事最多几句
DAO_HOLDERS = 10
DAO_SAYINGS = (0, 5)
DAO_RELATED = 8
class Holder(BaseModel):
    name: str = Field(description="人物名（本名）")
    role: str = Field(
        description="和这一道的关系，二到六个字，例如「执掌」「证得」「求取未成」「传人」"
    )
    note_ids: list[int] = Field(description="依据的笔记编号，至少一个")


class Related(BaseModel):
    name: str = Field(description="相关词条的名字，只能从任务里给的词头名单里选")
    relation: str = Field(description="和本条的关系，二到六个字，例如「同一类别」「上承」「相克」")
    note_ids: list[int] = Field(description="依据的笔记编号，至少一个")


class DaoEntry(BaseModel):
    epithet: str = Field(
        description="一句话定位，二十五字以内"
    )
    epithet_note_ids: list[int] = Field(description="定位依据的笔记编号，至少一个")
    summary: list[Sentence] = Field(
        description="概述：它是什么、属于哪一家、谁执掌、在书里为什么重要，合计 200 字以内"
    )
    origin: list[Sentence] = Field(
        description="位次与来历：在传承或分类中的位置、和同家其他几位的分别、从哪里来；最多 6 句"
    )
    teachings: list[Sentence] = Field(
        description="要旨：修它的特点、相关的神通仙基和功法；没有就填空列表，最多 6 句"
    )
    events: list[Sentence] = Field(
        description="书中要事：和它相关、改变过局面的事，按先后；没有就填空列表，最多 8 句"
    )
    holders: list[Holder] = Field(
        description="执掌与传人：证得、执掌、求取、修习它的人，按重要程度；没有就填空列表"
    )
    sayings: list[Appraisal] = Field(
        description="各家说法：书中人物对它的看法或互相矛盾的说法，注明是谁说的；最多 5 条"
    )
    related: list[Related] = Field(description="相关词条：只从给的词头名单里选，最多 8 个")


def tree_problems(
    texts: list[str], path: list[str], family: str | None, *, strict: bool = True
) -> list[str]:
    """正文说的归属不能和手工定的道统树相反（引号里的原话不算）。
    strict=False 时标了「可能」「相传」的句子也不算（考证写法）；角标交代一律从严。"""
    problems = []
    for text in texts:
        bare = _QUOTED.sub("", text)
        if not strict and _QUALIFIED.search(bare):
            continue
        if path:
            for match in re.finditer(r"(?:上承|源自|隶属)「([^」]+)」", bare):
                if match[1] not in path:
                    problems.append(f"「{text[:20]}」的归属与词头树不一致")
        if family:
            for match in re.finditer(r"归类为「([^」]+)」", bare):
                if match[1] != family:
                    problems.append(f"「{text[:20]}」的分类与词头树不一致")
    return problems


def check_dao(
    e: DaoEntry,
    material: dict[int, str],
    seen_pids: set[int] | frozenset[int] = frozenset(),
    *,
    path: list[str],
    family: str | None,
    headwords: set[str],
) -> list[str]:
    """path：道统树上从根到它自己；family：德属于哪一家；headwords：相关词条能选的名字。"""
    problems: list[str] = []

    def count(what: str, n: int, bounds: tuple[int, int]) -> None:
        if not bounds[0] <= n <= bounds[1]:
            problems.append(f"{what}要 {bounds[0]} 到 {bounds[1]} 条，现在 {n} 条")

    if len(e.epithet) > 25:
        problems.append(f"一句话定位最多 25 字，现在 {len(e.epithet)} 字")
    summary_chars = sum(len(s.text) for s in e.summary)
    if not e.summary or summary_chars > SUMMARY_CHARS:
        problems.append(f"概述要有，而且合计不超过 {SUMMARY_CHARS} 字，现在 {summary_chars} 字")
    count("位次与来历", len(e.origin), (0, DAO_ORIGIN))
    count("要旨", len(e.teachings), (0, DAO_TEACHINGS))
    count("书中要事", len(e.events), (0, DAO_EVENTS))
    count("执掌与传人", len(e.holders), (0, DAO_HOLDERS))
    count("各家说法", len(e.sayings), DAO_SAYINGS)
    count("相关词条", len(e.related), (0, DAO_RELATED))
    self_name = path[-1] if path else ""
    for r in e.related:
        if r.name == self_name:
            problems.append("相关词条不要列它自己")
        elif r.name not in headwords:
            problems.append(f"相关词条「{r.name}」不在词头名单里，只能从名单里选")

    told = [*e.summary, *e.origin, *e.teachings, *e.events]
    problems += narration_problems(told)
    problems += source_problems(
        "角标交代",
        [(e.epithet, e.epithet_note_ids)] + [(s.text, s.note_ids) for s in told],
        material,
    )
    problems += why_problems(told, material)
    problems += tree_problems([e.epithet, *(s.text for s in told)], path, family)
    problems += evidence_problems(
        [(s.text, s.note_ids, s.pids) for s in told]
        + [(f"{a.who}的说法", a.note_ids, a.pids) for a in e.sayings],
        material,
        seen_pids,
    )
    problems += id_problems(
        [(e.epithet, e.epithet_note_ids)]
        + [(f"{x.name}（{x.role}）", x.note_ids) for x in e.holders]
        + [(f"{x.name}（{x.relation}）", x.note_ids) for x in e.related],
        material,
    )
    return problems[:20]


def _similar(a: str, b: str) -> float:
    norm = re.compile(r"[\W_]+")
    return difflib.SequenceMatcher(None, norm.sub("", a), norm.sub("", b)).ratio()
