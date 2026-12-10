"""写法：一篇词条用哪种写法、怎么交代来源。每种写法配自己的提示词和自己的来源检查（schema.source_problems）。

    史笔      分期小传（合成前的中间材料）：只有人物说法的，句子里写明「据某某说」。
    考证      主要活在别人口中的人物。没坐实的写「可能」「相传」，来源留在角标。
    角标交代  道论、势力志和大多数人物。没有争议的事照事实写，句子里不写「据某某说」；
              依据只有人物说法的句子带一个 why（二十字以内，为什么能照事实写），
              网页点开角标时和笔记一起显示。看法、推断、互相矛盾的说法进书中评价。

怎么选（choose_style）：
    道论、势力志用角标交代。
    人物再看来源：本人说话的笔记不到 OWN_MIN，而且别人口中多过旁白 → 考证；否则角标交代。
    「本人说得少」说明他很少亲自登场；「别人口中多过旁白」是保险：话少但作者一直在写他的人
    事迹多由旁白交代，不需要考证。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import psycopg

Style = Literal["史笔", "考证", "角标交代"]
Kind = Literal["person", "faction", "dao"]

OWN_MIN = 0.20  # 本人说话的笔记少于这个比例，才可能用考证写法


@dataclass
class Sources:
    """一篇词条材料的来源：旁白、本人、别人口中各几条。"""

    narrated: int
    own: int
    others: int

    @property
    def total(self) -> int:
        return self.narrated + self.own + self.others

    def text(self) -> str:
        n = self.total or 1
        return (
            f"本人 {self.own * 100 // n}%、旁白 {self.narrated * 100 // n}%、"
            f"别人口中 {self.others * 100 // n}%（共 {self.total} 条）"
        )


def person_sources(conn: psycopg.Connection, name: str) -> Sources:
    row = conn.execute(
        """
        SELECT count(*) FILTER (WHERE i.speaker_type = '旁白'),
               count(*) FILTER (WHERE i.speaker_type <> '旁白' AND i.speaker_name = %s),
               count(*) FILTER (WHERE i.speaker_type <> '旁白'
                                  AND i.speaker_name IS DISTINCT FROM %s)
          FROM note_items i JOIN note_persons p ON p.note_id = i.id
         WHERE p.person = %s
        """,
        (name, name, name),
    ).fetchone()
    return Sources(*row) if row else Sources(0, 0, 0)


def choose_style(kind: Kind, sources: Sources | None = None) -> tuple[Style, str]:
    """返回（写法, 为什么）。理由写进报告。"""
    if kind == "dao":
        return "角标交代", "道论讲设定，人物讲设定是作者借人物之口交代"
    if kind == "faction":
        return "角标交代", "势力志：没有争议的事照事实写，看法和矛盾的说法进书中评价"
    if sources is None or sources.total == 0:
        return "角标交代", "没有来源统计，按角标交代"
    own = sources.own / sources.total
    if own < OWN_MIN and sources.others > sources.narrated:
        return "考证", f"本人说话不到 {OWN_MIN:.0%}，且别人口中多过旁白：{sources.text()}"
    return "角标交代", sources.text()


def sections_of(kind: Kind, content: dict) -> dict[str, list[dict]]:
    """一篇词条的正文段落：键是网页上的段落位置（life.0 = 生平第一段）。"""
    if kind == "person":
        return {"summary": content["summary"]} | {
            f"life.{i}": p["sentences"] for i, p in enumerate(content["life"])
        }
    if kind == "faction":
        return (
            {"summary": content["summary"]}
            | {f"periods.{i}": p["sentences"] for i, p in enumerate(content["periods"])}
            | {k: content[k] for k in ("base", "legacy", "rules")}
        )
    return {k: content[k] for k in ("summary", "origin", "teachings", "events")}


def mark_style(conn: psycopg.Connection, kind: Kind, name: str, style: Style) -> None:
    """给已经存进 writeups 的一篇记上写法（去掉旧版的段首说明 leads）。"""
    conn.execute(
        "UPDATE writeups SET content = (content - 'leads') || jsonb_build_object('style', %s::text)"
        " WHERE kind = %s AND name = %s",
        (style, kind, name),
    )
