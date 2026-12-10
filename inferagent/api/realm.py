"""Parse numeric progression labels and track changes in life status."""

from __future__ import annotations

import re


def level_of(text: str) -> int | None:
    """Accept explicitly recorded numeric progression levels."""
    match = re.fullmatch(r"(?:等级|层级|Level)\s*(\d+)", text.strip(), re.IGNORECASE)
    return int(match[1]) if match and int(match[1]) > 0 else None


def stage_name(level: int) -> str:
    return f"等级 {level}"


# ---- 生死 ----
# 笔记的「生死」状态不只记死：还有「受伤」「伤愈出关」「寿元将尽」「被封锁」「出生」。
# 只有明说死了的才算死；传闻（「据某某听闻」）不算；后面又「复生」「获释」的以最后一条为准。
_DEATH = re.compile(
    r"陨落|身死|身陨|身亡|坐化|战死|去世|殒命|丧命|身谢天地|灰飞烟灭|神形俱灭|形神俱灭|自刎|已死|^死"
)
# 传闻、没死成、快要死：都不算
_NOT_DEAD = re.compile(
    r"据|听闻|传言|传闻|宣称|自述|疑|假死|诈死|未死|不死|未真|未陨|生死不明|不知所踪"
    r"|差点|险些|几乎|将|恐|不过几日"
)
_REVIVE = re.compile(r"复生|复活|重生|转世|获释|救回|还魂")


def death_state(values: list[str]) -> int | None:
    """一个人的生死状态（按先后），返回算作身陨的那一条的下标；没死返回 None。"""
    dead: int | None = None
    for i, v in enumerate(values):
        if _DEATH.search(v) and not _NOT_DEAD.search(v):
            dead = i
        elif _REVIVE.search(v):
            dead = None
    return dead
