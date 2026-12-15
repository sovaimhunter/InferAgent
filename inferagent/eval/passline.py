"""Assess a run using independently chosen quality and cost thresholds."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from inferagent.eval.groups import TEST
from inferagent.settings import get_settings

MAX_DROP = 0.08
MIN_CORRECTNESS = 0.70
MIN_SUPPORT = 0.62
MAX_UNFINISHED = 1
MAX_COST = 0.30  # 元 / 题


@dataclass
class Check:
    name: str
    value: str
    line: str
    passed: bool


def check(results: list[dict], reference: tuple[str, float] | None = None) -> list[Check] | None:
    """results：每题的分数（带 group）。这次没跑测试组的题就返回 None（不判及格）。"""
    test = [r for r in results if r.get("group") == TEST]
    if not test:
        return None

    def avg(name: str) -> float | None:
        vals = [r[name] for r in test if r.get(name) is not None]
        return mean(vals) if vals else None

    def fmt(v: float | None, money: bool = False) -> str:
        if v is None:
            return "—"
        return f"¥{v:.2f}" if money else f"{v:.2f}"

    correctness, support, cost = avg("correctness"), avg("citation_support"), avg("cost")
    unfinished = sum(bool(r.get("unfinished")) for r in test)
    if reference is None and (score := get_settings().eval_reference_score) is not None:
        reference = ("配置的基线", score)
    checks = [
        Check(
            "答得对不对",
            fmt(correctness),
            f"≥ {MIN_CORRECTNESS:.2f}",
            correctness is not None and correctness >= MIN_CORRECTNESS,
        ),
        Check(
            "引用支撑",
            fmt(support),
            f"≥ {MIN_SUPPORT:.2f}",
            support is not None and support >= MIN_SUPPORT,
        ),
        Check("没答完", f"{unfinished} 题", f"≤ {MAX_UNFINISHED} 题", unfinished <= MAX_UNFINISHED),
        Check(
            "每题花费",
            fmt(cost, money=True),
            f"≤ ¥{MAX_COST:.2f}",
            cost is not None and cost <= MAX_COST,
        ),
    ]

    if reference is not None:
        ref_run, ref_value = reference
        checks.insert(1, Check(
            "答得对不对不退步",
            fmt(correctness),
            f"≥ {ref_value - MAX_DROP:.2f}（{ref_run} {ref_value:.2f} 减 {MAX_DROP}）",
            correctness is not None and correctness >= ref_value - MAX_DROP - 1e-9,
        ))
    return checks


def report(checks: list[Check] | None, count: int = 0) -> str:
    if checks is None:
        return "及格线：这次没跑测试组的题，不判及格（及格只看测试组）"
    ok = all(c.passed for c in checks)
    lines = [f"及格线（测试组 {count} 题）：{'及格' if ok else '不及格'}"]
    lines += [f"  {'✓' if c.passed else '✗'} {c.name} {c.value}（要求 {c.line}）" for c in checks]
    return "\n".join(lines)


def passed(checks: list[Check] | None) -> bool | None:
    return None if checks is None else all(c.passed for c in checks)
