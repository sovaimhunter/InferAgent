"""及格线：只看测试组，看平均；绝对线 + 不比上一个通过的版本退步太多。"""

from inferagent.eval.passline import check, passed, report


def _r(group: str, correctness: float, support: float = 0.7, cost: float = 0.2, unfinished=False):
    return {
        "group": group,
        "correctness": correctness,
        "citation_support": support,
        "cost": cost,
        "unfinished": unfinished,
    }


def test_only_test_group_counts() -> None:
    results = [_r("调试", 0.0), _r("调试", 0.0), _r("测试", 0.8), _r("测试", 0.8)]
    checks = check(results, ("基线", 0.74))
    assert passed(checks) is True  # 调试组 0 分不影响


def test_no_test_items_means_no_verdict() -> None:
    assert check([_r("调试", 1.0)]) is None
    assert passed(None) is None
    assert "不判及格" in report(None)


def test_each_line_can_fail() -> None:
    ref = ("基线", 0.74)
    assert not passed(check([_r("测试", 0.69)], ref))  # 低于 0.70
    assert not passed(check([_r("测试", 0.8, support=0.6)], ref))  # 引用支撑低于 0.62
    assert not passed(check([_r("测试", 0.8, cost=0.31)], ref))  # 每题花费超 ¥0.30
    two_unfinished = [_r("测试", 0.8, unfinished=True)] * 2 + [_r("测试", 0.8)]
    assert not passed(check(two_unfinished, ref))  # 没答完超过 1 题


def test_regression_against_reference() -> None:
    # 0.80 过了绝对线，但比上一个通过的版本 0.90 低了 0.10（> 0.08）
    checks = check([_r("测试", 0.80)], ("上一版", 0.90))
    assert checks is not None
    assert not passed(checks)
    assert [c.name for c in checks if not c.passed] == ["答得对不对不退步"]
    assert passed(check([_r("测试", 0.82)], ("上一版", 0.90)))  # 正好低 0.08 算过
    text = report(checks, 1)
    assert "不及格" in text and "✗ 答得对不对不退步" in text
