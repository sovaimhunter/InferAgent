"""调试组 / 测试组分组：按类别×难度分层、固定种子，按题号稳定，新增题不改旧题分组。

题目是合成的（只用题号、类别、难度），类别题数照真实题集（14/22/12/5/6 左右）。
"""

import random

from inferagent.eval.groups import DEBUG, TEST, assign_groups
from inferagent.eval.questions import Question

DIFFICULTIES = ("易", "中", "难")


def bank(n: int, start: int = 1, seed: int = 0) -> list[Question]:
    """n 道合成题，题号从 q{start} 起；类别按真实比例，难度随机。"""
    rng = random.Random(seed)
    cats = [1] * 14 + [2] * 22 + [3] * 12 + [4] * 5 + [5] * 6
    out = []
    for i in range(n):
        out.append(
            Question(
                qid=f"q{start + i:02d}",
                text="",
                category=cats[(start + i - 1) % len(cats)] if n > 10 else rng.choice(cats),
                difficulty=rng.choice(DIFFICULTIES),
            )
        )
    return out


def test_same_qid_same_group_regardless_of_order():
    questions = bank(59)
    first = assign_groups(questions)
    shuffled = questions[:]
    random.Random(7).shuffle(shuffled)
    assert assign_groups(shuffled) == first
    assert assign_groups(questions) == first
    assert set(first.values()) == {DEBUG, TEST}


def test_new_questions_do_not_move_old_ones():
    old = bank(59)
    before = assign_groups(old)
    new = bank(8, start=60, seed=3)
    after = assign_groups(old + new)
    assert {q: after[q] for q in before} == before
    assert set(after) == set(before) | {q.qid for q in new}


def test_every_category_in_both_groups():
    for seed in range(20):
        rng = random.Random(seed)
        # 每类题数故意不均，最少的类只有 2 题
        counts = {1: 14, 2: 22, 3: 12, 4: 2, 5: 3}
        questions, n = [], 0
        for cat, k in counts.items():
            for _ in range(k):
                n += 1
                questions.append(
                    Question(
                        qid=f"q{n:02d}", text="", category=cat, difficulty=rng.choice(DIFFICULTIES)
                    )
                )
        rng.shuffle(questions)
        groups = assign_groups(questions)
        for cat in counts:
            got = {groups[q.qid] for q in questions if q.category == cat}
            assert got == {DEBUG, TEST}, (seed, cat, got)


def test_about_one_third_debug():
    groups = assign_groups(bank(59))
    debug = sum(g == DEBUG for g in groups.values())
    assert 16 <= debug <= 24  # 约 20 调试、约 40 测试
