"""原文窗口的切法测试。"""

from inferagent.windows import make_windows


def paras(*lengths: int) -> list[tuple[int, str]]:
    """按给定字数造段落，段落号从 1 开始。"""
    return [(pid, "字" * n) for pid, n in enumerate(lengths, start=1)]


def ranges(windows) -> list[tuple[int, int]]:
    return [(w.first_pid, w.last_pid) for w in windows]


def test_windows_overlap() -> None:
    # 每段 4 字，窗口 10 字（够 3 段），步长 5 字（往后挪 2 段）
    windows = make_windows(paras(4, 4, 4, 4, 4, 4, 4), size=10, step=5)
    assert ranges(windows) == [(1, 3), (3, 5), (5, 7)]
    assert windows[0].text == "字字字字\n字字字字\n字字字字"


def test_every_paragraph_is_covered_and_neighbours_overlap() -> None:
    lengths = [35, 3, 80, 12, 200, 5, 41, 66, 9, 150, 30, 30, 30]
    windows = make_windows(paras(*lengths), size=100, step=50)
    covered = {pid for w in windows for pid in range(w.first_pid, w.last_pid + 1)}
    assert covered == set(range(1, len(lengths) + 1))
    for prev, nxt in zip(windows, windows[1:], strict=False):
        # 相邻窗口有重叠；只有上一个窗口只有一段时才可能不重叠
        assert nxt.first_pid <= prev.last_pid or prev.first_pid == prev.last_pid


def test_long_paragraph_is_its_own_window() -> None:
    assert ranges(make_windows(paras(5, 500, 5), size=100, step=50)) == [(1, 2), (2, 2), (3, 3)]


def test_empty_input() -> None:
    assert make_windows([]) == []
