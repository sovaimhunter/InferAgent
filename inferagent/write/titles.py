"""Optional title and disambiguation overrides for a user corpus."""

TITLES: dict[str, str] = {}  # 本名 → 列传题名


def title_of(person: str) -> str:
    return TITLES.get(person, person)


def person_of(title: str) -> str:
    return next((p for p, t in TITLES.items() if t == title), title)


# 本名指不止一样东西时，写列传前告诉模型这一篇写谁、不写什么（附在任务末尾）
SCOPES: dict[str, str] = {}


def scope_of(person: str) -> str:
    """附在任务末尾的「这一篇写谁」；没有就是空字符串。"""
    text = SCOPES.get(person)
    return f"\n\n# 这一篇写谁\n\n{text}\n" if text else ""
