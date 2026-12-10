"""读取 prompts/ 下的 prompt 文件，用 ${变量} 填值。

prompt 只放在文件里、由 git 管理，代码里不写 prompt 文字。
"""

from __future__ import annotations

from string import Template

from inferagent.settings import PROJECT_ROOT

PROMPTS_DIR = PROJECT_ROOT / "prompts"


def render(name: str, **values: object) -> str:
    """render("notes/block", previous=..., ...)；变量缺了会直接报错。"""
    template = Template((PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8"))
    return template.substitute({k: str(v) for k, v in values.items()})
