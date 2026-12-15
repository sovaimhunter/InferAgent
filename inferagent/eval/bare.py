"""裸答：新题加进数据集时跑一次。同一个答题模型、不给任何工具答一次，裁判判「答得对不对」；
不查也答出八成（答得对不对 ≥ 0.8）的题，在数据集条目的元数据上打「模型本来就会」（model_knows）。

- 只跑元数据里还没有裸答结果的题；已跑过的不重跑，不再调模型。
- 答题或判分出错的题不写回，下次再跑；一题出错不影响别的题。
- 平时测评不跑裸答；测评同步数据集时保留已有的裸答结果和标签（见 experiment.item_metadata）。

元数据里写的：
    model_knows: true / false              「模型本来就会」
    bare: {answer, correctness, verdicts, model, judge_model, date}

用法（项目根目录；本机 Langfuse 要开着）：
    NO_PROXY=localhost,127.0.0.1 uv run python -m inferagent.eval.bare --dataset 问道冒烟

    先像测评一样把题目文件同步成数据集（名字以「冒烟」结尾只同步冒烟 3 题），再对还没跑过
    裸答的题各答一次。--answers / --candidates 指定题目文件，--concurrency 几题同时跑。
"""

from __future__ import annotations

import argparse
import datetime as dt
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langfuse.langchain import CallbackHandler

from inferagent.eval.judge import Judge, deepseek_judge
from inferagent.eval.questions import ANSWERS_FILE, CANDIDATES_FILE, Question
from inferagent.eval.score import has_rubric, judge_answer
from inferagent.notes.graph import LANGFUSE
from inferagent.notes.models import chat_model, model_name
from inferagent.prompts import render
from inferagent.settings import get_settings

KNOWN = "model_knows"  # 元数据里的「模型本来就会」
BARE = "bare"  # 元数据里的裸答结果
KNOWN_AT = 0.8  # 裸答「答得对不对」到八成就算模型本来就会：查阅只是在补边角料（用户定）

Answerer = Callable[[Question], str]  # 题目 → 不查资料的回答文字


@dataclass
class BareOutcome:
    qid: str
    status: str  # 已有 / 会 / 不会 / 没评分标准 / 失败
    metadata: dict | None = None  # 要写回条目的新元数据；None 表示不用写
    error: str = ""


def _one(q: Question, meta: dict, answer: Answerer, judge: Judge, stamp: dict) -> BareOutcome:
    if BARE in meta:
        return BareOutcome(q.qid, "已有")
    if not has_rubric(q):
        return BareOutcome(q.qid, "没评分标准")
    try:
        text = answer(q)
    except Exception as exc:  # noqa: BLE001  一题出错不影响别的题
        return BareOutcome(q.qid, "失败", error=f"答题出错：{type(exc).__name__}: {exc}"[:500])
    judged = judge_answer(q, {"answer": text}, judge)
    if judged["judge_failed"]:
        return BareOutcome(q.qid, "失败", error=f"判分失败：{judged['correctness_detail']}"[:500])
    score = judged["correctness"]
    known = score >= KNOWN_AT
    bare = {
        "answer": text,
        "correctness": score,
        "verdicts": judged["correctness_detail"],
        **stamp,
    }
    return BareOutcome(q.qid, "会" if known else "不会", {**meta, KNOWN: known, BARE: bare})


def bare_pass(
    entries: list[tuple[Question, dict]],
    answer: Answerer,
    judge: Judge,
    stamp: dict | None = None,
    concurrency: int = 1,
) -> list[BareOutcome]:
    """对还没裸答过的题各答一次并判分。entries 是 (题目, 条目现有元数据)；按原顺序返回结果。"""
    extra = stamp or {}
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [
            pool.submit(_one, q, dict(meta or {}), answer, judge, extra) for q, meta in entries
        ]
        return [f.result() for f in futures]


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def deepseek_answerer(callbacks: list[Any] | None = None) -> Answerer:
    """和网页问道同一个答题模型（NOTES_MODEL，走 DeepSeek 接口），只是不给工具、不给资料。"""
    key = get_settings().deepseek_api_key.get_secret_value()

    def answer(q: Question) -> str:
        config: Any = {
            "callbacks": callbacks or [],
            "metadata": {"langfuse_trace_name": f"裸答 {q.qid}", "langfuse_tags": ["eval-bare"]},
        }
        reply = chat_model(api_key=key).invoke(
            [HumanMessage(render("eval/bare", question=q.text))], config
        )
        return str(reply.content).strip()

    return answer


def main() -> None:
    from inferagent.eval.experiment import prepare_dataset, question_from_item

    parser = argparse.ArgumentParser(description="裸答：新题不给工具答一次，打「模型本来就会」")
    parser.add_argument("--dataset", required=True, help="Langfuse 数据集名")
    parser.add_argument("--smoke", action="store_true", help="只同步冒烟的 3 题")
    parser.add_argument("--answers", type=Path, default=ANSWERS_FILE)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES_FILE)
    parser.add_argument("--concurrency", type=int, default=3, help="几道题同时跑")
    args = parser.parse_args()
    if LANGFUSE is None:
        raise SystemExit(".env 没配 Langfuse（LANGFUSE_HOST / PUBLIC_KEY / SECRET_KEY）")
    if not get_settings().deepseek_api_key.get_secret_value():
        raise SystemExit(".env 没配 DEEPSEEK_API_KEY")

    prepare_dataset(LANGFUSE, args.dataset, args.answers, args.candidates, args.smoke)
    items = {(it.metadata or {}).get("qid"): it for it in LANGFUSE.get_dataset(args.dataset).items}
    entries = [(question_from_item(it), it.metadata or {}) for it in items.values()]
    todo = sum(BARE not in meta for _, meta in entries)
    print(f"数据集 {args.dataset}：{len(entries)} 题，其中 {todo} 题还没跑过裸答")

    callbacks = [CallbackHandler(public_key=get_settings().langfuse_public_key)]
    stamp = {
        "model": model_name(),
        "judge_model": get_settings().judge_model,
        "date": dt.date.today().isoformat(),
    }
    outcomes = bare_pass(
        entries,
        deepseek_answerer(callbacks),
        deepseek_judge(callbacks),
        stamp,
        args.concurrency,
    )
    for o in outcomes:
        if o.metadata is not None:
            it = items[o.qid]
            LANGFUSE.create_dataset_item(
                id=it.id,
                dataset_name=args.dataset,
                input=it.input,
                expected_output=it.expected_output,
                metadata=o.metadata,
            )
        score = f"，答得对不对 {o.metadata[BARE]['correctness']:.2f}" if o.metadata else ""
        print(f"  {o.qid}：{o.status}{score}{('，' + o.error) if o.error else ''}", flush=True)
    LANGFUSE.flush()
    count = {s: sum(o.status == s for o in outcomes) for s in ("会", "不会", "已有", "失败")}
    done = count["会"] + count["不会"]
    print(
        f"裸答 {done} 题：模型本来就会 {count['会']} 题、不会 {count['不会']} 题；"
        f"已有结果跳过 {count['已有']} 题；失败 {count['失败']} 题（下次再跑）"
    )


if __name__ == "__main__":
    main()
