"""稳定性：在选定的题上，问道把同一题各答两遍，两次「答得对不对」差多少。

单独的命令，平时测评不跑（一题答两遍，花两倍答题的钱）。每道题是实验里的一个条目，两遍答题都在
这道题的 trace 下面；裁判（答得对不对，deepseek-v4-pro）每遍判一次。写进 Langfuse 的分数：
- correctness_diff：|第 1 遍 − 第 2 遍| 的 correctness，0–1，越小越稳。任一遍没答完或判分失败
  时没有这个分（comment 里写明哪一遍怎么了）。comment 写两遍各自的分，metadata 有两遍的逐条判定。
- 实验整体再记一个 correctness_diff：各题分差的平均。

用法（项目根目录；本机 Langfuse 要开着；必须用 --qids 或 --group 挑题，别全量跑）：
    NO_PROXY=localhost,127.0.0.1 uv run python -m inferagent.eval.stability \\
        --dataset 问道冒烟 --run stability --qids q02,q42
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from langfuse import Evaluation, propagate_attributes
from langfuse.langchain import CallbackHandler

from inferagent.db import connect
from inferagent.eval.experiment import (
    evaluation_chapter,
    MAX_LOOKUPS,
    TIMEOUT,
    answer_one,
    describe_pick,
    ensure_score_configs,
    pick,
    prepare_dataset,
    question_from_item,
    question_from_parts,
    record_from_output,
    require_services,
)
from inferagent.eval.groups import DEBUG, TEST
from inferagent.eval.judge import Judge, deepseek_judge
from inferagent.eval.questions import ANSWERS_FILE, CANDIDATES_FILE, Question
from inferagent.eval.score import score_run
from inferagent.notes.graph import LANGFUSE
from inferagent.settings import get_settings

REPEATS = 2


def compare_runs(question: Question, first: Any, second: Any, judge: Judge) -> dict[str, Any]:
    """同一题的两次运行（answer_one 的输出）→ 两遍各自的 correctness 和分差。"""
    scored = [score_run(question, record_from_output(o), judge) for o in (first, second)]
    runs = [s["correctness"] for s in scored]
    a, b = runs
    return {
        "correctness_diff": abs(a - b) if a is not None and b is not None else None,
        "correctness_runs": runs,
        "unfinished_runs": [bool(s["unfinished"]) for s in scored],
        "judge_failed_runs": [bool(s["judge_failed"]) for s in scored],
        "details": [s["correctness_detail"] for s in scored],
    }


def diff_comment(s: dict[str, Any]) -> str:
    parts = []
    for i, (c, unfinished, failed) in enumerate(
        zip(s["correctness_runs"], s["unfinished_runs"], s["judge_failed_runs"], strict=True), 1
    ):
        state = "没答完" if unfinished else "判分失败" if failed else "没判" if c is None else ""
        parts.append(f"第 {i} 遍 {state or f'{c:.3f}'}")
    diff = s["correctness_diff"]
    return "，".join(parts) + (f"；分差 {diff:.3f}" if diff is not None else "；分差算不了")


def main() -> None:
    parser = argparse.ArgumentParser(description="问道测评稳定性：选定的题各答两遍，看分差")
    parser.add_argument("--dataset", required=True, help="Langfuse 数据集名")
    parser.add_argument("--run", required=True, help="实验名")
    parser.add_argument("--answers", type=Path, default=ANSWERS_FILE)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES_FILE)
    parser.add_argument("--group", choices=[DEBUG, TEST], help="只跑这一组")
    parser.add_argument("--qids", help="只跑这几题，逗号分隔，如 q02,q42")
    parser.add_argument("--concurrency", type=int, default=2, help="几道题同时跑")
    parser.add_argument("--timeout", type=float, default=TIMEOUT, help="每遍最多跑几秒")
    args = parser.parse_args()
    if not (args.qids or args.group):
        raise SystemExit("稳定性一题答两遍，必须用 --qids 或 --group 挑题")
    require_services()
    lf = LANGFUSE
    assert lf is not None

    chosen, groups = prepare_dataset(lf, args.dataset, args.answers, args.candidates, False)
    configs = ensure_score_configs(lf)
    with connect() as conn:
        chapter = evaluation_chapter(conn)
    wanted = pick(chosen, groups, args.group, args.qids)
    print(
        f"稳定性 数据集 {args.dataset}：这次跑 {len(wanted)} 题"
        f"（{describe_pick(args.group, args.qids)}），每题 {REPEATS} 遍，并发 {args.concurrency}，"
        f"截断第 {chapter} 章，查阅上限 {MAX_LOOKUPS}"
    )

    async def task(*, item: Any, **_: Any) -> dict:
        q = question_from_item(item)
        group = (item.metadata or {}).get("group", "")
        tags = [f"{group}组", f"第{q.category}类", f"难度{q.difficulty or '—'}", "稳定性"]
        runs = []
        with propagate_attributes(tags=tags, metadata={"qid": q.qid, "group": group}):
            for i in range(1, REPEATS + 1):
                print(f"  {q.qid} 第 {i} 遍开始：{q.text}", flush=True)
                out = await asyncio.to_thread(answer_one, q.text, chapter, args.timeout)
                print(f"  {q.qid} 第 {i} 遍结束：{out['seconds']} 秒", flush=True)
                runs.append(out)
        return {"runs": runs}

    judge = deepseek_judge([CallbackHandler(public_key=get_settings().langfuse_public_key)])
    diffs: list[float] = []

    async def evaluator(
        *, input: Any, output: Any, expected_output: Any, metadata: Any, **_: Any
    ) -> list:
        q = question_from_parts(input, expected_output, metadata)
        runs = (output or {}).get("runs", []) if isinstance(output, dict) else []
        runs = (runs + [output, output])[:REPEATS]  # 任务抛错时两遍都算没答完
        s = await asyncio.to_thread(compare_runs, q, runs[0], runs[1], judge)
        comment = diff_comment(s)
        print(f"  {q.qid} 稳定性：{comment}", flush=True)
        if s["correctness_diff"] is None:
            return []
        diffs.append(s["correctness_diff"])
        return [
            Evaluation(
                name="correctness_diff",
                value=float(s["correctness_diff"]),
                data_type="NUMERIC",
                config_id=configs.get("correctness_diff"),
                comment=comment,
                metadata={k: s[k] for k in s if k != "correctness_diff"},
            )
        ]

    def run_evaluator(**_: Any) -> list[Evaluation]:
        if not diffs:
            return []
        return [
            Evaluation(
                name="correctness_diff",
                value=sum(diffs) / len(diffs),
                data_type="NUMERIC",
                config_id=configs.get("correctness_diff"),
                comment=f"{len(diffs)} 题的平均分差",
            )
        ]

    items = [
        it for it in lf.get_dataset(args.dataset).items if (it.metadata or {}).get("qid") in wanted
    ]
    result = lf.run_experiment(
        name=args.dataset,
        data=items,
        run_name=args.run,
        description=f"稳定性：每题答 {REPEATS} 遍，看两次「答得对不对」的分差",
        task=task,
        evaluators=[evaluator],
        run_evaluators=[run_evaluator],
        max_concurrency=args.concurrency,
        metadata={
            "kind": "stability",
            "repeats": str(REPEATS),
            "max_lookups": str(MAX_LOOKUPS),
            "cutoff_chapter": str(chapter),
            "qids": ",".join(sorted(wanted)),
            "judge_model": get_settings().judge_model,
        },
    )
    lf.flush()
    avg = f"{sum(diffs) / len(diffs):.3f}" if diffs else "—"
    print(f"{len(items)} 题：平均分差 {avg}（{len(items) - len(diffs)} 题算不了分差）")
    print(f"实验 {args.run}：{result.experiment_url or '(Langfuse 没给链接)'}")


if __name__ == "__main__":
    main()
