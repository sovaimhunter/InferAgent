"""重判：不重新答题，拿 Langfuse 里已有实验的运行记录，按当前评分标准和裁判重新判分，记为新实验。

改了评分标准（题目文件）或裁判提示词之后用：只花两个裁判的钱，不调问道答题。

- 运行记录：原实验每题的任务输出（answer_one 存下的事件流、查到的段落、用时、token、花费），
  从 Langfuse 的实验接口读回。新实验的任务直接交回这份输出，所以新实验里每题的输出和原实验一样，
  还能再拿来重判。
- 评分标准：数据集里当前的条目（不是原实验当时的那份）。给 --answers 时先从本机题目文件重新同步
  数据集，这样刚改的评分标准马上生效。
- 分数：和测评同一套（inferagent.eval.score.score_run）。检索召回、查阅有效率、耗时、token、
  花费、查阅次数、没答完照原记录算（花费是原实验答题的钱）；答得对不对、引用支撑率重新判。

用法（项目根目录；本机 Langfuse 要开着）：
    NO_PROXY=localhost,127.0.0.1 uv run python -m inferagent.eval.rejudge \\
        --from baseline --run baseline-重判
    --dataset 原实验的数据集名（默认从原实验查）；--qids 只重判这几题；--days 原实验在几天内开始。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

from inferagent.eval.experiment import (
    ensure_score_configs,
    judge_collector,
    judge_cost,
    make_evaluator,
    prepare_dataset,
    record_from_output,
    summary,
)
from inferagent.eval.judge import Judge
from inferagent.eval.questions import CANDIDATES_FILE, Question
from inferagent.eval.score import CitationJudge, score_run
from inferagent.notes.graph import LANGFUSE
from inferagent.settings import get_settings


def stored_output(output: Any) -> Any:
    """Langfuse 读回的任务输出是 JSON 字符串；原任务抛错时是错误文字，原样交回（算没答完）。"""
    if isinstance(output, str):
        try:
            return json.loads(output)
        except ValueError:
            return output
    return output


def rescore(
    question: Question,
    output: Any,
    judge: Judge | None,
    support_judge: CitationJudge | None,
) -> dict[str, Any]:
    """按当前评分标准给一次已存的运行重新打分，不答题。"""
    return score_run(question, record_from_output(stored_output(output)), judge, support_judge)


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def find_experiment(lf: Any, name: str, days: int) -> Any:
    since = dt.datetime.now(dt.UTC) - dt.timedelta(days=days)
    exps = lf.api.experiments.list(from_start_time=since, name=name, limit=5).data
    if not exps:
        raise SystemExit(f"{days} 天内没有叫「{name}」的实验")
    return exps[0]


def stored_outputs(lf: Any, exp: Any) -> dict[str, Any]:
    """原实验每题的任务输出：数据集条目 id → 输出。"""
    out: dict[str, Any] = {}
    cursor = None
    since = exp.start_time - dt.timedelta(minutes=1)
    while True:
        page = lf.api.experiments.list_items(
            from_start_time=since,
            experiment_id=exp.id,
            fields="core,io",
            limit=100,
            cursor=cursor,
        )
        for it in page.data:
            if it.experiment_item_id:
                out.setdefault(it.experiment_item_id, stored_output(it.output))
        cursor = getattr(page.meta, "cursor", None) if getattr(page, "meta", None) else None
        if not cursor or not page.data:
            break
    return out


def dataset_name(lf: Any, dataset_id: str) -> str:
    page = 1
    while True:
        got = lf.api.datasets.list(page=page, limit=100)
        for d in got.data:
            if d.id == dataset_id:
                return d.name
        if page >= (got.meta.total_pages or 1):
            raise SystemExit(f"找不到原实验的数据集（id {dataset_id}），用 --dataset 指定")
        page += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="问道测评重判：不答题，拿已有回答按当前标准重判")
    parser.add_argument("--from", dest="source", required=True, help="原实验名")
    parser.add_argument("--run", required=True, help="新实验名")
    parser.add_argument("--dataset", help="原实验的数据集名（默认从原实验查）")
    parser.add_argument("--qids", help="只重判这几题，逗号分隔")
    parser.add_argument("--days", type=int, default=30, help="原实验在几天内开始")
    parser.add_argument(
        "--answers", type=Path, help="先用这份题目文件重新同步数据集（改了评分标准时给）"
    )
    parser.add_argument("--candidates", type=Path, default=CANDIDATES_FILE)
    parser.add_argument("--concurrency", type=int, default=3, help="几道题同时判")
    args = parser.parse_args()
    lf = LANGFUSE
    if lf is None:
        raise SystemExit(".env 没配 Langfuse（LANGFUSE_HOST / PUBLIC_KEY / SECRET_KEY）")
    if not get_settings().deepseek_api_key.get_secret_value():
        raise SystemExit(".env 没配 DEEPSEEK_API_KEY（裁判要用）")

    exp = find_experiment(lf, args.source, args.days)
    name = args.dataset or dataset_name(lf, exp.dataset_id)
    if args.answers:
        prepare_dataset(lf, name, args.answers, args.candidates, False)
    outputs = stored_outputs(lf, exp)
    items = [it for it in lf.get_dataset(name).items if it.id in outputs]
    if args.qids:
        asked = {x.strip() for x in args.qids.split(",") if x.strip()}
        have = {(it.metadata or {}).get("qid") for it in items}
        if missing := asked - have:
            raise SystemExit(f"原实验里没有这些题：{', '.join(sorted(missing))}")
        items = [it for it in items if (it.metadata or {}).get("qid") in asked]
    if not items:
        raise SystemExit(f"原实验「{args.source}」里没有能对上数据集「{name}」的题")
    print(
        f"重判 {args.source}（数据集 {name}）：{len(items)} 题，不答题，只调裁判"
        f"（{get_settings().judge_model}），并发 {args.concurrency}"
    )
    configs = ensure_score_configs(lf)
    results: list[dict] = []
    judge_usage = judge_collector()

    async def task(*, item: Any, **_: Any) -> Any:
        qid = (item.metadata or {}).get("qid", "")
        print(f"  {qid} 取原实验的回答", flush=True)
        return outputs[item.id]

    result = lf.run_experiment(
        name=name,
        data=items,
        run_name=args.run,
        description=f"重判 {args.source}：不重新答题，按当前评分标准和裁判重判",
        task=task,
        evaluators=[make_evaluator(configs, results, judge_usage)],
        max_concurrency=args.concurrency,
        metadata={
            "rejudged_from": args.source,
            "rejudged_from_id": exp.id,
            "judge_model": get_settings().judge_model,
            "qids": ",".join(sorted((it.metadata or {}).get("qid", "") for it in items)),
        },
    )
    lf.flush()
    print(
        f"{summary(results)}（花费、耗时是原实验答题的，这次只调了裁判）；{judge_cost(judge_usage)}"
    )
    print(f"实验 {args.run}：{result.experiment_url or '(Langfuse 没给链接)'}")


if __name__ == "__main__":
    main()
