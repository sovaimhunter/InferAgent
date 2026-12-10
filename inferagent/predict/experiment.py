"""道论推理测试集：在 Langfuse 里跑一次实验，每道题答题 + 裸答 + 判分。

每道题做三件事：
1. Agent 答题（查资料，走 predict/graph.py 的流程）
2. 裸答：同一个答题模型，不给任何资料、不给工具，直接问——看模型是不是本来就"记得"这本书。
   Agent 答对了、裸答也答对了，说明不了 Agent 查资料推理的能力。
3. 判分（judge.py）：两个回答都判，记成 Langfuse 分数。

题目先同步到 Langfuse 数据集 daolun_v1（按题号更新），实验结果挂在数据集下面，换个运行名再跑一次，
就能在 Langfuse 里并排对比（改了提示词、专题卡、查阅上限之后）。本地也存一份 CSV 到 evals/results/。

用法（在项目根目录运行）：
    uv run python -m inferagent.predict.experiment --run 基线                 跑全部题
    uv run python -m inferagent.predict.experiment --run 试跑 --ids e01,m01   只跑几道
    uv run python -m inferagent.predict.experiment --run 重判 --rejudge 基线-完整
        不重新答题：用 evals/results/ 里「基线-完整」存下的回答原文，按现在的题库重新判分
        （改了标准答案、判分规则以后用；同一道题有多份回答时用最新的一份）
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime as dt
import json
from typing import Any

from langchain_core.messages import HumanMessage
from langfuse.api import ConfigCategory
from langfuse.experiment import Evaluation

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE, callbacks
from inferagent.notes.models import chat_model
from inferagent.predict.graph import MAX_LOOKUPS, build_graph
from inferagent.predict.judge import (
    Question,
    answer_text,
    ask_judge,
    cited_pids,
    load_questions,
    score,
)
from inferagent.prompts import render
from inferagent.settings import PROJECT_ROOT

DATASET = "inferagent_questions"
RESULTS = PROJECT_ROOT / "evals" / "results"
GRAPH = build_graph()  # 每次调用单独传回调，几道题同时跑时互不干扰

# 分数在 Langfuse 里登记的规则（score config）：取值范围、分类有哪几种。登记以后界面上能按分类筛选、
# 看分布，写进去的值不合规会被拒绝。按名字登记一次，以后复用。
VERDICT_LABELS = ["错", "部分对", "对"]
SCORE_CONFIGS: dict[str, dict[str, Any]] = {
    "要点覆盖": {"data_type": "NUMERIC", "min_value": 0, "max_value": 1},
    "关键段落命中": {"data_type": "NUMERIC", "min_value": 0, "max_value": 1},
    "裸答要点覆盖": {"data_type": "NUMERIC", "min_value": 0, "max_value": 1},
    "查阅次数": {"data_type": "NUMERIC", "min_value": 0},
    "判定": {"data_type": "CATEGORICAL", "categories": VERDICT_LABELS},
    "裸答判定": {"data_type": "CATEGORICAL", "categories": VERDICT_LABELS},
    "需要复核": {"data_type": "BOOLEAN"},
}
CONFIG_IDS: dict[str, str] = {}  # 分数名 → Langfuse 里的 config id，main() 里填


def ensure_score_configs() -> dict[str, str]:
    """在 Langfuse 里登记分数规则：已经有同名的就用现成的，没有就建。返回 分数名 → config id。"""
    assert LANGFUSE is not None, "没有配置 Langfuse"
    api = LANGFUSE.api.score_configs
    existing: dict[str, str] = {}
    page = 1
    while True:
        r = api.get(page=page, limit=100)
        existing |= {c.name: c.id for c in r.data}
        if page >= r.meta.total_pages:
            break
        page += 1
    for name, spec in SCORE_CONFIGS.items():
        if name in existing:
            continue
        kwargs = dict(spec)
        if "categories" in kwargs:
            kwargs["categories"] = [
                ConfigCategory(value=i, label=label) for i, label in enumerate(kwargs["categories"])
            ]
        existing[name] = api.create(name=name, **kwargs).id
    return {name: existing[name] for name in SCORE_CONFIGS}


def _question(item: Any) -> Question:
    """数据集里的一题 → Question（input/expected_output/metadata 是同步时写进去的）。"""
    i, e, m = item.input, item.expected_output, item.metadata
    return Question(
        id=m["id"],
        level=m["level"],
        chapter=i["cutoff_chapter"],
        question=i["question"],
        points=e["points"],
        key_pids=e["key_pids"],
        note=m.get("note", ""),
    )


def sync_dataset(questions: list[Question]) -> None:
    """把题目写进 Langfuse 数据集：数据集不存在就建；每道题按题号更新（重复跑不会重复建）。"""
    assert LANGFUSE is not None, "没有配置 Langfuse"
    try:
        LANGFUSE.get_dataset(DATASET)
    except Exception:
        LANGFUSE.create_dataset(name=DATASET, description="道论推理测试题（evals/questions.csv）")
    for q in questions:
        LANGFUSE.create_dataset_item(
            dataset_name=DATASET,
            id=f"{DATASET}-{q.id}",
            input={"question": q.question, "cutoff_chapter": q.chapter},
            expected_output={"points": q.points, "key_pids": q.key_pids},
            metadata={"id": q.id, "level": q.level, "note": q.note},
        )


def bare_answer(question: str) -> str:
    """裸答：不给资料、不给工具。"""
    reply = chat_model().invoke(
        [HumanMessage(render("predict/bare", question=question))],
        {"callbacks": callbacks(), "run_name": "裸答"},
    )
    return str(reply.content)


def _answer(q: Question) -> dict:
    """Agent 答题（同步，放在线程里跑）。"""
    config: Any = {
        "callbacks": callbacks(),
        "recursion_limit": 2 * MAX_LOOKUPS + 20,
        "run_name": f"答题 {q.id}",
    }
    final = GRAPH.invoke({"question": q.question, "cutoff_chapter": q.chapter}, config)
    p = final["prediction"]
    with connect() as conn:
        cited = sorted(cited_pids(conn, p)) if p else []
    return {
        "answer": answer_text(p) if p else "",
        "confidence": p.get("confidence") if p else None,
        "cited_pids": cited,
        "lookups": final["lookups"],
        "retries": final["attempts"] - 1,
        "problems": final["problems"],
    }


async def task(*, item: Any, **_: Any) -> dict:
    """答题和裸答同时跑。

    必须是 async：run_experiment 在事件循环里直接调用任务函数，同步函数会把循环堵住，
    max_concurrency 设多少都只能一道一道跑。同步的活放进线程（to_thread 会带上当前的
    Langfuse 上下文，trace 仍然挂在这道题下面）。
    """
    q = _question(item)
    answer, bare = await asyncio.gather(
        asyncio.to_thread(_answer, q), asyncio.to_thread(bare_answer, q.question)
    )
    return {**answer, "bare": bare}


async def _none() -> None:
    return None


def _verdicts(j: Any, q: Question) -> str:
    return "\n".join(
        f"{p.index}. {p.verdict}：{q.points[p.index - 1]} —— {p.reason}"
        for p in sorted(j.points, key=lambda p: p.index)
    )


async def evaluate(*, input: Any, output: Any, expected_output: Any, metadata: Any, **_: Any):
    q = Question(
        id=metadata["id"],
        level=metadata["level"],
        chapter=input["cutoff_chapter"],
        question=input["question"],
        points=expected_output["points"],
        key_pids=expected_output["key_pids"],
    )
    # 两个回答同时判（同样放进线程，不堵事件循环）
    j, jb = await asyncio.gather(
        asyncio.to_thread(ask_judge, q, output["answer"]) if output["answer"] else _none(),
        asyncio.to_thread(ask_judge, q, output["bare"]),
    )
    results: list[Evaluation] = [Evaluation(name="查阅次数", value=output["lookups"])]
    if j is not None:
        s = score(q, j, set(output["cited_pids"]))
        comment = _verdicts(j, q) + (
            f"\n矛盾：{'；'.join(f'第{c.index}条 {c.claim}' for c in j.contradictions)}"
            if j.contradictions
            else ""
        )
        results += [
            Evaluation(name="要点覆盖", value=s.coverage, comment=comment),
            Evaluation(name="判定", value=s.verdict, data_type="CATEGORICAL", comment=j.comment),
            Evaluation(name="关键段落命中", value=s.key_recall),
            Evaluation(name="需要复核", value=1.0 if s.review else 0.0, data_type="BOOLEAN"),
        ]
    sb = score(q, jb, set())
    results += [
        Evaluation(name="裸答要点覆盖", value=sb.coverage, comment=_verdicts(jb, q)),
        Evaluation(name="裸答判定", value=sb.verdict, data_type="CATEGORICAL", comment=jb.comment),
    ]
    for e in results:
        e.config_id = CONFIG_IDS.get(e.name)
    return results


def _save(run: str, result: Any) -> Any:
    """本地存一份：分数每题一行（.csv）；回答原文（.jsonl），改了标准答案以后可以只重新判分。"""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{dt.datetime.now():%Y%m%d-%H%M}-{run}.csv"
    fields = [
        "id",
        "难度",
        "判定",
        "要点覆盖",
        "关键段落命中",
        "查阅次数",
        "裸答判定",
        "裸答要点覆盖",
        "需要复核",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r in result.item_results:
            m = r.item.metadata
            ev = {e.name: e.value for e in r.evaluations}
            w.writerow([m["id"], m["level"], *(ev.get(k, "") for k in fields[2:])])
    with path.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
        for r in result.item_results:
            row = {"id": r.item.metadata["id"], **(r.output or {})}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def saved_answers(run: str) -> dict[str, dict]:
    """evals/results/ 里某次运行存下的回答：题号 → 回答。

    文件按时间排，后存的覆盖先存的（补跑的题）。
    """
    answers: dict[str, dict] = {}
    for path in sorted(RESULTS.glob(f"*-{run}.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            answers[row.pop("id")] = row
    if not answers:
        raise SystemExit(f"evals/results/ 里没有「{run}」的回答")
    return answers


def replay(answers: dict[str, dict]):
    """重新判分用的任务：不答题，直接交出存下的回答。"""

    async def task(*, item: Any, **_: Any) -> dict:
        return answers[item.metadata["id"]]

    return task


def main() -> None:
    parser = argparse.ArgumentParser(description="道论推理测试集：答题 + 裸答 + 判分")
    parser.add_argument("--run", required=True, help="这次运行的名字，例如「基线」「加概述层」")
    parser.add_argument("--ids", help="只跑这几道，逗号分隔，例如 e01,m01")
    parser.add_argument("--concurrency", type=int, default=8, help="几道题同时跑")
    parser.add_argument("--rejudge", metavar="运行名", help="不答题，用这次运行存下的回答重新判分")
    args = parser.parse_args()
    assert LANGFUSE is not None, "没有配置 Langfuse"

    questions = load_questions()
    sync_dataset(questions)
    CONFIG_IDS.update(ensure_score_configs())
    items = LANGFUSE.get_dataset(DATASET).items
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [i for i in items if i.metadata["id"] in wanted]
    answers = saved_answers(args.rejudge) if args.rejudge else {}
    if answers:
        items = [i for i in items if i.metadata["id"] in answers]
    items = sorted(items, key=lambda i: i.metadata["id"])
    what = f"重新判分（回答来自「{args.rejudge}」）" if answers else "答题 + 判分"
    print(f"{what}：{len(items)} 道题（同时 {args.concurrency} 道）……", flush=True)
    result = LANGFUSE.run_experiment(
        name=DATASET,
        run_name=args.run,
        data=items,
        task=replay(answers) if answers else task,
        evaluators=[evaluate],
        max_concurrency=args.concurrency,
    )
    LANGFUSE.flush()
    print(result.format())
    print(f"本地结果：{_save(args.run, result)}")


if __name__ == "__main__":
    main()
