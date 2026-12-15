"""问道测评：从本机题目文件读题 → 同步成 Langfuse 数据集 → 问道按网页同一套流程答题 → 打分 → 实验。

答题调用网页问道用的同一个运行函数（inferagent.api.ask.run），查阅上限固定 180，截断章可配置。
只有这里给运行函数传回调：Langfuse 回调（每题的完整过程进 trace）+ 用量统计（token、花费、
查到的段落）。网页不传，网页问道不发任何数据到 Langfuse。

每题打的分（见 inferagent/eval/score.py）：答得对不对（裁判 deepseek-v4-pro 逐条判，代码算分；
逐条判定和理由放在分数的 comment / metadata 里）、判分失败、引用支撑率和矛盾句数（引用支撑裁判，
也是 deepseek-v4-pro，见 inferagent/eval/support.py；逐句判定挂在 citation_support 的
comment / metadata 上）、检索召回、查阅有效率、耗时、token、花费、查阅次数、没答完。
两个裁判出错都不抛出：对应的分数空着，别的分照记。
分数名和取值范围在 Langfuse 里登记一次（score config）。

用法（项目根目录；本机 Langfuse 要开着，连它要绕开系统代理）：
    NO_PROXY=localhost,127.0.0.1 uv run python -m inferagent.eval.experiment \\
        --dataset 问道冒烟 --run baseline

    --dataset 名字以「冒烟」结尾（或带 --smoke）时只同步前三道有效题；
    否则同步全部题（建议删的除外），每题带分组（调试 / 测试，见 inferagent/eval/groups.py）。
    --group 调试|测试 只跑这一组；--qids q02,q49 只跑这几题（两个都给就取交集）。
    数据集总是整份同步，只是挑出来的题才答。--concurrency 几题同时跑。
    --answers / --candidates 指定题目文件（默认 evals/ 下的两份，只在本机）。
"""

from __future__ import annotations

import argparse
import asyncio
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langfuse import Evaluation, propagate_attributes
from langfuse.api import DatasetStatus
from langfuse.langchain import CallbackHandler

from inferagent.api.ask import TRIAL_MAX_LOOKUPS, latest_chapter
from inferagent.api.ask import run as ask_run
from inferagent.db import connect
from inferagent.eval import passline
from inferagent.eval.bare import BARE, KNOWN
from inferagent.eval.groups import DEBUG, TEST, assign_groups
from inferagent.eval.judge import deepseek_judge
from inferagent.eval.questions import ANSWERS_FILE, CANDIDATES_FILE, Question, load_questions
from inferagent.eval.score import RunRecord, score_run
from inferagent.eval.support import SupportJudge
from inferagent.notes.graph import LANGFUSE
from inferagent.notes.models import model_name
from inferagent.settings import get_settings
from inferagent.write.agent import Usage

MAX_LOOKUPS = TRIAL_MAX_LOOKUPS  # 测评固定 180，和网页默认、免费试用一致
SMOKE_SIZE = 3
TIMEOUT = 30 * 60  # 一题最多跑多久（秒），超时记为没答完

# 分数名 → (类型, 最小, 最大, 说明)。在 Langfuse 登记一次，界面上按范围看分布、筛选。
SCORE_CONFIGS: dict[str, tuple[str, float | None, float | None, str]] = {
    "retrieval_recall": ("NUMERIC", 0, 1, "检索召回：关键段落 ±2 段内被查到的比例"),
    "search_yield": ("NUMERIC", 0, 1, "查阅有效率：被回答用上的查阅次数 / 总查阅次数"),
    "seconds": ("NUMERIC", 0, None, "耗时（秒）"),
    "tokens": ("NUMERIC", 0, None, "token 总数（输入 + 输出）"),
    "cost": ("NUMERIC", 0, None, "花费（元）"),
    "lookups": ("NUMERIC", 0, 300, "查阅次数"),
    "unfinished": ("BOOLEAN", None, None, "没答完：查满、超时或出错，没有给出回答"),
    "citation_support": ("NUMERIC", 0, 1, "引用支撑率（裁判）：被来源撑住的句数 / 带引用的句数"),
    "contradictions": ("NUMERIC", 0, None, "矛盾句数（裁判）：和引用的来源说法相反的句子数"),
    "correctness": (
        "NUMERIC",
        0,
        1,
        "答得对不对（裁判）：①② 必答要点覆盖率（部分答到算半个）；③④⑤ 必须/不能通过比例，"
        "违反任一「不能」记 0",
    ),
    "judge_failed": ("BOOLEAN", None, None, "判分失败：裁判出错或输出结构不合法，重试后仍不行"),
    "correctness_diff": (
        "NUMERIC",
        0,
        1,
        "稳定性：同一题跑两遍，两次「答得对不对」的分差（越小越稳；稳定性命令才有）",
    ),
}


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------


def item_id(dataset: str, qid: str) -> str:
    """同一数据集里同一题号的条目 id 固定：再同步就是更新，不会重复。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"inferagent-wendao/{dataset}/{qid}"))


def rubric(q: Question) -> dict:
    return {
        "required": q.required,
        "must": q.must,
        "must_not": q.must_not,
        "bonus": q.bonus,
        "key_paragraphs": [list(span) for span in q.key_paragraphs],
    }


def item_metadata(q: Question, group: str, old: dict | None) -> dict:
    """条目元数据：按题目文件重新算；条目上已有的裸答结果和「模型本来就会」保留（不重跑裸答）。"""
    meta: dict = {
        "qid": q.qid,
        "group": group,
        "category": q.category,
        "difficulty": q.difficulty,
        "slang": bool(q.slang),
        "slang_note": q.slang or "",
        "post": q.post,
    }
    for key in (KNOWN, BARE):
        if old and key in old:
            meta[key] = old[key]
    return meta


def sync_dataset(
    lf: Any,
    name: str,
    questions: list[Question],
    groups: dict[str, str],
    dropped: list[Question] | None = None,
) -> None:
    """同步题目；dropped（题目文件里标了删的）已经在数据集里的就归档：以后不再跑，旧结果还在。"""
    lf.create_dataset(
        name=name, description="基于自备题集与证据的问答评测"
    )
    old = {it.id: it.metadata for it in lf.get_dataset(name).items}
    for q in questions:
        iid = item_id(name, q.qid)
        lf.create_dataset_item(
            id=iid,
            dataset_name=name,
            input={"question": q.text},
            expected_output=rubric(q),
            metadata=item_metadata(q, groups[q.qid], old.get(iid)),
        )
    for q in dropped or []:
        iid = item_id(name, q.qid)
        if iid in old:
            lf.create_dataset_item(
                id=iid, dataset_name=name, metadata=old[iid], status=DatasetStatus.ARCHIVED
            )
            print(f"  {q.qid} 题目文件里标了删，数据集里归档")


def prepare_dataset(
    lf: Any, name: str, answers: Path, candidates: Path, smoke: bool
) -> tuple[list[Question], dict[str, str]]:
    """读题目文件、分组、同步成数据集。名字以「冒烟」结尾（或 smoke）只同步冒烟 3 题。"""
    questions = load_questions(answers, candidates)
    if smoke or name.endswith("冒烟"):
        chosen = [q for q in questions.values() if not q.dropped][:SMOKE_SIZE]
    else:
        chosen = [q for q in questions.values() if not q.dropped]
    groups = assign_groups(questions.values())  # 建议删的题也参与，占住位置
    dropped = [] if smoke or name.endswith("冒烟") else [q for q in questions.values() if q.dropped]
    sync_dataset(lf, name, chosen, groups, dropped)
    return chosen, groups


def question_from_item(item: Any) -> Question:
    return question_from_parts(item.input, item.expected_output, item.metadata)


def question_from_parts(input: Any, expected_output: Any, metadata: Any) -> Question:
    """数据集条目的 input / expected_output / metadata → 题目和评分标准。"""
    item_input, meta, expected = input or {}, metadata or {}, expected_output or {}
    return Question(
        qid=meta.get("qid", ""),
        text=item_input.get("question", ""),
        category=int(meta.get("category") or 0),
        difficulty=meta.get("difficulty", ""),
        required=expected.get("required", []),
        must=expected.get("must", []),
        must_not=expected.get("must_not", []),
        bonus=expected.get("bonus", []),
        key_paragraphs=[(a, b) for a, b in expected.get("key_paragraphs", [])],
    )


def ensure_score_configs(lf: Any) -> dict[str, str]:
    """分数名 → config id；还没登记的登记上。"""
    have: dict[str, str] = {}
    page = 1
    while True:
        got = lf.api.score_configs.get(page=page, limit=100)
        for c in got.data:
            if not getattr(c, "is_archived", False):
                have.setdefault(c.name, c.id)
        if page >= (got.meta.total_pages or 1):
            break
        page += 1
    for name, (kind, low, high, desc) in SCORE_CONFIGS.items():
        if name in have:
            continue
        extra: dict[str, Any] = {}
        if low is not None:
            extra["min_value"] = low
        if high is not None:
            extra["max_value"] = high
        have[name] = lf.api.score_configs.create(
            name=name, data_type=kind, description=desc, **extra
        ).id
    return have


# ---------------------------------------------------------------------------
# 答一题
# ---------------------------------------------------------------------------


class Collector(BaseCallbackHandler):
    """从流程回调里收：每次模型调用的用量、每次查阅工具返回的段落号和笔记编号。"""

    def __init__(self, model: str | None = None) -> None:
        self.model = model  # 响应里没带模型名时按这个算钱；不给就是答题模型
        self.usage = Usage()
        self.pids: set[int] = set()
        self.note_ids: set[int] = set()
        self._lock = threading.Lock()

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        for gens in response.generations:
            for g in gens:
                message = getattr(g, "message", None)
                usage = getattr(message, "usage_metadata", None)
                meta = getattr(message, "response_metadata", None) or {}
                with self._lock:
                    self.usage.add(usage, meta.get("model_name") or self.model or model_name())

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        found = output.artifact if isinstance(output, ToolMessage) else None
        if isinstance(found, dict):
            with self._lock:
                self.pids |= set(found.get("pids") or [])
                self.note_ids |= set(found.get("note_ids") or [])


def note_pids(note_ids: set[int]) -> set[int]:
    if not note_ids:
        return set()
    with connect() as conn:
        rows = conn.execute(
            "SELECT pids FROM note_items WHERE id = ANY(%s)", (sorted(note_ids),)
        ).fetchall()
    return {p for (pids,) in rows for p in (pids or [])}


def answer_one(question: str, chapter: int, timeout: float) -> dict:
    """像网页一样答一题。出错、超时都不抛：记成事件，算没答完。"""
    collector = Collector()
    callbacks: list[Any] = (
        [CallbackHandler(public_key=get_settings().langfuse_public_key), collector]
        if LANGFUSE
        else [collector]
    )
    stop = threading.Event()
    timer = threading.Timer(timeout, stop.set)
    timer.start()
    events: list[dict] = []
    began = time.monotonic()
    key = get_settings().deepseek_api_key.get_secret_value()
    try:
        for event in ask_run(question, chapter, key, stop, None, MAX_LOOKUPS, callbacks=callbacks):
            events.append(event)
        if stop.is_set():
            events.append({"type": "error", "message": f"超时（{timeout:.0f} 秒）"})
    except Exception as exc:  # noqa: BLE001  一题出错不影响别的题
        events.append({"type": "error", "message": f"{type(exc).__name__}: {exc}"[:500]})
    finally:
        timer.cancel()
    seconds = time.monotonic() - began
    record = RunRecord(
        events=events,
        retrieved_pids=collector.pids | note_pids(collector.note_ids),
        seconds=round(seconds, 1),
        tokens=collector.usage.cached + collector.usage.uncached + collector.usage.output,
        cost=round(collector.usage.yuan, 4) if collector.usage.priced else None,
    )
    out = asdict(record)
    out["retrieved_pids"] = sorted(record.retrieved_pids)
    out["answer"] = next((e for e in events if e["type"] == "answer"), None)
    return out


def record_from_output(output: Any) -> RunRecord:
    if not isinstance(output, dict):  # 任务本身抛错时 Langfuse 给的是错误文字
        return RunRecord(events=[{"type": "error", "message": str(output)[:500]}])
    return RunRecord(
        events=output.get("events", []),
        retrieved_pids=set(output.get("retrieved_pids", [])),
        seconds=output.get("seconds", 0.0),
        tokens=output.get("tokens", 0),
        cost=output.get("cost"),
    )


def verdict_comment(detail: list[dict]) -> str:
    """逐条判定写成 Langfuse 里一眼能读的文字：「必答 1【答到】要点 —— 理由」。"""
    lines, seen = [], {}
    for d in detail:
        if "error" in d:
            lines.append(f"判分失败：{d['error']}")
            continue
        seen[d["kind"]] = seen.get(d["kind"], 0) + 1
        lines.append(f"{d['kind']} {seen[d['kind']]}【{d['verdict']}】{d['text']} —— {d['reason']}")
    return "\n".join(lines)


def citation_comment(verdicts: list[dict]) -> str:
    """逐句的引用核对：「1.【支撑】句子（n123、p456）—— 理由」。"""
    return "\n".join(
        v["error"]
        if "error" in v
        else f"{i}.【{v['verdict']}】{v['sentence']}（{'、'.join(v['cites'])}）—— {v['reason']}"
        for i, v in enumerate(verdicts, 1)
    )


def evaluations(scores: dict, configs: dict[str, str]) -> list[Evaluation]:
    """分数 → Langfuse 的 Evaluation。逐条判定挂在 correctness / judge_failed 上，逐句引用核对
    挂在 citation_support 上（comment 给人看，metadata 给程序读）。"""
    detail = scores.get("correctness_detail") or []
    verdicts = scores.get("citation_verdicts") or []
    out = []
    for name, value in scores.items():
        if name not in SCORE_CONFIGS or value is None:
            continue
        boolean = SCORE_CONFIGS[name][0] == "BOOLEAN"
        comment, meta = None, None
        if name in ("correctness", "judge_failed") and detail:
            comment, meta = verdict_comment(detail), {"verdicts": detail}
        elif name == "citation_support" and verdicts:
            comment, meta = citation_comment(verdicts), {"verdicts": verdicts}
        out.append(
            Evaluation(
                name=name,
                value=float(value),
                data_type="BOOLEAN" if boolean else "NUMERIC",
                config_id=configs.get(name),
                comment=comment,
                metadata=meta,
            )
        )
    return out


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def summary(results: list[dict]) -> str:
    def avg(name: str) -> str:
        vals = [r[name] for r in results if r.get(name) is not None]
        return f"{sum(vals) / len(vals):.2f}" if vals else "—"

    def total(name: str) -> str:
        vals = [r[name] for r in results if r.get(name) is not None]
        return f"{sum(vals)}" if vals else "—"

    costs = [r["cost"] for r in results if r.get("cost") is not None]
    cost = (
        f"¥{sum(costs):.2f}" if len(costs) == len(results) else f"≥¥{sum(costs):.2f}（有题没算钱）"
    )
    unfinished = sum(bool(r.get("unfinished")) for r in results)
    failed = sum(bool(r.get("judge_failed")) for r in results)
    return (
        f"{len(results)} 题：答得对不对 {avg('correctness')}（判分失败 {failed} 题），"
        f"引用支撑率 {avg('citation_support')}，矛盾 {total('contradictions')} 句，"
        f"检索召回 {avg('retrieval_recall')}，查阅有效率 {avg('search_yield')}，"
        f"平均查阅 {avg('lookups')} 次、耗时 {avg('seconds')} 秒；没答完 {unfinished} 题；"
        f"总花费 {cost}"
    )


def pick(
    questions: list[Question], groups: dict[str, str], group: str | None, qids: str | None
) -> set[str]:
    """这次要答的题号：按组、按题号筛（都不给就是全部）。题号写错直接报错，免得白跑。"""
    have = {q.qid for q in questions}
    out = set(have)
    if group:
        out = {q for q in out if groups[q] == group}
    if qids:
        asked = {x.strip() for x in qids.split(",") if x.strip()}
        if missing := asked - have:
            raise SystemExit(f"数据集里没有这些题：{', '.join(sorted(missing))}")
        out &= asked
    if not out:
        raise SystemExit("按 --group / --qids 筛完一题都没有")
    return out


def describe_pick(group: str | None, qids: str | None) -> str:
    parts = [f"{group}组" if group else "", f"题号 {qids}" if qids else ""]
    return "，".join(p for p in parts if p) or "全部"


def judge_collector() -> Collector:
    """统计裁判（两个裁判都算）用量和花费的回调，答题花费之外另算。"""
    return Collector(get_settings().judge_model)


def judge_cost(c: Collector) -> str:
    u = c.usage
    tokens = u.cached + u.uncached + u.output
    money = f"¥{u.yuan:.2f}" if u.priced else "没算钱（不认识裁判模型的价格）"
    return f"裁判另花 {money}（{u.calls} 次调用，{tokens} token）"


def make_evaluator(
    configs: dict[str, str], results: list[dict], judge_usage: Collector | None = None
) -> Any:
    """每题的打分器（测评和重判共用）：两个裁判 + 代码分；分数顺手收进 results。
    给了 judge_usage 就把裁判的用量记进去。"""
    extra = [judge_usage] if judge_usage else []
    judge = deepseek_judge(
        ([CallbackHandler(public_key=get_settings().langfuse_public_key)] if LANGFUSE else [])
        + extra
    )

    async def evaluator(
        *, input: Any, output: Any, expected_output: Any, metadata: Any, **_: Any
    ) -> list:
        q = question_from_parts(input, expected_output, metadata)
        scores = await asyncio.to_thread(
            score_run, q, record_from_output(output), judge, SupportJudge(q.qid, extra)
        )
        print(
            f"  {q.qid} 打分：答得对不对 {scores.get('correctness')}，"
            f"引用支撑率 {scores.get('citation_support')}，矛盾 {scores.get('contradictions')} 句",
            flush=True,
        )
        results.append(scores | {"qid": q.qid, "group": (metadata or {}).get("group")})
        return evaluations(scores, configs)

    return evaluator


def evaluation_chapter(conn) -> int:
    latest = latest_chapter(conn)
    cutoff = get_settings().eval_cutoff_chapter
    return min(cutoff, latest) if cutoff is not None else latest


def require_services() -> None:
    if LANGFUSE is None:
        raise SystemExit(".env 没配 Langfuse（LANGFUSE_HOST / PUBLIC_KEY / SECRET_KEY）")
    if not get_settings().deepseek_api_key.get_secret_value():
        raise SystemExit(".env 没配 DEEPSEEK_API_KEY")


def main() -> None:
    parser = argparse.ArgumentParser(description="问道测评：答题 → 打分 → Langfuse 实验")
    parser.add_argument("--dataset", required=True, help="Langfuse 数据集名")
    parser.add_argument("--run", required=True, help="实验名（换个名字再跑就能并排对比）")
    parser.add_argument("--smoke", action="store_true", help="只同步冒烟的 3 题")
    parser.add_argument("--answers", type=Path, default=ANSWERS_FILE)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES_FILE)
    parser.add_argument("--group", choices=[DEBUG, TEST], help="只跑这一组")
    parser.add_argument("--qids", help="只跑这几题，逗号分隔，如 q02,q49")
    parser.add_argument("--concurrency", type=int, default=3, help="几道题同时跑")
    parser.add_argument("--timeout", type=float, default=TIMEOUT, help="一题最多跑几秒")
    args = parser.parse_args()
    require_services()
    assert LANGFUSE is not None

    chosen, groups = prepare_dataset(
        LANGFUSE, args.dataset, args.answers, args.candidates, args.smoke
    )
    configs = ensure_score_configs(LANGFUSE)
    with connect() as conn:
        chapter = evaluation_chapter(conn)
    wanted = pick(chosen, groups, args.group, args.qids)
    print(
        f"数据集 {args.dataset}：{len(chosen)} 题，这次跑 {len(wanted)} 题"
        f"（{describe_pick(args.group, args.qids)}），并发 {args.concurrency}，"
        f"截断第 {chapter} 章，查阅上限 {MAX_LOOKUPS}"
    )

    async def task(*, item: Any, **_: Any) -> dict:
        q = question_from_item(item)
        group = (item.metadata or {}).get("group", "")
        print(f"  {q.qid}（{group}组）开始：{q.text}", flush=True)
        # trace 上打标签：Langfuse 的 Traces 页能按「调试组 / 第 N 类 / 难度」筛
        tags = [f"{group}组", f"第{q.category}类", f"难度{q.difficulty or '—'}"]
        if (item.metadata or {}).get(KNOWN):
            tags.append("模型本来就会")  # 裸答就答对的题，可以按这个标签筛掉或单看
        with propagate_attributes(tags=tags, metadata={"qid": q.qid, "group": group}):
            out = await asyncio.to_thread(answer_one, q.text, chapter, args.timeout)
        print(f"  {q.qid} 结束：{len(out['events'])} 个事件，{out['seconds']} 秒", flush=True)
        return out

    results: list[dict] = []
    judge_usage = judge_collector()
    evaluator = make_evaluator(configs, results, judge_usage)

    def pass_evaluator(**_: Any) -> list[Evaluation]:
        """整次实验一个分：测试组及格没有（没跑测试组的题就不给）。"""
        checks = passline.check(results)
        if checks is None:
            return []
        count = sum(r.get("group") == TEST for r in results)
        return [
            Evaluation(
                name="test_passed",
                value=float(bool(passline.passed(checks))),
                data_type="BOOLEAN",
                comment=passline.report(checks, count),
            )
        ]

    dataset = LANGFUSE.get_dataset(args.dataset)
    items = [it for it in dataset.items if (it.metadata or {}).get("qid") in wanted]
    result = LANGFUSE.run_experiment(
        name=args.dataset,
        data=items,
        run_name=args.run,
        description="问道测评（裁判分：答得对不对、引用支撑率；代码分：检索召回、查阅有效率、成本和耗时）",
        task=task,
        evaluators=[evaluator],
        run_evaluators=[pass_evaluator],
        max_concurrency=args.concurrency,
        metadata={
            "max_lookups": str(MAX_LOOKUPS),
            "cutoff_chapter": str(chapter),
            "group": args.group or "全部",
            "qids": ",".join(sorted(wanted)),
            "concurrency": str(args.concurrency),
            "answer_model": model_name(),  # 只有别名；版本见 DeepSeek 官方「模型 & 价格」
            "judge_model": get_settings().judge_model,
        },
    )
    LANGFUSE.flush()
    print(f"{summary(results)}（只算答题）；{judge_cost(judge_usage)}")
    print(passline.report(passline.check(results), sum(r.get("group") == TEST for r in results)))
    url = result.experiment_url or "(Langfuse 没给链接)"
    print(f"实验 {args.run}：{url}")


if __name__ == "__main__":
    main()
