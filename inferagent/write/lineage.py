"""目标家族世系流水线（LangGraph）：书友世系表 + 全书笔记/原文 → 核实过的家谱 + 报告。

    抽新笔记里的关系 → 列出待核实项、逐组核实 → 挑疑点、逐组复核、按结论改表
    → 书里查不到的照书友表补上（标「据书友整理」）→ 出报告

每一步做多少都按数据库现状算：抽到第几块（lineage_progress）、哪些核实过（kinship_checks）、
哪些复核过（kinship.review），所以跑到一半断了，再跑一次会接着做；新章进来，同一条命令只处理新内容。
某一组模型怎么都交不出合格的，跳过、记进报告，下次再试，不让整次运行停掉。

干活的是模型（抽、核实、复核），代码只负责挑疑点、检查依据、改表。依据是笔记编号或原文段落号，
原文只给模型看；网站世系页只画核对通过（approved）的关系，只显示章节。
流程图：docs/流水线.drawio 的「世系」页。整次运行是 Langfuse 的一个 session。

用法（在项目根目录运行）：
    uv run python -m inferagent.write.lineage                       整条跑一遍
    uv run python -m inferagent.write.lineage --skip-extract        不抽新笔记，只核实和复核
"""

from __future__ import annotations

import argparse
import contextvars
import datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from inferagent.db import connect
from inferagent.notes.graph import LANGFUSE
from inferagent.settings import PROJECT_ROOT, get_settings
from inferagent.write.agent import SESSION, USAGE, Usage
from inferagent.write.facts import check_one, people_to_check
from inferagent.write.kinship import (
    BATCH,
    VERIFY_GROUP,
    claims,
    conflicts,
    extract_batch,
    fill_from_reference,
    known_names,
    mark_checked,
    material,
    missing,
    save,
    verify_group,
)
from inferagent.write.kinship_review import GROUP, apply, review_group, suspects

REFERENCE = PROJECT_ROOT / "data" / "reference" / "lineage_checklist.json"
REPORTS = PROJECT_ROOT / "data" / "reference"

Update = dict[str, Any]


class LineageInput(TypedDict):
    reference: NotRequired[str]  # 对照清单位置，不填用 REFERENCE
    model: NotRequired[str]  # 不填用 NOTES_MODEL
    skip_extract: NotRequired[bool]
    fact_workers: NotRequired[int]
    session_id: NotRequired[str]


class LineageState(LineageInput):
    upto: int  # 笔记读到第几块
    report: list[str]  # 每一步的报告
    failed: list[str]  # 模型交不出合格结果、跳过的组
    unclear: list[str]  # 复核查不清、要人看的
    changes: list[str]  # 复核改了什么


def _usage() -> Usage:
    """这次运行到现在的累计用量（复制一份，用来算一段的增量）。"""
    u = USAGE.get()
    return Usage(**vars(u)) if u else Usage()


def _spent(before: Usage) -> str:
    return _usage().since(before).text()


def _ref(state: LineageState) -> Path:
    return Path(state.get("reference") or REFERENCE)


def _model(state: LineageState) -> str:
    return state.get("model") or get_settings().notes_model


def start(state: LineageState) -> Update:
    with connect() as conn:
        row = conn.execute("SELECT max(block_no) FROM block_notes").fetchone()
        if row is None or row[0] is None:
            raise RuntimeError("还没有笔记，不能运行世系流水线")
        upto = row[0]
    session = state.get("session_id") or dt.datetime.now().strftime("世系-%Y%m%d-%H%M%S")
    return {"session_id": session, "upto": upto, "report": [], "failed": [], "unclear": [],
            "changes": []}  # fmt: skip


def extract(state: LineageState) -> Update:
    """抽上次之后新写的笔记里的关系。"""
    if state.get("skip_extract"):
        return {"report": [*state["report"], "【抽】跳过"]}
    failed = list(state["failed"])
    added = 0
    step = _usage()
    with connect() as conn:
        row = conn.execute("SELECT block FROM lineage_progress WHERE step = 'extract'").fetchone()
        after = row[0] if row else 0
        rows = material(conn, after)
        names = "、".join(known_names(conn))
        print(
            f"【抽】第 {after + 1}–{state['upto']} 块里写到目标家族亲属的笔记 {len(rows)} 条",
            flush=True,
        )
        for start_at in range(0, len(rows), BATCH):
            batch = rows[start_at : start_at + BATCH]
            label = f"第{batch[0][1]}–{batch[-1][1]}章"
            try:
                kin = extract_batch(conn, batch, names, _model(state))
            except RuntimeError as exc:
                failed.append(f"抽 {label}：{exc}")
                continue
            added += save(conn, kin, state["upto"])
            conn.commit()
            print(f"  {label}：{_spent(step)}（本步累计）", flush=True)
        if len(failed) == len(state["failed"]):  # 这次没有失败的批次，进度才往前推
            conn.execute(
                "INSERT INTO lineage_progress (step, block) VALUES ('extract', %s)"
                " ON CONFLICT (step) DO UPDATE SET block = EXCLUDED.block",
                (state["upto"],),
            )
            conn.commit()
    line = f"【抽】第 {after + 1}–{state['upto']} 块，笔记 {len(rows)} 条，新加关系 {added} 条"
    line += f"。用量：{_spent(step)}"
    return {"report": [*state["report"], line], "failed": failed}


def verify(state: LineageState) -> Update:
    """对照清单里还没有的，几条一组交给模型核实。"""
    failed = list(state["failed"])
    found = 0
    step = _usage()
    with connect() as conn:
        todo = claims(conn, _ref(state), state["upto"])
        print(f"【核实】待核实 {len(todo)} 条", flush=True)
        for start_at in range(0, len(todo), VERIFY_GROUP):
            group = todo[start_at : start_at + VERIFY_GROUP]
            print("  " + "；".join(group), flush=True)
            before = _usage()
            try:
                kin = verify_group(conn, group, _model(state))
            except RuntimeError as exc:
                failed.append(f"核实「{group[0]}」等 {len(group)} 条：{exc}")
                continue
            save(conn, kin, state["upto"])
            hit = mark_checked(conn, group, _ref(state), state["upto"])
            found += hit
            conn.commit()
            print(f"  → 查到 {hit}/{len(group)} 条。这组：{_spent(before)}", flush=True)
    line = f"【核实】这次核实 {len(todo)} 条，查到依据 {found} 条。用量：{_spent(step)}"
    return {"report": [*state["report"], line], "failed": failed}


def review(state: LineageState) -> Update:
    """代码挑疑点，几个一组交给模型查证下结论，按结论改表。"""
    failed, unclear, changes = list(state["failed"]), list(state["unclear"]), list(state["changes"])
    step = _usage()
    with connect() as conn:
        issues = suspects(conn, _ref(state))
        print(f"【复核】疑点 {len(issues)} 个", flush=True)
        for start_at in range(0, len(issues), GROUP):
            group = issues[start_at : start_at + GROUP]
            before = _usage()
            try:
                result = review_group(conn, group, _model(state))
            except RuntimeError as exc:
                failed.append(f"复核疑点 {[i.no for i in group]}：{exc}")
                continue
            by_no = {i.no: i for i in group}
            for x in result.rulings:
                issue = by_no[x.issue]
                done = apply(conn, issue, x)
                print(
                    f"  疑点{x.issue}（{issue.kind}）{x.verdict}：{x.reason} → {done}", flush=True
                )
                if x.verdict == "查不清":
                    unclear.append(f"{issue.question}——{x.reason}")
                elif x.verdict != "没问题":
                    changes.append(f"{issue.question}——{x.verdict}：{x.reason}（{done}）")
            conn.commit()
            print(f"  这组：{_spent(before)}", flush=True)
    line = f"【复核】疑点 {len(issues)} 个：改了 {len(changes)} 处，查不清 {len(unclear)} 个"
    line += f"。用量：{_spent(step)}"
    return {"report": [*state["report"], line], "failed": failed, "unclear": unclear,
            "changes": changes}  # fmt: skip


def fill(state: LineageState) -> Update:
    """书里查过、确实没找到的，照书友表补上（来源记「书友」，网页标「据书友整理」）。不调用模型。"""
    with connect() as conn:
        added = fill_from_reference(conn, _ref(state), state["upto"])
        conn.commit()
    for c in added:
        print(f"  据书友表补：{c}", flush=True)
    line = f"【补缺】书里查不到、照书友表补上 {len(added)} 条"
    return {"report": [*state["report"], line]}


def verify_facts(state: LineageState) -> Update:
    """核实树上人物的境界、生死和主要称号；已核实且没有新笔记的人自动跳过。"""
    with connect() as conn:
        todo = people_to_check(conn)
    workers = max(1, state.get("fact_workers", 4))
    failed = list(state["failed"])
    step = _usage()
    print(f"【人物】待核实 {len(todo)} 人，同时 {workers} 个", flush=True)
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {
                pool.submit(
                    contextvars.copy_context().run,
                    check_one,
                    name,
                    state["upto"],
                    _model(state),
                ): name
                for name in todo
            }
            for done, job in enumerate(as_completed(jobs), 1):
                lines, mine, skipped = job.result()
                if total := USAGE.get():
                    total.merge(mine)
                print(f"  ({done}/{len(todo)}) " + "\n  ".join(lines), flush=True)
                if skipped:
                    failed.append(f"人物核实 {jobs[job]}：{skipped}")
    line = f"【人物】这次核实 {len(todo)} 人。用量：{_spent(step)}"
    return {"report": [*state["report"], line], "failed": failed}


def report(state: LineageState) -> Update:
    """写一份 Markdown 报告（data/reference/，不进 git）。"""
    session_id = state.get("session_id")
    if not session_id:
        raise RuntimeError("流水线缺少 session_id")
    with connect() as conn:
        counts = conn.execute(
            "SELECT kind, status, count(*) FROM kinship GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall()
        not_found = missing(conn, _ref(state))
        clash = conflicts(conn)
        fan = conn.execute(
            "SELECT kind, a, b, role FROM kinship WHERE source = '书友' ORDER BY kind, a"
        ).fetchall()
        reviewed = conn.execute(
            "SELECT kind, a, b, role, review FROM kinship"
            " WHERE review IS NOT NULL ORDER BY kind, a, b"
        ).fetchall()
        fact_rows = conn.execute(
            "SELECT name, field, previous, value, chapter, verdict, reason"
            " FROM person_facts ORDER BY name, field"
        ).fetchall()
    kinds = {"parent": "父母子女/过继", "marriage": "婚姻", "sibling": "兄弟", "descent": "远支"}
    status = {"pending": "待核", "approved": "已核对", "rejected": "不采用"}
    review_changes = [
        f"{a} → {b}（{role}）：{why}"
        for _, a, b, role, why in reviewed
        if why.startswith(("复核不采用", "由「"))
    ]
    review_unclear = [
        f"{a} → {b}（{role}）：{why}"
        for _, a, b, role, why in reviewed
        if why.startswith("复核查不清")
    ]
    fact_updates = [
        f"{name} · {field}：{before or '（没记）'} → {value}"
        + (f"（第 {chapter} 章）" if chapter else "")
        for name, field, before, value, chapter, verdict, _ in fact_rows
        if verdict == "更新" and value is not None
    ]
    fact_unknown = [
        f"{name} · {field}：{reason}"
        for name, field, _, _, _, verdict, reason in fact_rows
        if verdict == "查不到"
    ]
    parts = [
        f"# 世系流水线报告（{session_id}）",
        "",
        "## 这次做了什么",
        *[f"- {line}" for line in state["report"]],
        "",
        "## 用量与花费",
        f"- 合计：{_usage().text()}",
        "- 价格按 DeepSeek 官方价（deepseek-flash，每百万 token：命中 0.02 元、未命中 1 元、"
        "输出 4 元；高峰时段翻倍）现算，以平台账单为准",
        "",
        "## 家谱表现状",
        *[f"- {kinds[k]} · {status[s]}：{n} 条" for k, s, n in counts],
        "",
        f"## 书里查不到、照书友表补上的（{len(fan)} 条，网页标「据书友整理」）",
        *[f"- {a} → {b}（{role}）" for _, a, b, role in fan],
        "",
        f"## 书友表上有、还没核实的（{len(not_found)} 条，下次跑会核实）",
        *[f"- {c}" for c in not_found],
        "",
        f"## 人物信息已核实（{len({r[0] for r in fact_rows})} 人）",
        f"- 更新 {len(fact_updates)} 项；查不到 {len(fact_unknown)} 项",
        *[f"- {c}" for c in fact_updates],
        "",
        f"## 人物信息查不到、沿用笔记现值（{len(fact_unknown)} 项）",
        *[f"- {c}" for c in fact_unknown],
        "",
        f"## 历次复核改了什么（{len(review_changes)} 处）",
        *[f"- {c}" for c in review_changes],
        "",
        f"## 历次复核查不清、要人看的（{len(review_unclear)} 个）",
        *[f"- {c}" for c in review_unclear],
        "",
        f"## 仍然冲突的（{len(clash)} 处）",
        *[f"- {c}" for c in clash],
        "",
        f"## 模型交不出合格结果、这次跳过的（{len(state['failed'])} 组，下次再跑会重试）",
        *[f"- {c}" for c in state["failed"]],
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{session_id}.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return {"report": [*state["report"], f"【报告】{path.relative_to(PROJECT_ROOT)}"]}


def build_lineage():
    g = StateGraph(LineageState, input_schema=LineageInput)
    for name, fn in [("start", start), ("extract", extract), ("verify", verify),
                     ("review", review), ("fill", fill), ("facts", verify_facts),
                     ("report", report)]:  # fmt: skip
        g.add_node(name, fn)
    g.add_edge(START, "start")
    g.add_edge("start", "extract")
    g.add_edge("extract", "verify")
    g.add_edge("verify", "review")
    g.add_edge("review", "fill")
    g.add_edge("fill", "facts")
    g.add_edge("facts", "report")
    g.add_edge("report", END)
    return g.compile()


lineage = build_lineage()


def main() -> None:
    parser = argparse.ArgumentParser(description="目标家族世系流水线：关系核实 → 人物核实 → 报告")
    parser.add_argument("--reference", help=f"对照清单，默认 {REFERENCE.relative_to(PROJECT_ROOT)}")
    parser.add_argument("--skip-extract", action="store_true", help="不抽新笔记，只核实和复核")
    parser.add_argument("--workers", type=int, default=4, help="同时核实几个人（默认 4）")
    parser.add_argument("--model", help="默认用 NOTES_MODEL")
    args = parser.parse_args()
    session = dt.datetime.now().strftime("世系-%Y%m%d-%H%M%S")
    state: LineageInput = {
        "session_id": session,
        "skip_extract": args.skip_extract,
        "fact_workers": max(1, args.workers),
    }
    if args.reference:
        state["reference"] = args.reference
    if args.model:
        state["model"] = args.model
    token = SESSION.set(session)
    total = Usage()
    usage_token = USAGE.set(total)
    print(f"开始（Langfuse session：{session}）", flush=True)
    try:
        for update in lineage.stream(state, stream_mode="updates"):
            for step in update.values():
                if step and step.get("report"):
                    print(step["report"][-1] + "\n", flush=True)
    finally:
        print(f"合计：{total.text()}", flush=True)
        USAGE.reset(usage_token)
        SESSION.reset(token)
        if LANGFUSE is not None:
            LANGFUSE.flush()


if __name__ == "__main__":
    main()
