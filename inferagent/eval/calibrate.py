"""裁判校准：人工判一遍，看裁判信不信得过。

1. export：从 Langfuse 里一次实验取约 15 题（按类别轮流挑）的回答和两个裁判的逐条判定
   （答得对不对的每条要点 / 必须 / 不能，引用支撑的每句话），导出成本机 Excel 表格（.xlsx）：
   「说明」页写怎么填、实时算一致率；「校准」页每条判定一行，「人工判定」是下拉框；
   「回答」页每题一行放完整回答。也能导出 .csv（--out 给 .csv 后缀）。
   表格里有回答和原文引用的句子，默认放在 evals/results/ 下（不进 git）。
2. 人在表格里填「人工判定」（不想判的行留空），可在「备注」里写理由。
   规则本身写错了（不是裁判判错）就在备注开头写「规则问题」：这行不算进裁判一致率，单独列出来。
3. agree：读填好的表格，算人工和裁判的一致率（总体 + 按指标），列出不一致的条目。
   目标八九成；不到时先改评分规则，判错才换裁判模型。

用法（项目根目录；连本机 Langfuse 要绕开系统代理）：
    NO_PROXY=localhost,127.0.0.1 uv run python -m inferagent.eval.calibrate export \\
        --run <实验名> [--limit 15] [--out evals/results/calibrate-<实验名>.xlsx]
    uv run python -m inferagent.eval.calibrate agree evals/results/calibrate-<实验名>.xlsx
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from inferagent.eval.judge import answer_text
from inferagent.eval.support import _pids

COLUMNS: tuple[str, ...] = (
    "题号",
    "类别",
    "题目",
    "回答",
    "指标",
    "条目",
    "内容",
    "出处原文",
    "可选判定",
    "裁判判定",
    "裁判理由",
    "人工判定",
    "备注",
    "trace_id",
)
CORRECTNESS, SUPPORT = "答得对不对", "引用支撑"
CHOICES = {
    "必答": ("答到", "部分答到", "没答到"),
    "必须": ("做到", "没做到"),
    "不能": ("没有违反", "违反"),
    "引用": ("支撑", "不支撑", "矛盾"),
}
LIMIT = 15
RESULTS = Path("evals/results")
RULE_PROBLEM = "规则问题"  # 备注以它开头：规则写错了，不算裁判的账


@dataclass
class JudgedAnswer:
    """一道题的回答和裁判的逐条判定（就是写进 Langfuse 分数 metadata 的那些）。"""

    qid: str
    category: int
    question: str
    answer: str  # 裁判看到的回答文字（结论 + 理由 + 还缺什么）
    trace_id: str
    correctness: list[dict] = field(default_factory=list)  # [{kind, text, verdict, reason}]
    citations: list[dict] = field(default_factory=list)  # [{sentence, cites, verdict, reason}]


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------


def pick(answers: list[JudgedAnswer], limit: int = LIMIT) -> list[JudgedAnswer]:
    """按类别轮流挑（每类内按题号），挑满 limit 题；结果按题号排，同一输入结果固定。"""
    by_cat: dict[int, list[JudgedAnswer]] = defaultdict(list)
    for a in sorted(answers, key=lambda a: a.qid):
        by_cat[a.category].append(a)
    chosen: list[JudgedAnswer] = []
    while len(chosen) < limit and any(by_cat.values()):
        for cat in sorted(by_cat):
            if by_cat[cat] and len(chosen) < limit:
                chosen.append(by_cat[cat].pop(0))
    return sorted(chosen, key=lambda a: a.qid)


def table_rows(
    answers: list[JudgedAnswer], sources: dict[str, str] | None = None
) -> list[dict[str, str]]:
    """sources：引用的 key（n笔记号 / p段落号-段落号）→「第几章 + 笔记或原文」，
    引用那几行照抄进「出处原文」。"""
    sources = sources or {}
    rows: list[dict[str, str]] = []
    for a in answers:
        items: list[tuple[str, str, str, dict]] = []
        seen: dict[str, int] = defaultdict(int)
        for d in a.correctness:
            if "error" in d:  # 判分失败：没有逐条判定
                continue
            seen[d["kind"]] += 1
            items.append((CORRECTNESS, f"{d['kind']} {seen[d['kind']]}", d["text"], d))
        for i, d in enumerate((d for d in a.citations if "error" not in d), 1):
            cites = "、".join(d.get("cites") or [])
            items.append(
                (SUPPORT, f"引用 {i}", f"{d['sentence']}（{cites}）", d | {"kind": "引用"})
            )
        for n, (metric, label, content, d) in enumerate(items):
            rows.append(
                {
                    "题号": a.qid,
                    "类别": str(a.category),
                    "题目": a.question if n == 0 else "",
                    "回答": a.answer if n == 0 else "",
                    "指标": metric,
                    "条目": label,
                    "内容": content,
                    "出处原文": "\n".join(
                        sources.get(k, f"{k}：（没找到）") for k in d.get("cites") or []
                    )
                    if metric == SUPPORT
                    else "",
                    "可选判定": " / ".join(CHOICES[d["kind"]]),
                    "裁判判定": d["verdict"],
                    "裁判理由": d.get("reason", ""),
                    "人工判定": "",
                    "备注": "",
                    "trace_id": a.trace_id,
                }
            )
    return rows


def write_table(
    answers: list[JudgedAnswer],
    path: Path,
    sources: dict[str, str] | None = None,
    filled: Path | None = None,
) -> int:
    """写表格，返回写了几行判定。后缀 .xlsx 写 Excel，其余写 CSV（带 BOM）。
    filled：已经填了一部分的旧表格，按（题号, 条目）把人工判定和备注搬过来。"""
    rows = table_rows(answers, sources)
    if filled is not None:
        old = {(r["题号"], r["条目"]): r for r in read_table(filled)}
        for r in rows:
            if prev := old.get((r["题号"], r["条目"])):
                r["人工判定"], r["备注"] = prev.get("人工判定", ""), prev.get("备注", "")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".xlsx":
        _write_xlsx(answers, rows, path)
        return len(rows)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(COLUMNS))
        w.writeheader()
        w.writerows(rows)
    return len(rows)


# Excel「校准」页的列：(列名, 宽度)。回答太长，单独放「回答」页；trace_id 隐藏。
SHEET_COLUMNS: tuple[tuple[str, int], ...] = (
    ("题号", 6),
    ("类别", 5),
    ("题目", 22),
    ("指标", 11),
    ("条目", 8),
    ("内容", 40),
    ("出处原文", 60),
    ("裁判判定", 10),
    ("裁判理由", 48),
    ("人工判定", 11),
    ("备注", 28),
    ("可选判定", 20),
    ("trace_id", 10),
)


def _write_xlsx(answers: list[JudgedAnswer], rows: list[dict[str, str]], path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    font, bold = Font(name="Arial", size=11), Font(name="Arial", size=11, bold=True)
    header_fill = PatternFill("solid", fgColor="D9E1F2")
    to_fill = PatternFill("solid", fgColor="FFF2CC")  # 人要填的格子：浅黄
    band = PatternFill("solid", fgColor="F2F2F2")  # 隔一题换底色，一眼分清哪几行是同一题
    wrap = Alignment(wrap_text=True, vertical="top")
    line = Side(style="thin", color="BFBFBF")
    box = Border(top=line, bottom=line, left=line, right=line)
    col = {name: get_column_letter(i) for i, (name, _) in enumerate(SHEET_COLUMNS, 1)}
    last = len(rows) + 1

    wb = Workbook()
    guide = wb.active
    assert guide is not None
    guide.title = "说明"
    ws = wb.create_sheet("校准")
    full = wb.create_sheet("回答")

    # 校准页
    for i, (name, width) in enumerate(SHEET_COLUMNS, 1):
        c = ws.cell(row=1, column=i, value=name)
        c.font, c.fill, c.border, c.alignment = bold, header_fill, box, wrap
        ws.column_dimensions[get_column_letter(i)].width = width
    ws.column_dimensions[col["trace_id"]].hidden = True
    answer_row = {a.qid: n for n, a in enumerate(answers, 2)}
    banded, qid_before = False, None
    for r, row in enumerate(rows, 2):
        if row["题号"] != qid_before:
            banded, qid_before = not banded, row["题号"]
        for i, (name, _) in enumerate(SHEET_COLUMNS, 1):
            value = row[name]
            if name == "题目" and not value:
                value = None
            c = ws.cell(row=r, column=i, value=value)
            c.font, c.border, c.alignment = font, box, wrap
            if name in ("人工判定", "备注"):
                c.fill = to_fill
            elif banded:
                c.fill = band
        link = ws.cell(row=r, column=1)
        link.hyperlink = f"#回答!D{answer_row[row['题号']]}"  # 点题号跳到完整回答
        link.font = Font(name="Arial", size=11, color="0563C1", underline="single")
        choices = row["可选判定"].replace(" / ", ",")
        dv = DataValidation(type="list", formula1=f'"{choices}"', allow_blank=True)
        dv.error, dv.errorTitle = f"只能填：{row['可选判定']}", "人工判定"
        ws.add_data_validation(dv)
        dv.add(f"{col['人工判定']}{r}")
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(SHEET_COLUMNS))}{last}"

    # 回答页
    for i, (name, width) in enumerate((("题号", 6), ("类别", 5), ("题目", 30), ("回答", 110)), 1):
        c = full.cell(row=1, column=i, value=name)
        c.font, c.fill, c.border = bold, header_fill, box
        full.column_dimensions[get_column_letter(i)].width = width
    for r, a in enumerate(answers, 2):
        for i, value in enumerate((a.qid, a.category, a.question, a.answer), 1):
            c = full.cell(row=r, column=i, value=value)
            c.font, c.border, c.alignment = font, box, wrap
    full.freeze_panes = "A2"

    # 说明页：怎么填 + 实时一致率（公式，填一行就变）
    h, g, b, m = (
        f"校准!${col[k]}$2:${col[k]}${last}" for k in ("人工判定", "裁判判定", "备注", "指标")
    )
    judged = f'(TRIM({h})<>"")*(LEFT(TRIM({b}),4)<>"{RULE_PROBLEM}")'
    lines: list[tuple[str, str | None]] = [
        ("怎么填", None),
        ("1. 到「校准」页，每行是裁判的一条判定。点题号能跳到「回答」页看完整回答。", None),
        ("2. 在浅黄色的「人工判定」里点下拉框选一个词；不想判的行空着就行。", None),
        (
            f"3. 觉得是评分规则本身写错了（不是裁判判错），在「备注」开头写「{RULE_PROBLEM}」。",
            None,
        ),
        ("4. 填完保存，跑：uv run python -m inferagent.eval.calibrate agree <这个文件>", None),
        ("", None),
        ("示例（照这个格式填）", None),
        (
            "条目：不能 1；裁判判定：违反；人工判定：没有违反；备注：规则问题：原文能推出两人有关",
            None,
        ),
        ("", None),
        ("一致率（规则问题的行不算）", None),
        ("已判", f"=SUMPRODUCT({judged})"),
        ("一致", f"=SUMPRODUCT({judged}*(TRIM({h})=TRIM({g})))"),
        ("总体一致率", '=IF(B11=0,"—",B12/B11)'),  # B11 已判、B12 一致
        (
            "答得对不对",
            f'=IFERROR(SUMPRODUCT({judged}*(TRIM({h})=TRIM({g}))*({m}="{CORRECTNESS}"))'
            f'/SUMPRODUCT({judged}*({m}="{CORRECTNESS}")),"—")',
        ),
        (
            "引用支撑",
            f'=IFERROR(SUMPRODUCT({judged}*(TRIM({h})=TRIM({g}))*({m}="{SUPPORT}"))'
            f'/SUMPRODUCT({judged}*({m}="{SUPPORT}")),"—")',
        ),
        ("规则问题", f'=SUMPRODUCT((TRIM({h})<>"")*(LEFT(TRIM({b}),4)="{RULE_PROBLEM}"))'),
        ("还没判", f'=ROWS({h})-SUMPRODUCT((TRIM({h})<>"")*1)'),
    ]
    guide.column_dimensions["A"].width = 90
    guide.column_dimensions["B"].width = 12
    for r, (text, formula) in enumerate(lines, 1):
        a = guide.cell(row=r, column=1, value=text)
        a.font = (
            bold
            if text in ("怎么填", "示例（照这个格式填）", "一致率（规则问题的行不算）")
            else font
        )
        if formula:
            v = guide.cell(row=r, column=2, value=formula)
            v.font = bold
            if r in (13, 14, 15):
                v.number_format = "0%"
    wb.active = 1  # 打开就是「校准」页
    wb.save(path)


def read_table(path: Path) -> list[dict[str, str]]:
    """读填好的表格（.xlsx 读「校准」页，其余按 CSV），每行一个 dict，空格子是空字符串。"""
    if path.suffix != ".xlsx":
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    from openpyxl import load_workbook

    ws = load_workbook(path, read_only=True)["校准"]
    it = ws.iter_rows(values_only=True)
    header = [str(x) for x in next(it)]
    return [
        {k: "" if v is None else str(v) for k, v in zip(header, row, strict=False)}
        for row in it
        if any(v is not None for v in row)
    ]


# ---------------------------------------------------------------------------
# 一致率
# ---------------------------------------------------------------------------


@dataclass
class Agreement:
    agreed: int
    total: int
    unfilled: int
    by_metric: dict[str, tuple[int, int]]  # 指标 → (一致, 填了的)
    disagreements: list[dict[str, str]]  # 不一致的行（原样的表格行）
    rule_problems: list[dict[str, str]] = field(default_factory=list)  # 备注说规则写错的行（不算）

    @property
    def rate(self) -> float | None:
        return self.agreed / self.total if self.total else None

    def report(self) -> str:
        def pct(a: int, t: int) -> str:
            return f"{a / t:.0%}（{a}/{t}）" if t else "—（0/0）"

        lines = [f"总体一致率 {pct(self.agreed, self.total)}，{self.unfilled} 行没填"]
        lines += [f"  {m} {pct(a, t)}" for m, (a, t) in self.by_metric.items()]
        if self.disagreements:
            lines.append(f"不一致 {len(self.disagreements)} 条：")
            for d in self.disagreements:
                note = f"（备注：{d['备注']}）" if d.get("备注") else ""
                lines.append(
                    f"  {d['题号']} {d['条目']}：裁判「{d['裁判判定']}」，人工「{d['人工判定']}」"
                    f"—— {d['内容']}{note}"
                )
        if self.rule_problems:
            lines.append(f"规则问题 {len(self.rule_problems)} 条（不算进一致率，要改评分规则）：")
            for d in self.rule_problems:
                lines.append(
                    f"  {d['题号']} {d['条目']}：裁判「{d['裁判判定']}」，人工「{d['人工判定']}」"
                    f"—— {d['备注']}"
                )
        return "\n".join(lines)


def _allowed(row: dict[str, str]) -> tuple[str, ...]:
    kind = (row.get("条目") or "").split(" ")[0]
    if kind in CHOICES:
        return CHOICES[kind]
    return tuple(x.strip() for x in (row.get("可选判定") or "").split("/") if x.strip())


def agreement(path: Path) -> Agreement:
    """读填好的表格。人工判定空着的行不算；填了不认识的词就报错（指出第几行）。"""
    rows = read_table(path)
    by_metric: dict[str, list[int]] = {}
    disagreements: list[dict[str, str]] = []
    rule_problems: list[dict[str, str]] = []
    unfilled = 0
    bad: list[str] = []
    for line, r in enumerate(rows, 2):  # 第 1 行是表头
        human = (r.get("人工判定") or "").strip()
        metric = r.get("指标") or ""
        counts = by_metric.setdefault(metric, [0, 0])
        if not human:
            unfilled += 1
            continue
        if human not in _allowed(r):
            bad.append(f"第 {line} 行（{r.get('题号')} {r.get('条目')}）填的是「{human}」")
            continue
        if (r.get("备注") or "").strip().startswith(RULE_PROBLEM):
            rule_problems.append(r | {"人工判定": human})
            continue
        counts[1] += 1
        if human == (r.get("裁判判定") or "").strip():
            counts[0] += 1
        else:
            disagreements.append(r | {"人工判定": human})
    if bad:
        allowed = "；".join(f"{k}：{' / '.join(v)}" for k, v in CHOICES.items())
        raise ValueError("人工判定填了不认识的词：" + "；".join(bad) + f"。能填的：{allowed}")
    return Agreement(
        agreed=sum(a for a, _ in by_metric.values()),
        total=sum(t for _, t in by_metric.values()),
        unfilled=unfilled,
        by_metric={m: (a, t) for m, (a, t) in by_metric.items() if t},
        disagreements=disagreements,
        rule_problems=rule_problems,
    )


# ---------------------------------------------------------------------------
# 从 Langfuse 取（只读）
# ---------------------------------------------------------------------------


def _json(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


def _verdicts(lf: Any, trace_id: str, name: str) -> list[dict]:
    scores = lf.api.scores.get_many(trace_id=trace_id, name=name, fields="details", limit=5).data
    for s in scores:
        meta = s.metadata if isinstance(s.metadata, dict) else {}
        if meta.get("verdicts"):
            return list(meta["verdicts"])
    return []


def fetch(lf: Any, run: str, days: int = 30) -> list[JudgedAnswer]:
    """取一次实验里每道答完、有裁判判定的题。"""
    since = dt.datetime.now(dt.UTC) - dt.timedelta(days=days)
    exps = lf.api.experiments.list(from_start_time=since, name=run, limit=5).data
    if not exps:
        raise SystemExit(f"{days} 天内没有叫「{run}」的实验")
    items, cursor = [], None
    while True:
        page = lf.api.experiments.list_items(
            from_start_time=exps[0].start_time or since,  # 时间窗越小，ClickHouse 越扛得住
            experiment_id=exps[0].id,
            fields="core,io",
            limit=20,  # 带完整回答，一页 100 条会撑爆本机 ClickHouse 内存（422 Request timed out）
            cursor=cursor,
        )
        items += [it.dict() for it in page.data]
        cursor = getattr(page.meta, "cursor", None) if getattr(page, "meta", None) else None
        if not cursor or not page.data:
            break
    out = []
    for it in items:
        output = _json(it.get("output")) or {}
        answer = output.get("answer") if isinstance(output, dict) else None
        if not answer:  # 没答完的题没有判定
            continue
        meta = lf.api.dataset_items.get(it["experimentItemId"]).metadata or {}
        trace = it["traceId"]
        judged = JudgedAnswer(
            qid=meta.get("qid", ""),
            category=int(meta.get("category") or 0),
            question=(_json(it.get("input")) or {}).get("question", ""),
            answer=answer_text(answer),
            trace_id=trace,
            correctness=_verdicts(lf, trace, "correctness") or _verdicts(lf, trace, "judge_failed"),
            citations=_verdicts(lf, trace, "citation_support"),
        )
        if any("error" not in d for d in judged.correctness + judged.citations):
            out.append(judged)
    return out


def source_texts(answers: list[JudgedAnswer]) -> dict[str, str]:
    """引用的出处 → 「key（第几章）：笔记内容 / 原文」。只在本机读 PostgreSQL，表格不进 git。"""
    keys = {k for a in answers for d in a.citations for k in d.get("cites") or []}
    note_ids = {int(k[1:]) for k in keys if k.startswith("n") and k[1:].isdigit()}
    pids = {p for k in keys if k.startswith("p") for p in _pids(k)}
    from inferagent.db import connect

    with connect() as conn:
        notes = {
            nid: (content, note_pids)
            for nid, content, note_pids in conn.execute(
                "SELECT id, content, pids FROM note_items WHERE id = ANY(%s)", (sorted(note_ids),)
            ).fetchall()
        }
        pids |= {p for _, note_pids in notes.values() for p in (note_pids or [])[:1]}
        paras = {
            pid: (chapter, text)
            for pid, chapter, text in conn.execute(
                "SELECT pid, chapter, text FROM paragraphs WHERE pid = ANY(%s)", (sorted(pids),)
            ).fetchall()
        }

    def chapter(pid: int | None) -> str:
        name = paras.get(pid, ("", ""))[0] if pid is not None else ""
        return name.split(" ")[0] if name else "章节不明"

    out: dict[str, str] = {}
    for k in keys:
        if k.startswith("n") and k[1:].isdigit() and int(k[1:]) in notes:
            content, note_pids = notes[int(k[1:])]
            out[k] = f"{k}（笔记，{chapter((note_pids or [None])[0])}）：{content}"
        elif k.startswith("p") and (ps := _pids(k)):
            text = "".join(paras[p][1] for p in ps if p in paras)
            out[k] = f"{k}（原文，{chapter(ps[0])}）：{text}"
    return out


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="裁判校准：导出给人工判 / 算一致率")
    sub = p.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="从一次实验导出回答和裁判逐条判定")
    ex.add_argument("--run", required=True, help="Langfuse 里的实验名")
    ex.add_argument("--limit", type=int, default=LIMIT, help="导出几题（按类别轮流挑）")
    ex.add_argument("--out", type=Path, help="表格路径，默认 evals/results/calibrate-<实验名>.xlsx")
    ex.add_argument("--days", type=int, default=30, help="往前找几天内开始的实验")
    ex.add_argument("--keep", type=Path, help="已经填了一部分的旧表格：把人工判定和备注搬进新表")
    ag = sub.add_parser("agree", help="读填好的表格，算人工和裁判的一致率")
    ag.add_argument("table", type=Path)
    args = p.parse_args(argv)

    if args.cmd == "agree":
        try:
            print(agreement(args.table).report())
        except ValueError as exc:
            sys.exit(str(exc))
        return

    from inferagent.notes.graph import LANGFUSE  # 只有 export 要连 Langfuse

    if LANGFUSE is None:
        sys.exit(".env 没配 Langfuse（LANGFUSE_HOST / PUBLIC_KEY / SECRET_KEY）")
    judged = fetch(LANGFUSE, args.run, args.days)
    if not judged:
        sys.exit(f"实验「{args.run}」里没有带裁判逐条判定的题")
    chosen = pick(judged, args.limit)
    out = args.out or RESULTS / f"calibrate-{args.run}.xlsx"
    n = write_table(chosen, out, source_texts(chosen), args.keep)
    cats = sorted({a.category for a in chosen})
    print(
        f"实验 {args.run}：{len(judged)} 题有裁判判定，导出 {len(chosen)} 题"
        f"（{', '.join(a.qid for a in chosen)}；类别 {cats}），{n} 条判定 → {out}"
    )
    print("在「人工判定」一列填可选判定里的词（不判的行留空），填完跑：")
    print(f"  uv run python -m inferagent.eval.calibrate agree {out}")


if __name__ == "__main__":
    main()
