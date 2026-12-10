"""检索小评测：用已有笔记当问题，看能不能查到它引用的原文。

为什么可以这样出题：笔记是模型对原文的改写，措辞和原文不同，正好检验"按意思找原文"。
标准答案就是这条笔记引用的段落；检索出的窗口只要和这些段落有重叠，就算查中。

指标：
- 前1命中率：排第一的窗口就查中了
- 前5命中率：前 5 个窗口里有一个查中
- MRR：第一个查中的排第几，取倒数再平均（排第 1 得 1 分，排第 2 得 0.5 分……没查中得 0）

两组问题：
- 条目：笔记条目的内容。现在的条目几乎照抄原文，偏容易
- 概述：每块概述的句子。高度概括、措辞和原文差得远，更接近真实提问

注意：原文语料（--corpus）只有几块时候选窗口很少，分数会偏高；语料越大越接近全书的真实水平。

用法：
    uv run python -m inferagent.eval_retrieval --questions 1-2 --corpus 1-30
    加 --models qwen3-embedding:0.6b bge-m3 同时比较两个向量模型
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from inferagent.db import connect
from inferagent.index_vectors import index_raw, parse_blocks
from inferagent.settings import get_settings
from inferagent.vectors import Hit, client, search

SIZES = (200, 300, 500)
MODES = ("hybrid", "dense", "keyword")
MODE_NAMES = {"hybrid": "混合", "dense": "只按意思", "keyword": "只按字面"}
TOP = 5


@dataclass(frozen=True)
class Question:
    text: str  # 笔记内容
    gold: set[int]  # 标准答案：笔记引用的段落


def first_hit_rank(hits: list[Hit], gold: set[int]) -> int | None:
    """第一个和标准答案段落有重叠的窗口排第几（从 1 开始）；都没有就返回 None。"""
    for rank, h in enumerate(hits, start=1):
        if any(h.first_pid <= p <= h.last_pid for p in gold):
            return rank
    return None


def score(ranks: list[int | None]) -> tuple[float, float, float]:
    n = len(ranks)
    top1 = sum(r == 1 for r in ranks) / n
    top5 = sum(r is not None for r in ranks) / n
    mrr = sum(1 / r for r in ranks if r is not None) / n
    return top1, top5, mrr


def main() -> None:
    parser = argparse.ArgumentParser(description="检索小评测")
    parser.add_argument("--questions", required=True, help="从哪几块的笔记出题，例如 1-2")
    parser.add_argument("--corpus", required=True, help="原文语料的块范围，例如 1-30")
    parser.add_argument("--models", nargs="+", default=[get_settings().embedding_model])
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES))
    args = parser.parse_args()
    question_blocks = parse_blocks(args.questions)
    corpus = parse_blocks(args.corpus)
    mc = client()

    with connect() as conn:
        items = conn.execute(
            "SELECT content, pids FROM note_items WHERE block_no BETWEEN %s AND %s ORDER BY id",
            question_blocks,
        ).fetchall()
        summaries = conn.execute(
            "SELECT s->>'text', s->'pids' FROM block_notes, jsonb_array_elements(summary) s"
            " WHERE block_no BETWEEN %s AND %s ORDER BY block_no",
            question_blocks,
        ).fetchall()
        groups = {
            "条目": [Question(text, set(pids)) for text, pids in items],
            "概述": [Question(text, set(pids)) for text, pids in summaries],
        }
        sizes = "，".join(f"{k} {len(v)} 条" for k, v in groups.items())
        print(f"问题：{sizes}（第 {question_blocks[0]}–{question_blocks[1]} 块的笔记）")
        print(f"原文语料：第 {corpus[0]}–{corpus[1]} 块\n")
        print("模型 | 窗口字数 | 窗口数 | 问题 | 查法 | 前1命中 | 前5命中 | MRR")

        for model in args.models:
            for size in args.sizes:
                name, count, _ = index_raw(conn, mc, model, corpus, size, size // 2)
                for group, questions in groups.items():
                    for mode in MODES:
                        ranks = []
                        for q in questions:
                            hits = search(mc, name, model, q.text, limit=TOP, mode=mode)
                            ranks.append(first_hit_rank(hits, q.gold))
                        top1, top5, mrr = score(ranks)
                        print(
                            f"{model} | {size} | {count} | {group} | {MODE_NAMES[mode]} | "
                            f"{top1:.0%} | {top5:.0%} | {mrr:.2f}"
                        )


if __name__ == "__main__":
    main()
