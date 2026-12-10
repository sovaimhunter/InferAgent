"""Milvus：存向量、做混合检索。

每条记录同时有两种"索引"：
- dense：向量模型算出的向量，用来"按意思"找（措辞不同也能找到）
- sparse：Milvus 用 BM25 从 text 自动算出来的关键词向量，用来"按字面"找（人名、法宝名要精确命中）
两路结果用 RRF 合并排序，这就是混合检索；再按相关度门槛去掉不相关的（见 search）。

集合按"内容 + 向量模型 + 窗口大小"分开，例如 raw_qwen3_embedding_0_6b_300、notes_bge_m3，
因为不同模型的向量不能放在一起比较。

每条记录都带段落范围 first_pid、last_pid：
- 查到以后能点回原文
- 写笔记时用 last_pid < 当前块第一段 过滤，后文进不了检索结果
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal

from pymilvus import DataType, Function, FunctionType, MilvusClient

from inferagent.embed import embed, spec
from inferagent.settings import get_settings

MAX_TEXT = 8000  # text 字段最长多少字节（Milvus 的 VARCHAR 按字节算）
RRF_K = 60  # RRF 合并时的平滑参数，常用默认值


def client() -> MilvusClient:
    return MilvusClient(uri=get_settings().milvus_uri)


def collection_name(kind: Literal["raw", "notes"], model: str, size: int | None = None) -> str:
    """例如 raw_qwen3_embedding_0_6b_300、notes_qwen3_embedding_0_6b。

    Milvus 的集合名只能用字母、数字、下划线。
    """
    name = f"{kind}_{re.sub(r'[^0-9a-zA-Z]+', '_', model)}"
    return f"{name}_{size}" if size else name


def create_collection(mc: MilvusClient, name: str, model: str, *, reset: bool = False) -> None:
    """建集合。reset=True 时先删掉同名的旧集合（重建原文窗口时用）。"""
    if mc.has_collection(name):
        if not reset:
            return
        mc.drop_collection(name)

    schema = MilvusClient.create_schema(auto_id=False)
    schema.add_field("id", DataType.INT64, is_primary=True)  # 原文窗口序号 / 笔记条目 id
    schema.add_field("block_no", DataType.INT64)  # 笔记属于第几块；原文窗口填 0
    schema.add_field("first_pid", DataType.INT64)
    schema.add_field("last_pid", DataType.INT64)
    schema.add_field(
        "text",
        DataType.VARCHAR,
        max_length=MAX_TEXT,
        enable_analyzer=True,
        analyzer_params={"type": "chinese"},  # BM25 用中文分词
    )
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=spec(model).dim)
    schema.add_function(
        Function(
            name="bm25",
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=["sparse"],
        )
    )

    index = MilvusClient.prepare_index_params()
    index.add_index("dense", index_type="AUTOINDEX", metric_type="COSINE")
    index.add_index("sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    mc.create_collection(name, schema=schema, index_params=index)


@dataclass(frozen=True)
class Record:
    id: int
    block_no: int
    first_pid: int
    last_pid: int
    text: str


def insert(mc: MilvusClient, name: str, model: str, records: list[Record]) -> None:
    """算出向量后写入（同一编号已存在就覆盖）。

    text 太长时截断（只影响检索，原文以 PostgreSQL 为准）。
    """
    if not records:
        return
    vectors = embed([r.text for r in records], model, "document")
    rows = [
        {
            "id": r.id,
            "block_no": r.block_no,
            "first_pid": r.first_pid,
            "last_pid": r.last_pid,
            "text": r.text.encode("utf-8")[: MAX_TEXT - 4].decode("utf-8", errors="ignore"),
            "dense": v,
        }
        for r, v in zip(records, vectors, strict=True)
    ]
    mc.upsert(name, rows)  # 编号已存在就覆盖：重跑不会产生重复


@dataclass(frozen=True)
class Hit:
    id: int
    block_no: int
    first_pid: int
    last_pid: int
    text: str
    score: float  # 排序用的分数：hybrid 是 RRF 合并分，dense 是相似度，keyword 是 BM25 分
    similarity: float | None  # 向量相似度（0–1，越大越像）；这条没出现在按意思那一路时为 None
    keyword: bool  # 是否命中关键词（出现在按字面那一路的结果里）
    confident: bool = True  # False：门槛之上一条都没有，这是兜底返回的"最接近的几条"


def search(
    mc: MilvusClient,
    name: str,
    model: str,
    query: str,
    *,
    before_pid: int | None = None,
    limit: int = 5,
    mode: Literal["hybrid", "dense", "keyword"] = "hybrid",
    min_similarity: float | None = None,
    fallback: int = 0,
    exclude_ids: Collection[int] = (),
    only_ids: Collection[int] | None = None,
) -> list[Hit]:
    """查最相关的 limit 条。

    mode：hybrid 两路合并（默认）；dense 只按意思；keyword 只按字面。后两种用来做对比评测。
    before_pid：只要 last_pid 小于它的记录（写笔记时不暴露后文）。
    min_similarity：相关度门槛。命中关键词的一律保留；没命中关键词的，向量相似度达到门槛才保留。
        实测（前 30 块原文窗口）：相关结果 96% 命中关键词，不相关的只有 17% 命中；
        原文窗口门槛 0.75 时保留 97% 的相关结果、挡掉 78% 的不相关结果。
    fallback：门槛之上一条都没有时，改为返回相似度最高的这么多条，并标记 confident=False。
        早期前文少，什么都不返回会让模型凭空判断；宁可多花点 token，也给它最接近的几条参考。
    exclude_ids：不要这些记录（已经看过的不再返回，多搜几次就能往后翻出新的）。
    only_ids：只在这些记录里查（比如某个人的全部笔记里，和问题最相关的几条）。

    两路分别查、在代码里用 RRF 合并（而不是用 Milvus 自带的混合检索），
    是为了保留每条结果的原始相似度和"是否命中关键词"，门槛要用到它们。
    """
    conditions = [f"last_pid < {int(before_pid)}"] if before_pid is not None else []
    if exclude_ids:
        conditions.append(f"id not in {sorted(int(i) for i in exclude_ids)}")
    if only_ids is not None:
        conditions.append(f"id in {sorted(int(i) for i in only_ids)}")
    expr = " and ".join(conditions)
    fields = ["block_no", "first_pid", "last_pid", "text"]
    mc.load_collection(name)
    pool = limit * 3  # 每一路多取一些候选，过滤之后还能剩够 limit 条

    def run(data: list, field: str, metric: str) -> list[dict]:
        return mc.search(
            name,
            data=data,
            anns_field=field,
            search_params={"metric_type": metric},
            filter=expr,
            limit=pool,
            output_fields=fields,
        )[0]

    dense = run(embed([query], model, "query"), "dense", "COSINE") if mode != "keyword" else []
    keyword = run([query], "sparse", "BM25") if mode != "dense" else []

    # RRF：每一路里排第 r 名，得 1 / (RRF_K + r) 分，两路相加
    rrf: dict[int, float] = {}
    for results in (dense, keyword):
        for rank, r in enumerate(results, start=1):
            rrf[r["id"]] = rrf.get(r["id"], 0.0) + 1 / (RRF_K + rank)
    similarity = {r["id"]: r["distance"] for r in dense}
    keyword_ids = {r["id"] for r in keyword}
    entity = {r["id"]: r["entity"] for r in [*dense, *keyword]}
    raw_score = {r["id"]: r["distance"] for r in [*keyword, *dense]}  # 单路时用原始分数排序

    def keep(rid: int) -> bool:
        if min_similarity is None or rid in keyword_ids:
            return True
        return similarity.get(rid, 0.0) >= min_similarity

    order = rrf if mode == "hybrid" else raw_score
    ranked = sorted((rid for rid in order if keep(rid)), key=lambda rid: -order[rid])[:limit]
    confident = True
    if not ranked and fallback:
        # 兜底：按相似度从高到低取（只命中关键词、没有相似度的排后面）
        ranked = sorted(order, key=lambda rid: (-similarity.get(rid, -1.0), -order[rid]))
        ranked, confident = ranked[:fallback], False
    return [
        Hit(
            id=rid,
            block_no=entity[rid]["block_no"],
            first_pid=entity[rid]["first_pid"],
            last_pid=entity[rid]["last_pid"],
            text=entity[rid]["text"],
            score=order[rid],
            similarity=similarity.get(rid),
            keyword=rid in keyword_ids,
            confident=confident,
        )
        for rid in ranked
    ]
