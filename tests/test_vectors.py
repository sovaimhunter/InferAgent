"""Milvus 检索测试：重点是"不暴露后文"的过滤。Milvus 没启动时跳过。

向量模型换成一个固定的假函数（每段文字给一个固定向量），测试不依赖 Ollama。
"""

import pytest

from inferagent import vectors
from inferagent.vectors import Record, collection_name, create_collection, insert, search

MODEL = "qwen3-embedding:0.6b"
NAME = "test_vectors_" + collection_name("raw", MODEL)


def fake_embed(texts, model, kind):
    """所有文字都给同一个方向的向量，这样排序只看过滤条件和关键词。"""
    return [[1.0] + [0.0] * 1023 for _ in texts]


@pytest.fixture(scope="module")
def mc():
    try:
        mc = vectors.client()
        _ = mc.list_collections()  # 连一下，确认 Milvus 在运行
    except Exception:
        pytest.skip("Milvus 未启动")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vectors, "embed", fake_embed)
        create_collection(mc, NAME, MODEL, reset=True)
        insert(
            mc,
            NAME,
            MODEL,
            [
                Record(1, 0, 1, 3, "馆长打开了档案室的窗户。"),
                Record(2, 0, 3, 5, "馆长拿着一本空白账簿。"),
                Record(3, 0, 6, 8, "馆长在晚些时候关闭了档案室。"),
            ],
        )
        mc.flush(NAME)
        yield mc
    mc.drop_collection(NAME)


@pytest.mark.parametrize("mode", ["hybrid", "dense", "keyword"])
def test_before_pid_hides_later_records(mc, mode) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vectors, "embed", fake_embed)
        hits = search(mc, NAME, MODEL, "馆长", before_pid=6, limit=10, mode=mode)
    assert sorted(h.id for h in hits) == [1, 2]  # 第 3 条（段落 6–8）在后文，查不到
    assert all(h.last_pid < 6 for h in hits)


def test_window_straddling_cutoff_is_hidden(mc) -> None:
    """窗口只要有一段落在后文（这里第 2 条是段落 3–5，截止在第 5 段之前），整个窗口都不能出现。"""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vectors, "embed", fake_embed)
        hits = search(mc, NAME, MODEL, "馆长", before_pid=5, limit=10, mode="keyword")
    assert [h.id for h in hits] == [1]


def test_keyword_search_finds_exact_name(mc) -> None:
    hits = search(mc, NAME, MODEL, "关闭", limit=1, mode="keyword")
    assert hits[0].id == 3
    assert (hits[0].first_pid, hits[0].last_pid) == (6, 8)


def unlike_embed(texts, model, kind):
    """提问和内容的向量互相垂直（相似度 0），只有命中关键词的结果能过门槛。"""
    vector = [1.0, 0.0] if kind == "document" else [0.0, 1.0]
    return [vector + [0.0] * 1022 for _ in texts]


def test_threshold_keeps_keyword_hits_only(mc) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vectors, "embed", unlike_embed)
        hits = search(mc, NAME, MODEL, "关闭", limit=10, min_similarity=0.75)
    assert [h.id for h in hits] == [3]  # 只有第 3 条含「关闭」
    assert hits[0].keyword and hits[0].similarity == pytest.approx(0.0, abs=1e-3)


def test_threshold_returns_nothing_when_nothing_relevant(mc) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vectors, "embed", unlike_embed)
        assert search(mc, NAME, MODEL, "无关检索", limit=10, min_similarity=0.75) == []
        # 不设门槛时，就算毫不相关也会凑满结果——这正是门槛要解决的问题
        assert len(search(mc, NAME, MODEL, "无关检索", limit=10)) == 3


def test_fallback_returns_closest_when_nothing_passes(mc) -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vectors, "embed", unlike_embed)
        hits = search(mc, NAME, MODEL, "无关检索", limit=10, min_similarity=0.75, fallback=2)
    assert len(hits) == 2
    assert not any(h.confident for h in hits)
