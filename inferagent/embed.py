"""把文字变成向量：本机走 Ollama；服务器上走在线接口（OpenAI 兼容，比如硅基流动）。

两边是同一个模型（bge-m3），算出来的向量对得上：本机算好的笔记和原文向量搬到服务器，
服务器只需要现场算访客那一句提问。

提问和原文要分开处理：qwen3-embedding 要求在"提问"前面加一句任务说明，原文不加；
bge-m3 两边都不加。用法不对，检索准确度会明显下降。

不同模型算出来的向量不能混在一起比较，所以 Milvus 里每个模型用各自的集合。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

import httpx

from inferagent.settings import get_settings

BATCH = 32  # 一次请求发几段文字


@dataclass(frozen=True)
class ModelSpec:
    dim: int  # 向量有多少个数
    query_prefix: str  # 提问前面要加的说明；原文不加


MODELS = {
    "qwen3-embedding:0.6b": ModelSpec(
        dim=1024,
        query_prefix="Instruct: 根据问题，检索当前作品里相关的原文或笔记\nQuery: ",
    ),
    "bge-m3": ModelSpec(dim=1024, query_prefix=""),
}


def spec(model: str) -> ModelSpec:
    if model not in MODELS:
        raise ValueError(f"没有登记过的向量模型：{model}，已登记的有 {list(MODELS)}")
    return MODELS[model]


def embed(texts: list[str], model: str, kind: Literal["query", "document"]) -> list[list[float]]:
    """kind="query" 是提问，"document" 是原文或笔记。"""
    prefix = spec(model).query_prefix if kind == "query" else ""
    s = get_settings()
    online = bool(s.embedding_api_key.get_secret_value())
    vectors: list[list[float]] = []
    # 本机 Ollama 不走代理：系统代理开着时，httpx 默认连 localhost 也会走代理，回 502
    with httpx.Client(timeout=300, trust_env=online) as client:
        for i in range(0, len(texts), BATCH):
            batch = [prefix + t for t in texts[i : i + BATCH]]
            vectors += _online(client, batch) if online else _ollama(client, batch, model)
    return vectors


RETRIES = 4  # 本机 Ollama 换模型、同时请求太多时会临时回 5xx：等一会儿再试


def _ollama(client: httpx.Client, batch: list[str], model: str) -> list[list[float]]:
    url = f"{get_settings().embedding_base_url}/api/embed"
    response = client.post(url, json={"model": model, "input": batch})
    for attempt in range(RETRIES):
        if response.status_code < 500:
            break
        time.sleep(2 * (attempt + 1))
        response = client.post(url, json={"model": model, "input": batch})
    response.raise_for_status()
    return response.json()["embeddings"]


def _online(client: httpx.Client, batch: list[str]) -> list[list[float]]:
    s = get_settings()
    response = client.post(
        f"{s.embedding_base_url.rstrip('/')}/embeddings",
        headers={"Authorization": f"Bearer {s.embedding_api_key.get_secret_value()}"},
        json={"model": s.embedding_api_model, "input": batch, "encoding_format": "float"},
    )
    response.raise_for_status()
    data = sorted(response.json()["data"], key=lambda d: d["index"])  # 按输入顺序排回来
    return [d["embedding"] for d in data]
