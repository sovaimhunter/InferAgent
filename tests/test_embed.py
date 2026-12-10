"""向量接口：本机走 Ollama，填了在线 key 就走 OpenAI 兼容接口。都不真的发请求。"""

import httpx
from pydantic import SecretStr

from inferagent import embed as embed_mod
from inferagent.settings import Settings


def fake_settings(monkeypatch, **kw) -> None:
    s = Settings(_env_file=None, **kw)  # type: ignore[call-arg]
    monkeypatch.setattr(embed_mod, "get_settings", lambda: s)


def test_ollama_by_default(monkeypatch) -> None:
    fake_settings(monkeypatch, embedding_base_url="http://ollama")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    monkeypatch.setattr(embed_mod.httpx, "Client", _client(handler))
    assert embed_mod.embed(["港口"], "bge-m3", "query") == [[0.1, 0.2]]
    assert seen["url"] == "http://ollama/api/embed"


def test_online_when_key_set(monkeypatch) -> None:
    fake_settings(
        monkeypatch,
        embedding_base_url="https://api.example.com/v1/",
        embedding_api_key=SecretStr("sk-test"),
        embedding_api_model="BAAI/bge-m3",
    )
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = request.read().decode()
        # 故意乱序返回：要按 index 排回输入顺序
        data = [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]
        return httpx.Response(200, json={"data": data})

    monkeypatch.setattr(embed_mod.httpx, "Client", _client(handler))
    assert embed_mod.embed(["甲", "乙"], "bge-m3", "document") == [[1.0], [2.0]]
    assert seen["url"] == "https://api.example.com/v1/embeddings"
    assert seen["auth"] == "Bearer sk-test"
    assert "BAAI/bge-m3" in seen["body"]


def _client(handler):
    real = httpx.Client

    def make(*args, **kwargs):
        return real(transport=httpx.MockTransport(handler))

    return make
