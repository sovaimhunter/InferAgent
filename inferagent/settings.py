"""项目配置：从项目根目录的 .env 读取。

密钥只在这里读取，不打印、不写进日志或 trace。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # 原文：raw_novel_path 是导入前的原件（不改动），novel_path 是清理后的（由 clean.py 生成）
    raw_novel_path: Path = PROJECT_ROOT / "data" / "raw" / "source.txt"
    novel_path: Path = PROJECT_ROOT / "source.txt"

    lineage_surname: str = ""
    lineage_root: str = ""
    chronology_path: Path | None = None
    focus_character: str = ""

    # 对话模型（阿里云百炼的 OpenAI 兼容接口）
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = ""
    openai_default_model: str = ""
    notes_model: str = ""  # 写笔记用的模型；不填就用 openai_default_model
    notes_thinking: bool = True  # 写笔记时是否打开模型的"思考"

    # 模型走哪家的接口：deepseek=DeepSeek 官方；openai=上面的 OpenAI 兼容接口（百炼）。
    # 不填就按模型名：deepseek 开头走官方，其余走百炼。
    # 百炼也上架了 deepseek 模型（有免费额度时用），
    # 这时 NOTES_MODEL 写百炼的模型名，NOTES_PROVIDER=openai。
    notes_provider: Literal["deepseek", "openai", ""] = ""

    # 判分模型（道论推理测试集）：和答题模型不是同一个，避免"自己给自己判卷"偏宽
    judge_model: str = "deepseek-v4-pro"
    judge_thinking: bool = True
    support_thinking: bool = True
    eval_cutoff_chapter: int | None = None
    eval_reference_score: float | None = None

    # DeepSeek 官方接口
    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_base_url: str = "https://api.deepseek.com"

    # PostgreSQL（compose.yaml 启动）
    postgres_host: str = "127.0.0.1"
    postgres_port: int = 15432
    postgres_db: str = "inferagent"
    postgres_user: str = "inferagent"
    postgres_password: SecretStr = SecretStr("")

    ask_db_path: Path = PROJECT_ROOT / "data" / "ask.sqlite3"
    ask_trial_api_key: SecretStr = SecretStr("")  # 配置后才开放匿名试用
    ask_trial_trust_proxy: bool = False  # 仅对始终重写 X-Real-IP 的反代开启

    # 向量模型：默认本机 Ollama。
    # 服务器上没有 Ollama，提问的向量改走在线接口（硅基流动，OpenAI 兼容）：
    # 填了 EMBEDDING_API_KEY 就走在线，EMBEDDING_BASE_URL 写在线地址，
    # EMBEDDING_API_MODEL 写在线那边的模型名。EMBEDDING_MODEL 不变（集合名按它取）。
    embedding_base_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3"
    embedding_api_key: SecretStr = SecretStr("")
    embedding_api_model: str = ""

    # Milvus（compose.yaml 启动）
    milvus_uri: str = "http://127.0.0.1:19531"

    # Langfuse（本机自部署）
    langfuse_host: str = ""
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")

    def postgres_conninfo(self, dbname: str | None = None) -> str:
        """psycopg 的连接参数。包含密码，只交给驱动，不要打印。"""
        return (
            f"host={self.postgres_host} port={self.postgres_port} "
            f"dbname={dbname or self.postgres_db} user={self.postgres_user} "
            f"password={self.postgres_password.get_secret_value()}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
