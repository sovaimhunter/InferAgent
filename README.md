# InferAgent

InferAgent 从长篇叙事语料生成可追溯的知识库。它按顺序导入章节和段落，生成结构化笔记，在 PostgreSQL 保存出处，并在 Milvus 上做关键词与向量混合检索。FastAPI 和 React 提供笔记、人物、关系、术语和问答页面。

仓库从空库启动。请使用自己有权处理的语料，运行产物留在本机。

## 启动

需要 Python 3.13+、uv、Node.js、Docker Compose，以及可用的对话和嵌入模型。

```sh
cp .env.example .env
# 配置数据库密码、MinIO 密码及模型连接参数
docker compose up -d --wait
uv sync --locked
uv run python -m inferagent.db
uv run uvicorn inferagent.api.app:app --reload
```

在另一个终端启动前端，打开 Vite 输出的本地地址。

```sh
cd web
npm ci
npm run dev
```

## 导入自己的语料

将 UTF-8 文本放到 `data/raw/source.txt`，或传给 `--raw`。章节标题采用 `第一章 标题` 的格式，正文每段以两个全角空格起头，正文章号从一开始连续编号。要保留特定番外，可在 `inferagent/clean.py` 的 `EXTRAS` 中登记标题。

```sh
uv run python -m inferagent.pipeline.graph --raw /path/to/your-source.txt
```

本机嵌入默认使用 Ollama 的 `bge-m3`。也可通过 `.env` 指定兼容接口。模型根据导入的语料生成笔记，问答检索按所选章节限制范围，并附出处。继续导入时，流水线先检查已导入章节的段落编号，再补齐新增内容。

人物、关系和术语词条由 `inferagent/write/` 中的流水线从现有笔记生成。可在 `.env` 设置家谱的起始人物、姓氏或重点人物，也可按自己的语料配置组织别名和词头树。评测题集可放在 `evals/questions.csv`，列名为 `id,难度,截断章,题目,必答内容,关键段落号,备注`。

## 验证

```sh
uv run pytest
cd web && npm run build
```
