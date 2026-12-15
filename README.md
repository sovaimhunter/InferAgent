# InferAgent

InferAgent 从长篇叙事语料生成可追溯的知识库。它按顺序导入章节和段落，生成结构化笔记，在 PostgreSQL 保存出处，并在 Milvus 上做关键词与向量混合检索。FastAPI 和 React 提供笔记、人物、关系、术语和问答页面。

仓库从空库启动。请使用自己有权处理的语料，运行产物留在本机。

## 新版更新

| 功能 | 现在可以做什么 |
| --- | --- |
| **问答评测** | 用自备题集评估回答正确性、引用支撑、检索召回和查阅有效率。支持调试组与测试组、无检索对照、重判、稳定性对比，以及人工校准表。 |
| **知识库增量更新** | 检查章节和段落是否错位，补写新增笔记，并按影响范围更新已有的人物、组织词条和亲属关系。可先预览更新名单。 |
| **大事时间线** | 从带出处的笔记提取和合并事件，按年代与先后关系排序，在「大事」页查看事件和证据。 |
| **组织词条批处理** | 按所选名单并行生成组织词条，保留引用检查和逐条结果。 |

## 问道评测数据

**2026-12-14 基线。以独立测试组 36 题作为主要结果，全量 54 题包含另外 18 道调试题。** 这是一次历史实验的汇总，供了解评测口径和当前已记录的基线。公开仓库提供评测工具，使用时需自备语料和题集。

| 指标 | 测试组 · 36 题 | 全量 · 54 题 | 测试组验收线 |
| --- | ---: | ---: | ---: |
| 回答正确性 | **0.76** | 0.81 | ≥ 0.70 |
| 引用支撑 | **0.68** | 0.68 | ≥ 0.62 |
| 检索召回 | 0.89 | 0.87 | — |
| 查阅有效率 | 0.35 | 0.34 | — |
| 未完成 | 0 题 | 0 题 | ≤ 1 题 |
| 平均每题作答成本 | ¥0.21 | ¥0.23 | ≤ ¥0.30 |

作答成本不含裁判。回答正确性按评分要点或作答规则计分，属于平均分。检索召回看是否找到了参考段落，查阅有效率看查到的资料是否被最终回答或理由引用。计分实现见 [评测模块](inferagent/eval/)。

### 按题型看结果（全量）

| 题型 | 题数 | 回答正确性 | 引用支撑 |
| --- | ---: | ---: | ---: |
| 材料明确写出的事实 | 14 | 0.90 | 0.66 |
| 需要综合多处证据的问题 | 21 | 0.79 | 0.72 |
| 材料未交代的问题 | 12 | 0.83 | 0.67 |
| 含错误前提的问题 | 4 | 0.67 | 0.58 |
| 超出范围或主观问题 | 3 | 0.67 | 0.72 |

- 仅看前三类时，测试组 31 题的回答正确性为 0.80、引用支撑为 0.67。后两类共 7 题，分数受个别题目结果影响较大。
- 有 1 道综合题缺少评分标准，计入题数，回答正确性按其余有标准的题汇总。表格按基线结束后复筛保留的题目重算。
- 引用支撑沿用本次基线的裁判结果。该裁判与人工判断的一致率为 79%，分歧多数来自裁判判得偏严。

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

人物、关系和术语词条由 `inferagent/write/` 中的流水线从现有笔记生成。可在 `.env` 设置家谱的起始人物、姓氏或重点人物，也可按自己的语料配置组织别名和词头树。

## 增量更新与时间线

```sh
uv run python -m inferagent.pipeline.update --skip-import --plan-only
uv run python -m inferagent.pipeline.update --raw /path/to/your-source.txt
uv run python -m inferagent.write.events --help
```

增量流程先检查原文变化，再更新知识库和受新笔记影响的已有人物、组织和亲属关系。可通过 `CHRONOLOGY_PATH` 指定自备时间框架 JSON，包含 `eras` 数组及可选的 `anchors`。时代条目使用 `name`、`track`、`span`、`note_ids`，可选填 `aliases`、`years`、`doubt`。生成事件后可在前端的「大事」页查看时间线与出处。

## 评测

评测使用自备 Markdown 题集与答案标准。题目表可放在 `evals/candidates.md`，每个类别小标题以 `## 第 1 类` 这类格式开头，表格前四列依次为题号、难度、题目和来源。答案文件 `evals/answers.md` 的每题以 `### q01 题目` 开头，下面可写 `- 必答：`、`- 必须：`、`- 不能：` 和 `- 关键段落：`。正文和评测数据均由使用者本地提供。

```sh
uv run python -m inferagent.eval.experiment --dataset demo --run baseline --smoke
uv run python -m inferagent.eval.calibrate --help
```

完整实验需要配置 Langfuse 和模型。评测分别计算回答正确性和引用支撑，并支持校准表、重判和稳定性对比。可用 `EVAL_CUTOFF_CHAPTER` 设置截断章，用 `EVAL_REFERENCE_SCORE` 指定自己的回归基线。

## 验证

```sh
uv run pytest
cd web && npm run build
```
