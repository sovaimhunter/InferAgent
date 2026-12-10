-- 0008：撰写 Agent 写的展示内容（人物列传等）。
-- 只给网站展示，不进笔记、不进向量库、不给问答 Agent 当事实引用（LLM 写错一句会被反复当成事实）。
-- 同一个对象重写时整行覆盖。
CREATE TABLE writeups (
  kind        text        NOT NULL,          -- person（以后还有 faction 等）
  name        text        NOT NULL,
  content     jsonb       NOT NULL,          -- 结构见 inferagent/write/schema.py
  upto_block  integer     NOT NULL,          -- 写的时候笔记读到第几块
  model       text        NOT NULL,
  created_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (kind, name)
);
