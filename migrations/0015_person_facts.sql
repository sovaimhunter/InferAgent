-- 0015：人物信息核实的结果（境界、生死、身份）。Agent 从最新章节往前查笔记和原文核实，每项带依据。
-- 和世系、列传一样只给网站展示：不写回笔记、不进向量库、问答 Agent 不用。
CREATE TABLE person_facts (
  name        text        NOT NULL,
  field       text        NOT NULL CHECK (field IN ('境界', '生死', '身份')),
  value       text,                          -- 核实后的值；查不到为空（网页沿用笔记现算的值）
  chapter     integer,                       -- 依据的章节
  verdict     text        NOT NULL CHECK (verdict IN ('一致', '更新', '查不到')),
  previous    text,                          -- 核实前网页显示的值（报告里写「从什么改成什么」）
  reason      text        NOT NULL,          -- 一句话理由
  note_ids    bigint[]    NOT NULL DEFAULT '{}',
  pids        integer[]   NOT NULL DEFAULT '{}',
  upto_block  integer     NOT NULL,          -- 核实时笔记读到第几块；这个人之后没有新笔记就不再核实
  checked_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (name, field)
);
