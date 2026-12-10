-- 0016：词头表。书里值得单独写一页的东西（人物、势力、道统、神通……），列传、势力志、道论讲解从这里取名单。
-- 模型几十个一组判断类型、认别名，先是 pending（待核），用户过目后改成 approved；rejected 的以后不再收。
-- 和 writeups 一样只给网站用：不写回笔记、不进向量库、问答 Agent 不用。
CREATE TABLE headwords (
  name          text        PRIMARY KEY,             -- 正名
  type          text        NOT NULL CHECK (type IN
                  ('人物', '势力', '道统', '神通', '法宝', '地点', '概念', '不收')),
  aliases       text[]      NOT NULL DEFAULT '{}',   -- 别名（不含正名）
  lineage       text,                                -- 势力：承哪个道统（书里写明了才填）
  reason        text        NOT NULL,                -- 一句话理由
  note_ids      bigint[]    NOT NULL DEFAULT '{}',   -- 依据的笔记
  pids          integer[]   NOT NULL DEFAULT '{}',   -- 依据的原文段落
  note_count    integer     NOT NULL,                -- 笔记里提到几次（正名和别名合计）
  first_chapter integer,                             -- 第一次出现的章
  conflict      text,                                -- 几组判断对不上时的说明（报告里放最前）
  status        text        NOT NULL DEFAULT 'pending'
                            CHECK (status IN ('pending', 'approved', 'rejected')),
  upto_block    integer     NOT NULL,                -- 判断时笔记读到第几块
  created_at    timestamptz NOT NULL DEFAULT now()
);

-- 每个判断过的名字（正名和别名）指向哪个词头。收集候选时跳过这里已有的，新章只处理新名字。
CREATE TABLE headword_names (
  name      text PRIMARY KEY,
  headword  text NOT NULL REFERENCES headwords (name) ON UPDATE CASCADE ON DELETE CASCADE
);
