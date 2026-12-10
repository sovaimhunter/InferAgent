-- 0018：词头的父节点、分类和策展状态。
-- 这一层是按笔记原句手工定的（inferagent/write/daotong.py），curated = true 的行流水线重跑时不改类型和上承。
ALTER TABLE headwords
  ADD COLUMN parent          text,                         -- 上承：道统挂在哪一玄 / 道轨，势力承哪一道统
  ADD COLUMN family          text,
  ADD COLUMN parent_note_ids bigint[] NOT NULL DEFAULT '{}', -- 上承的依据
  ADD COLUMN doubt           text,                         -- 存疑：书里另有说法、或只是人物推测
  ADD COLUMN curated         boolean NOT NULL DEFAULT false;
