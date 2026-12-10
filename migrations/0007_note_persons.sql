-- 0007：每条笔记关联哪些人（给"本块出场人物卡"用：按人取他的档案、近况）
-- 同一块重跑时 save_notes 先删旧笔记，对应行跟着删掉（ON DELETE CASCADE）
CREATE TABLE note_persons (
  note_id  bigint NOT NULL REFERENCES note_items (id) ON DELETE CASCADE,
  person   text   NOT NULL,
  PRIMARY KEY (note_id, person)
);
CREATE INDEX ON note_persons (person, note_id);
