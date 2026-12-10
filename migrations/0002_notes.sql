-- 0002：逐块笔记

-- 每块一份：概述 + 处理结果
CREATE TABLE block_notes (
  block_no    integer PRIMARY KEY REFERENCES blocks (block_no),
  summary     jsonb   NOT NULL,      -- [{"text": "...", "pids": [183021, 183022]}, ...]
  status      text    NOT NULL CHECK (status IN ('ok', 'needs_review')),
  problems    jsonb   NOT NULL DEFAULT '[]',  -- 代码核对没通过的地方（status = needs_review 时）
  created_at  timestamptz NOT NULL DEFAULT now()
);

-- 笔记条目：一块里的人物活动、道论说法、往事历史、法宝功法、地点
CREATE TABLE note_items (
  id            bigserial PRIMARY KEY,
  block_no      integer NOT NULL REFERENCES block_notes (block_no) ON DELETE CASCADE,
  ordinal       integer NOT NULL,      -- 在本块笔记里的顺序
  kind          text    NOT NULL CHECK (kind IN ('人物活动', '道论说法', '往事历史', '法宝功法', '地点')),
  content       text    NOT NULL,
  speaker_type  text    NOT NULL CHECK (speaker_type IN ('旁白', '对话', '心理')),
  speaker_name  text,                  -- 对话 / 心理时，说话或思考的人（原文称呼）
  mentions      jsonb   NOT NULL,      -- [{"surface": "馆长", "identity": "示例人物", "basis": "..."}]
  pids          integer[] NOT NULL,    -- 依据的段落，只能是本块的段落
  UNIQUE (block_no, ordinal)
);
CREATE INDEX ON note_items (block_no);
