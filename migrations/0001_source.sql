-- 0001：原文段落与切块

-- 全书段落，按阅读顺序编号
CREATE TABLE paragraphs (
  pid         integer PRIMARY KEY,   -- 全书顺序号，从 1 开始
  chapter     text    NOT NULL,      -- 出处标签
  chapter_no  integer,               -- 正文章节号；番外为 NULL
  idx         integer NOT NULL,      -- 本章第几段，从 1 开始
  text        text    NOT NULL
);

-- 按字数切出的块，每块写一次笔记
CREATE TABLE blocks (
  block_no    integer PRIMARY KEY,   -- 块号，从 1 开始
  first_pid   integer NOT NULL REFERENCES paragraphs (pid),
  last_pid    integer NOT NULL REFERENCES paragraphs (pid),  -- 包含
  chars       integer NOT NULL,
  CHECK (first_pid <= last_pid)
);
