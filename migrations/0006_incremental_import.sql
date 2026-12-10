-- 0006：增量导入
-- 章节小标题：标题不算段落，存在这一章的每一段上；番外和没有小标题的为空
ALTER TABLE paragraphs ADD COLUMN subtitle text NOT NULL DEFAULT '';

-- 导入时这一块里有段落改了字（1 级改动）：段落号没变，但这块的笔记是按旧原文写的，可能要重写
ALTER TABLE blocks ADD COLUMN source_changed boolean NOT NULL DEFAULT false;

-- 原文窗口向量建到了哪里：最后一个窗口的第一段（窗口在 Milvus 里的编号就是它的第一段段落号）。
-- 增量建向量时从这个窗口重新往后建，所以跨在新旧交界上的窗口也会建好
CREATE TABLE vector_progress (
  collection        text    PRIMARY KEY,
  last_window_start integer NOT NULL
);
