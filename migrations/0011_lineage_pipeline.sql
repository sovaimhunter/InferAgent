-- 0011：世系流水线
-- 依据除了笔记编号，还可以是原文段落号（家谱信息常常只在原文里）。网站只显示章节，不显示原文。
ALTER TABLE kinship ADD COLUMN pids integer[] NOT NULL DEFAULT '{}';

-- 对照清单里每一条核实过没有：查到的会进 kinship 表；查不到的记在这里，
-- 读到的笔记没变多就不再重查（新章进来、upto_block 变大了才重查）
CREATE TABLE kinship_checks (
  claim       text        PRIMARY KEY,
  found       boolean     NOT NULL,
  upto_block  integer     NOT NULL,      -- 核实时笔记读到第几块
  checked_at  timestamptz NOT NULL DEFAULT now()
);
