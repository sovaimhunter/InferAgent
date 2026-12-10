-- 0012：世系流水线的进度（抽到第几块）。
-- 不能用 kinship.upto_block 推算：核实、复核存关系时也会写那一列，抽取失败的批次会被误当成抽过。
-- 只有一次抽取全部成功才往前推。现有的关系是全书抽过一遍的结果，从那里接着算。
CREATE TABLE lineage_progress (
  step   text    PRIMARY KEY,   -- extract
  block  integer NOT NULL
);
INSERT INTO lineage_progress (step, block)
SELECT 'extract', coalesce(max(upto_block), 0) FROM kinship;
