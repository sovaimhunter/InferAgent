-- 0014：关系的来源。书 = 笔记或原文里写明的（有依据编号）；
-- 书友 = 书里查过、确实没找到写明的句子，照书友整理的世系表补上的（没有书中依据，网页上标「据书友整理」）。
ALTER TABLE kinship ADD COLUMN source text NOT NULL DEFAULT '书' CHECK (source IN ('书', '书友'));
