-- 0009：世系用的亲属关系（撰写 Agent 从笔记里抽出来的）。
-- 和 writeups 一样只给网站展示：不进笔记、不进向量库、不给问答 Agent 当事实引用。
-- 抽出来先是 pending（待核），用户核对后改成 approved 才在网站上显示；rejected 的以后再抽到也不改回来。
CREATE TABLE kinship (
  kind        text        NOT NULL CHECK (kind IN ('parent', 'marriage', 'sibling')),
  a           text        NOT NULL,  -- parent：父或母；marriage：丈夫；sibling：一方
  b           text        NOT NULL,  -- parent：子女；marriage：妻子；sibling：另一方
  role        text        NOT NULL,  -- parent：父亲/母亲；marriage：正妻/妾室/入赘/不明；sibling：兄弟姐妹
  b_sex       text,                  -- parent：子女是儿子/女儿/不明
  note_ids    bigint[]    NOT NULL,  -- 依据的笔记
  status      text        NOT NULL DEFAULT 'pending'
                          CHECK (status IN ('pending', 'approved', 'rejected')),
  upto_block  integer     NOT NULL,  -- 抽的时候笔记读到第几块
  created_at  timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (kind, a, b)
);
