-- 0010：世系复核时 Agent 给的结论（为什么不采用、和谁合并），给用户核对时看
ALTER TABLE kinship ADD COLUMN review text;
