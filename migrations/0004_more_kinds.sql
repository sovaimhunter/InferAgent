-- 0004：笔记条目加两类——情节事件、世界设定
--
-- 原来六类里没有地方放"拜访先生""山越巫术"这类内容，模型只好塞进道论说法、重要地点，
-- 污染了道论。加上这两类，道论说法收窄为只讲修行体系本身。

ALTER TABLE note_items DROP CONSTRAINT note_items_kind_check;
ALTER TABLE note_items ADD CONSTRAINT note_items_kind_check
  CHECK (kind IN ('人物变化', '人物形象', '道论说法', '往事历史', '法宝功法', '重要地点',
                  '情节事件', '世界设定'));
