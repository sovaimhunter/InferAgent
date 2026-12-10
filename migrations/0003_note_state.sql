-- 0003：笔记条目改成六类，并加上状态字段（谁 / 属性 / 值）
--
-- 状态的用法：查"读到某处时某人的某项状态"，就取那之前同一人、同一属性的最后一条；
-- 没写到的属性沿用上一条。往事历史类不记状态。

-- 六类条目。旧数据改名：人物活动 → 人物变化，地点 → 重要地点
ALTER TABLE note_items DROP CONSTRAINT note_items_kind_check;
UPDATE note_items SET kind = '人物变化' WHERE kind = '人物活动';
UPDATE note_items SET kind = '重要地点' WHERE kind = '地点';
ALTER TABLE note_items ADD CONSTRAINT note_items_kind_check
  CHECK (kind IN ('人物变化', '人物形象', '道论说法', '往事历史', '法宝功法', '重要地点'));

-- 状态：三个字段要么都填，要么都空
ALTER TABLE note_items
  ADD COLUMN state_person    text,
  ADD COLUMN state_attribute text CHECK (state_attribute IN ('修为', '身份称号', '生死', '外貌衣着', '所在势力')),
  ADD COLUMN state_value     text,
  ADD CONSTRAINT note_items_state_complete CHECK (
    (state_person IS NULL) = (state_attribute IS NULL)
    AND (state_attribute IS NULL) = (state_value IS NULL)
  );

-- 按"人 + 属性"查最近一条状态
CREATE INDEX ON note_items (state_person, state_attribute, block_no);
