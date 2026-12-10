-- 0005：外貌衣着先不抽取（用户决定）；"人物形象"改成"人物档案"（亲属关系、出身、家境）
--
-- 已有的"人物形象"条目都是外貌描写，按新规则不该保留，删掉；对应的块重跑后会按新规则写。
-- 状态属性去掉"外貌衣着"。

DELETE FROM note_items WHERE kind = '人物形象' OR state_attribute = '外貌衣着';

ALTER TABLE note_items DROP CONSTRAINT note_items_kind_check;
ALTER TABLE note_items ADD CONSTRAINT note_items_kind_check
  CHECK (kind IN ('人物变化', '人物档案', '道论说法', '往事历史', '法宝功法', '重要地点',
                  '情节事件', '世界设定'));

ALTER TABLE note_items DROP CONSTRAINT note_items_state_attribute_check;
ALTER TABLE note_items ADD CONSTRAINT note_items_state_attribute_check
  CHECK (state_attribute IN ('修为', '身份称号', '生死', '所在势力'));
