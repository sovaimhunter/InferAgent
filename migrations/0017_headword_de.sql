ALTER TABLE headwords DROP CONSTRAINT headwords_type_check;
ALTER TABLE headwords ADD CONSTRAINT headwords_type_check CHECK (type IN
  ('人物', '势力', '道统', '德', '神通', '法宝', '地点', '概念', '不收'));
