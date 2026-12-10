ALTER TABLE kinship DROP CONSTRAINT kinship_kind_check;
ALTER TABLE kinship ADD CONSTRAINT kinship_kind_check
  CHECK (kind IN ('parent', 'marriage', 'sibling', 'descent'));
