// 后端接口（inferagent/api/app.py）。只有笔记和章节号，没有原文。

export type Note = {
  id: number;
  kind: string;
  content: string;
  speaker_type: "旁白" | "对话" | "心理";
  speaker_name: string | null;
  chapter: number | null;
  persons: string[];
};

export type NotePage = { total: number; items: Note[] };

export type Overview = {
  notes: number;
  persons: number;
  last_chapter: number | null;
  kinds: Record<string, number>;
};

export type PersonBrief = { name: string; notes: number; first_chapter: number | null };

export type StateStep = { value: string; chapter: number | null; note_id: number };

export type Person = {
  name: string;
  notes: number;
  first_chapter: number | null;
  last_chapter: number | null;
  kinds: Record<string, number>;
  states: Record<string, StateStep[]>;
  facts: Record<string, VerifiedFact>;
};
export type VerifiedFact = {
  field: string;
  value: string | null;
  chapter: number | null;
  verdict: "一致" | "更新" | "查不到";
  previous: string | null;
  reason: string;
  note_ids: number[];
  pids: number[];
};

export type NoteQuery = {
  kind?: string[];
  person?: string;
  q?: string;
  chapter_from?: number;
  chapter_to?: number;
  page?: number;
  size?: number;
};

export async function get<T>(
  path: string,
  params: Record<string, unknown> = {},
  cache?: RequestCache,
): Promise<T> {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === null || value === "") continue;
    for (const v of Array.isArray(value) ? value : [value]) search.append(key, String(v));
  }
  const query = search.toString();
  const res = await fetch(`/api${path}${query ? `?${query}` : ""}`, { cache });
  if (!res.ok) throw new Error(res.status === 404 ? "没有找到" : `请求失败（${res.status}）`);
  return res.json() as Promise<T>;
}

export const api = {
  overview: () => get<Overview>("/overview"),
  notes: (q: NoteQuery) => get<NotePage>("/notes", q),
  persons: (q?: string, limit = 120) => get<PersonBrief[]>("/persons", { q, limit }),
  person: (name: string) => get<Person>(`/persons/${encodeURIComponent(name)}`),
};

// 八类笔记的固定顺序（和后端一致）
export const KINDS = [
  "道论说法",
  "人物变化",
  "人物档案",
  "往事历史",
  "法宝功法",
  "世界设定",
  "重要地点",
  "情节事件",
];

// ---- 人物介绍（撰写 Agent 写的）----

// pids：原文依据的段落号（页面只显示出处「第几章第几段」，不显示原文）
// why：依据只有人物说法的句子，为什么能照事实写（角标交代，二十字以内），点开角标时显示
export type CitedSentence = { text: string; note_ids: number[]; pids?: number[]; why?: string };
export type BioRelation = { name: string; relation: string; note_ids: number[] };
export type CitedNote = {
  id: number;
  kind: string;
  content: string;
  speaker_type: "旁白" | "对话" | "心理";
  speaker_name: string | null;
  chapter: number | null;
};
// kind：stage 记到的境界；unrecorded 笔记没记到的一整个大境界；death 身陨
export type RealmStep = {
  stage: string;
  chapter: number | null;
  level: number | null;
  kind: "stage" | "unrecorded" | "death";
};
export type Biography = {
  name: string;
  epithet: string;
  epithet_note_ids: number[];
  summary: CitedSentence[];
  life: { sentences: CitedSentence[] }[];
  appraisals: { who: string; text: string; note_ids: number[]; pids?: number[] }[];
  relations: BioRelation[];
  notes: Record<string, CitedNote>;
  places: Record<string, string>; // 段落号 → 「第几章第几段」
  realm: RealmStep[];
  top_stage: string | null;
  first_chapter: number | null;
  last_chapter: number | null;
  upto_chapter: number | null;
};
export type BiographyBrief = { name: string; epithet: string; realm: string | null; dead: boolean };

// 境界等级 → 大境界（和 inferagent/api/realm.py 一致）
export function majorOf(level: number): string {
  return `等级 ${level}`;
}

// ---- 势力志（撰写 Agent 写的）----

export type Period = { title: string; sentences: CitedSentence[]; chapters: [number, number] | null };
export type Faction = {
  name: string;
  type: string; // 家族 / 宗门 / 道统
  epithet: string;
  epithet_note_ids: number[];
  summary: CitedSentence[];
  periods: Period[];
  base: CitedSentence[];
  legacy: CitedSentence[];
  rules: CitedSentence[];
  leaders: { name: string; role: string; note_ids: number[] }[];
  relations: BioRelation[];
  appraisals: { who: string; text: string; note_ids: number[]; pids?: number[] }[];
  notes: Record<string, CitedNote>;
  places: Record<string, string>; // 段落号 → 「第几章第几段」
  upto_chapter: number | null;
};
export type FactionBrief = { name: string; type: string; epithet: string };

// ---- 世系 ----

export type Spouse = {
  name: string;
  form: string;
  note_ids: number[];
  pids: number[];
  status: string;
  source: "书" | "书友"; // 书友：书里查不到写明的句子，据书友整理
};
export type Member = {
  name: string;
  role: "血脉" | "嫁出";
  sex: "儿子" | "女儿" | "不明";
  stage: string | null;
  dead: boolean;
  title: string | null;
  first_chapter: number | null;
  parent_note_ids: number[];
  parent_pids: number[]; // 原文依据的段落号（网页只显示出处，不显示原文）
  parent_status: string | null;
  parent_source: "书" | "书友" | null; // 书友：书里查不到写明的句子，据书友整理
  via_sibling: string | null;
  adopted_from: string | null; // 过继来的：亲生父亲
  gap: string | null; // 远支：挂在祖先下面，中间几代书里没写（「代数不明」「中间 1 代未载」）
  spouses: Spouse[];
  children: Member[];
};
export type Lineage = {
  roots: Member[];
  members: number;
  pending: number;
  notes: Record<string, CitedNote>;
  places: Record<string, string>; // 段落号 → 「第几章第几段」
};

// review：额外显示待核标记和关系依据（只在本机有效）；默认接口也返回完整世系。
export const catalogPaths = {
  timeline: "/timeline",
  biographies: "/biographies",
  biography: (name: string) => `/biographies/${encodeURIComponent(name)}`,
  factions: "/factions",
  faction: (name: string) => `/factions/${encodeURIComponent(name)}`,
  daolun: "/daolun",
  daoEntry: (name: string) => `/daolun/${encodeURIComponent(name)}`,
  lineage: "/lineage",
  lineageReview: "/lineage?review=1",
};

// ---- 道论：道统树和德（手工按笔记定的，inferagent/write/daotong.py）----

export type DaoNode = {
  name: string;
  type: "道统" | "德" | "势力";
  parent: string | null;
  family: string | null;
  doubt: string | null; // 存疑：里面的「#笔记号」是依据
  aliases: string[];
  note_ids: number[]; // 上承的依据
  note_count: number;
  writeup: boolean; // 已经写成势力志
  entry: boolean; // 已经写成道论词条
};

// 道论词条（撰写 Agent 写的，考证写法）
export type DaoEntry = {
  name: string;
  epithet: string;
  epithet_note_ids: number[];
  summary: CitedSentence[];
  origin: CitedSentence[]; // 位次与来历
  teachings: CitedSentence[]; // 要旨
  events: CitedSentence[]; // 书中要事
  holders: { name: string; role: string; note_ids: number[] }[]; // 执掌与传人
  sayings: { who: string; text: string; note_ids: number[]; pids?: number[] }[]; // 各家说法
  related: BioRelation[]; // 相关词条
  notes: Record<string, CitedNote>;
  places: Record<string, string>;
  upto_chapter: number | null;
};
export type Daolun = { nodes: DaoNode[]; notes: Record<string, CitedNote> };


export type TimelineEvent = {
  id: string;
  text: string;
  kind: string; // 证道 / 陨落 / 大战 / 灭门 / 立国 / 灭国 / 道统 / 其他
  who: string[] | null;
  note_ids: number[];
  pids: number[];
  chapter: number | null; // 正文：发生在第几章；往事：最早讲到它的一章
  source: "往事" | "正文";
  tier: "主线" | "次要";
  ago: string | null; // 书里给的年数（「一千六百多年前」）
  era?: string | null; // 往事所属时代（时代框架）；待定的写「待定」
  after_text: string | null;
  doubt: string | null; // 先后拿不准的原因
  merged: number;
  added: string | null; // 新章增量时加进来的
};
export type Timeline = {
  events: TimelineEvent[]; // 已排好：先往事，后正文
  links: Record<string, string>; // 名字 → 站内页面
  notes: Record<string, CitedNote>;
  places: Record<string, string>;
  upto_chapter: number | null;
};
