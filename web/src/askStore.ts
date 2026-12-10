// 页面缓存问答和读取位置；查证由服务端运行，刷新后继续读取同一个任务。

import type { CitedNote } from "./api";

export type Step =
  | { type: "queued" }
  | { type: "start"; chapter: number; persons: string[] }
  | { type: "search"; tool: "notes" | "text"; query: string }
  | { type: "search"; tool: "read"; places: string[] }
  | { type: "found"; tool: "notes"; count: number; notes: CitedNote[] }
  | { type: "found"; tool: "text"; count: number; places: string[] }
  | { type: "writing"; retry: boolean; capped: boolean; at?: number }; // at：页面收到的时间

export type Answer = {
  answer: string;
  confidence: "高" | "中" | "低";
  gaps: string;
  reasons: { point: string; note_ids: number[]; places: string[] }[];
  notes: Record<string, CitedNote>;
  cites?: Cite[]; // 结论里的引用，按角标顺序（旧记录没有）
  lookups: number;
  unchecked: string[];
};

// 结论里一个角标对应的出处：一条笔记，或者原文的位置（外加从那几段整理出的笔记，不给原文）
export type Cite =
  | { key: string; kind: "note"; note: CitedNote }
  | { key: string; kind: "text"; place: string; notes: CitedNote[] };

export type Turn = {
  runId?: string;
  cursor?: number;
  question: string;
  chapter: number | null;
  maxLookups: number; // 这一问的查阅上限（设置可能后来改了，记下当时的）
  steps: Step[];
  answer: Answer | null;
  error: string | null;
  done: boolean;
};

export type AskRequest = {
  question: string;
  chapter: number | null;
  apiKey: string | null;
  baseUrl: string | null;
  maxLookups: number;
};

type State = { turns: Turn[]; running: boolean; notice: string | null };
type Cached = { session: string; turns: Turn[] };
type RunEvent = { id: number } & (Step | ({ type: "answer" } & Answer) | { type: "error"; message: string });
type RunUpdate = { events: RunEvent[]; done: boolean };

const HISTORY = "inferagent-ask-history";
const KEEP = 30;

const cached = load();
let session = cached.session;
let state: State = { turns: cached.turns, running: cached.turns.at(-1)?.done === false, notice: null };
let watching = false;
let submission: Promise<Response> | null = null;
const listeners = new Set<() => void>();

function load(): Cached {
  try {
    const data: Cached | Turn[] = JSON.parse(localStorage.getItem(HISTORY) ?? "[]");
    if (!Array.isArray(data)) {
      if (typeof data.session === "string" && Array.isArray(data.turns)) return data;
      throw new Error("Invalid conversation cache");
    }
    const turns = data.map((t) => t.done ? t : {
      ...t,
      done: true,
      error: t.error ?? "这条查证记录来自旧版，无法接回，请重新提问。",
    });
    return { session: crypto.randomUUID(), turns };
  } catch {
    return { session: crypto.randomUUID(), turns: [] };
  }
}

function save() {
  const turns = state.turns.slice(-KEEP);
  const latest = turns.at(-1);
  // 缓存空间不足时优先保住当前任务编号，进度可从服务器重放。
  const recovery = latest?.runId
    ? [{ ...latest, steps: [], answer: null, error: null, cursor: 0, done: false }]
    : [];
  for (const snapshot of [turns, turns.slice(-1), recovery]) {
    try {
      localStorage.setItem(HISTORY, JSON.stringify({ session, turns: snapshot }));
      break;
    } catch {
      /* 尝试写入更小的快照 */
    }
  }
}

function set(next: Partial<State>) {
  state = { ...state, ...next };
  save();
  listeners.forEach((listener) => listener());
}

function updateLast(fn: (turn: Turn) => Turn, running = state.running) {
  const last = state.turns.at(-1);
  if (last) set({ turns: [...state.turns.slice(0, -1), fn(last)], running });
}

function headers() {
  return { "X-Ask-Session": session };
}

function runUrl(id: string) {
  return `/api/ask/runs/${id}`;
}

async function responseError(res: Response) {
  const body = await res.json().catch(() => null);
  return typeof body?.detail === "string" ? body.detail : `请求失败（${res.status}）`;
}

function delay() {
  return new Promise<void>((resolve) => setTimeout(resolve, 1200));
}

function applyEvents(turn: Turn, update: RunUpdate): Turn {
  const next = { ...turn, steps: [...turn.steps], done: update.done };
  for (const { id, ...event } of update.events) {
    next.cursor = id;
    if (event.type === "answer") next.answer = event;
    else if (event.type === "error") next.error = event.message;
    else if (event.type === "writing") next.steps.push({ ...event, at: Date.now() });
    else next.steps.push(event);
  }
  return next;
}

async function watch(id: string) {
  if (watching) return;
  watching = true;
  let missing = 0;
  try {
    for (;;) {
      const cursor = state.turns.at(-1)?.cursor ?? 0;
      let res: Response;
      try {
        res = await fetch(`${runUrl(id)}?after=${cursor}`, { headers: headers(), cache: "no-store" });
        if (res.status >= 500) throw new Error("服务暂不可用");
        if (res.status === 404 && missing++ < 4) {
          await delay();
          continue;
        }
        if (res.ok) {
          const update: RunUpdate = await res.json();
          if (update.events.length || update.done) {
            updateLast((turn) => applyEvents(turn, update), !update.done);
          }
          if (state.notice) set({ notice: null });
          if (update.done) return;
        }
      } catch {
        if (!state.notice) set({ notice: "暂时连不上服务器，正在尝试重新连接。" });
        await delay();
        continue;
      }
      if (!res.ok) {
        updateLast((turn) => ({ ...turn, error: "未找到这次查证，请重新提问。", done: true }), false);
        set({ notice: null });
        return;
      }
      await delay();
    }
  } finally {
    watching = false;
  }
}

export const askStore = {
  subscribe(listener: () => void) {
    listeners.add(listener);
    return () => listeners.delete(listener);
  },
  get: () => state,

  resume() {
    const last = state.turns.at(-1);
    if (last?.runId && !last.done && !submission) void watch(last.runId);
  },

  async stop() {
    const pending = submission;
    if (pending) await pending.catch(() => null);
    const last = state.turns.at(-1);
    if (!last?.runId || last.done) return;
    try {
      const res = await fetch(runUrl(last.runId), { method: "DELETE", headers: headers() });
      if (!res.ok) throw new Error(await responseError(res));
    } catch {
      set({ notice: "停止请求未送达，请再试一次。" });
    }
  },

  async clear() {
    if (state.running) return;
    set({ running: true, notice: null });
    try {
      const res = await fetch("/api/ask/session", { method: "DELETE", headers: headers() });
      if (!res.ok) throw new Error(await responseError(res));
      session = crypto.randomUUID();
      set({ turns: [] });
    } catch {
      set({ notice: "清空对话失败，请再试一次。" });
    } finally {
      set({ running: false });
    }
  },

  async send(req: AskRequest) {
    if (state.running) return;
    const id = crypto.randomUUID();
    const turn: Turn = {
      runId: id,
      question: req.question,
      chapter: req.chapter,
      maxLookups: req.maxLookups,
      steps: [],
      answer: null,
      error: null,
      done: false,
    };
    set({ turns: [...state.turns, turn].slice(-KEEP), running: true, notice: null });
    try {
      submission = fetch("/api/ask/runs", {
        method: "POST",
        headers: { ...headers(), "Content-Type": "application/json" },
        keepalive: true,
        body: JSON.stringify({
          run_id: id,
          question: req.question,
          chapter: req.chapter,
          api_key: req.apiKey,
          base_url: req.baseUrl,
          max_lookups: req.maxLookups,
        }),
      });
      const res = await submission;
      if (!res.ok && ![500, 502, 504].includes(res.status)) {
        const error = await responseError(res);
        updateLast((t) => ({ ...t, error, done: true }), false);
        return;
      }
    } catch {
      // 响应丢失时，提交可能已经成功，先按原编号查询。
    } finally {
      submission = null;
    }
    await watch(id);
  },
};
