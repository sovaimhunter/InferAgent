import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { askStore, type Answer, type Cite, type Step, type Turn } from "../askStore";
import { Md } from "../components/Md";
import { speaker } from "../components/Cite";
import type { CitedNote } from "../api";

// 问道：对话的样子。用户提问在右，回答在左（回答里带可折叠的查证过程）；底部输入框；
// 右上角「设置」里填 DeepSeek key、接口地址、读到第几章、最多查阅几次。
// 对话在 askStore 缓存，重新打开页面时按任务编号接回查证进度。

type Settings = {
  key: string;
  baseUrl: string;
  chapter: string;
  maxLookups: string;
  remember: boolean;
};
type Info = {
  latest_chapter: number;
  max_lookups: number;
  lookups_range: [number, number];
  trial_remaining: number | null;
  trial_max_lookups: number;
};

const DEFAULT_BASE = "https://api.deepseek.com";
const STORE = "inferagent-ask-settings";
const EXAMPLES = ["主要人物之间有什么关系？", "这件事有哪些证据？"];
const CONFIDENCE: Record<Answer["confidence"], string> = {
  高: "原文明确写了",
  中: "几处说法拼起来推出",
  低: "证据不全，主要靠推测",
};

// 官方地址不用传（后端默认就是），只有改过才传
function baseUrlToSend(url: string): string | null {
  const u = url.trim().replace(/\/+$/, "");
  return u && u !== DEFAULT_BASE ? u : null;
}

// 设置只有勾了「记住」才存在本浏览器里；读写都可能失败（隐私模式等），失败就当没存
function loadSettings(): Settings {
  try {
    const raw = localStorage.getItem(STORE);
    if (raw) return { maxLookups: "", ...JSON.parse(raw), remember: true };
  } catch {
    /* 读不到就用默认 */
  }
  return {
    key: "",
    baseUrl: DEFAULT_BASE,
    chapter: "",
    maxLookups: "",
    remember: false,
  };
}
function saveSettings(s: Settings) {
  try {
    if (s.remember)
      localStorage.setItem(
        STORE,
        JSON.stringify({
          key: s.key,
          baseUrl: s.baseUrl,
          chapter: s.chapter,
          maxLookups: s.maxLookups,
        }),
      );
    else localStorage.removeItem(STORE);
  } catch {
    /* 存不了就算了 */
  }
}

async function loadInfo(): Promise<Info | null> {
  try {
    const response = await fetch("/api/ask/info", { cache: "no-store" });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

export function Ask() {
  const [info, setInfo] = useState<Info | null>(null);
  const [settings, setSettings] = useState<Settings>(loadSettings);
  const [showSettings, setShowSettings] = useState(false);
  const { turns, running, notice } = useSyncExternalStore(
    askStore.subscribe,
    askStore.get,
  );
  // 从首页带来的问题：先放进输入框，读到问道设置后自动发出（只发一次）
  const location = useLocation();
  const navigate = useNavigate();
  const carried = useRef<string | null>(
    (location.state as { question?: string } | null)?.question?.trim() || null,
  );
  const [draft, setDraft] = useState(carried.current ?? "");
  const [infoLoaded, setInfoLoaded] = useState(false);
  const scroller = useRef<HTMLDivElement>(null);

  useEffect(() => {
    void loadInfo().then((latest) => {
      setInfo(latest);
      setInfoLoaded(true);
    });
    askStore.resume();
  }, []);

  // 跟着滚到底：只在用户本来就停在底部时才跟；往上翻着看的时候，查证过程再更新也不拉回去。
  // 新提一个问题时一定滚到底。回答出来时滚到回答开头，从头读起，而不是直接跳到最后一行。
  const follow = useRef(true);
  const seen = useRef({ turns: turns.length, answered: Boolean(turns.at(-1)?.answer) });
  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const last = turns.at(-1);
    const asked = turns.length > seen.current.turns;
    const answered = Boolean(last?.answer) && !seen.current.answered;
    seen.current = { turns: turns.length, answered: Boolean(last?.answer) };
    if (asked) follow.current = true;
    if (!follow.current) return;
    if (answered) {
      const answer = [...el.querySelectorAll<HTMLElement>(".answer")].at(-1);
      if (answer) {
        const top = answer.getBoundingClientRect().top - el.getBoundingClientRect().top;
        el.scrollTo({ top: el.scrollTop + top - 16, behavior: "smooth" });
        follow.current = false; // 回答已经摆到眼前，之后不再自动滚
        return;
      }
    }
    el.scrollTo({ top: el.scrollHeight, behavior: "instant" });
  }, [turns]);
  const onScroll = () => {
    const el = scroller.current;
    if (el) follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60;
  };

  const defaultLookups = info?.max_lookups ?? 80;
  const key = settings.key.trim();
  const trialRemaining = info?.trial_remaining ?? null;
  const trialAvailable = !key && (trialRemaining ?? 0) > 0;
  const configuredLookups = settings.maxLookups
    ? Number(settings.maxLookups)
    : defaultLookups;
  const lookupsLimit = trialAvailable
    ? (info?.trial_max_lookups ?? configuredLookups)
    : configuredLookups;

  function send(question: string) {
    question = question.trim();
    if (running || question.length < 2) return;
    if (!key && !trialAvailable) {
      setShowSettings(true);
      return;
    }
    setDraft("");
    void askStore.send({
      question,
      chapter: settings.chapter ? Number(settings.chapter) : null,
      apiKey: key || null,
      baseUrl: key ? baseUrlToSend(settings.baseUrl) : null,
      maxLookups: lookupsLimit,
    }).finally(() => {
      if (!key) void loadInfo().then((latest) => {
        if (latest) setInfo(latest);
      });
    });
  }

  useEffect(() => {
    const question = carried.current;
    if (!infoLoaded || !question) return;
    carried.current = null;
    navigate(".", { replace: true, state: null }); // 刷新页面时不再重发
    send(question);
    // send 每次渲染都新建；这里只在设置读到后跑一次
  }, [infoLoaded]);

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    send(draft);
  };
  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    // 回车发送，Shift+回车换行；输入法选字时的回车不算
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      send(draft);
    }
  };

  const chapterLabel =
    settings.chapter || (info ? `${info.latest_chapter}` : "…");

  return (
    <div className="chat">
      <header className="chat-head">
        <div>
          <h1 className="chat-title">问道</h1>
          <p className="chat-sub">
            读到第 {chapterLabel} 章 · 最多查阅 {lookupsLimit} 次 ·{" "}
            {key ? (
              "已设置 key"
            ) : trialAvailable ? (
              <span>免费试用剩余 {trialRemaining} 次 · 提交即扣 1 次</span>
            ) : trialRemaining === 0 ? (
              <span className="warn">免费次数已用完，请设置自己的 key</span>
            ) : (
              <span className="warn">{info ? "还没设置 key" : "正在读取问道设置…"}</span>
            )}
          </p>
        </div>
        <div className="chat-actions">
          {turns.length > 0 && (
            <button
              type="button"
              className="settings-btn"
              onClick={() => askStore.clear()}
              disabled={running}
            >
              清空对话
            </button>
          )}
          <button
            type="button"
            className="settings-btn"
            onClick={() => setShowSettings(true)}
            aria-haspopup="dialog"
          >
            <GearIcon />
            设置
          </button>
        </div>
      </header>

      <div className="chat-scroll" ref={scroller} onScroll={onScroll}>
        {turns.length === 0 ? (
          <div className="chat-empty">
            <p>
              向 AI
              根据已导入的语料提问，查看查证过程和回答的出处。
            </p>
            <div className="chat-examples">
              {EXAMPLES.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => send(q)}
                  disabled={running}
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : (
          turns.map((t, i) => <TurnView key={i} turn={t} />)
        )}
      </div>

      {notice && <p className="answer-error" role="status">{notice}</p>}
      <form className="composer" onSubmit={onSubmit}>
        <textarea
          value={draft}
          rows={1}
          maxLength={300}
          placeholder="输入你的问题…（回车发送，Shift+回车换行）"
          aria-label="问题"
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKey}
        />
        {running && turns.at(-1)?.done === false ? (
          <button
            type="button"
            className="send stop"
            onClick={() => askStore.stop()}
            aria-label="停止"
          >
            ■
          </button>
        ) : (
          <button
            type="submit"
            className="send"
            disabled={running || draft.trim().length < 2}
            aria-label="发送"
          >
            ↑
          </button>
        )}
      </form>

      {showSettings && (
        <SettingsDialog
          value={settings}
          latest={info?.latest_chapter ?? null}
          defaultLookups={defaultLookups}
          range={info?.lookups_range ?? [10, 300]}
          onClose={() => setShowSettings(false)}
          onSave={(s) => {
            setSettings(s);
            saveSettings(s);
            setShowSettings(false);
          }}
        />
      )}
    </div>
  );
}

function TurnView({ turn }: { turn: Turn }) {
  const maxLookups = turn.maxLookups ?? 80; // 旧记录里没有这一项
  const steps = turn.steps.filter((step) => step.type !== "queued");
  const lookups = steps.filter((step) => step.type === "search").length;
  const last = turn.steps.at(-1);
  const { role, detail } = describeProgress(last);
  const start = steps.find((s) => s.type === "start");
  const cutoff = start?.type === "start" ? start.chapter : turn.chapter;
  return (
    <>
      <div className="msg user">
        <div className="bubble">{turn.question}</div>
      </div>
      <div className="msg bot">
        <div className="avatar" aria-hidden="true">
          <svg viewBox="0 0 32 32" width="28" height="28">
            <circle cx="16" cy="16" r="15" style={{ fill: "var(--ink-faint)" }} />
            <circle cx="16" cy="16" r="12" style={{ fill: "var(--moon)" }} />
            <circle cx="16" cy="16" r="3" style={{ fill: "var(--night)" }} />
          </svg>
        </div>
        <div className="bot-body">
          {(steps.length > 0 || !turn.done) && (
            <details className="process">
              <summary>
                {turn.done ? (
                  `查证过程 · 查阅 ${lookups} 次`
                ) : (
                  <>
                    {role && (
                      <>
                        <span className="process-role">{role}</span> ·{" "}
                      </>
                    )}
                    {detail} ·{" "}
                    <span className="process-count">
                      已查阅 {lookups} / {maxLookups} 次
                    </span>
                  </>
                )}
              </summary>
              {steps.length > 0 && (
                <ol className="steps">
                  {steps.map((step, i) => (
                    <StepRow key={i} step={step} />
                  ))}
                </ol>
              )}
            </details>
          )}

          {turn.answer && <AnswerView answer={turn.answer} cutoff={cutoff} />}
          {turn.error && <p className="answer-error">{turn.error}</p>}
        </div>
      </div>
    </>
  );
}

// 回答：正文（Markdown，句子后面带角标）→ 引用卡片（角标对应的笔记）→ 一行把握程度。
// 角标和卡片互相对应：点角标，对应卡片高亮并展开。原文只给「原文·第几章」的位置。
// 模型交的「理由」是写给检查环节看的，收进最下面的「推理过程」，默认折起。
function AnswerView({ answer, cutoff }: { answer: Answer; cutoff: number | null }) {
  const [active, setActive] = useState<string | null>(null);
  const cards = useRef<HTMLOListElement>(null);
  const gaps = answer.gaps.trim();
  // 旧记录没有 cites：把理由里的笔记当引用列出来（正文里就没有角标）
  const cites: Cite[] =
    answer.cites ??
    [...new Set(answer.reasons.flatMap((r) => r.note_ids))]
      .map((id) => answer.notes[String(id)])
      .filter((n): n is CitedNote => Boolean(n))
      .map((note) => ({ key: `n${note.id}`, kind: "note", note }));
  const hearsay = (c?: Cite) => c?.kind === "note" && c.note.speaker_type !== "旁白";
  const chapters = cites
    .map((c) => (c.kind === "note" ? c.note.chapter : Number(c.place.match(/\d+/)?.[0])))
    .filter((c): c is number => Boolean(c));
  const noteCount = cites.filter((c) => c.kind === "note").length;
  const textCount = cites.length - noteCount;

  const pick = (key: string) => {
    const next = active === key ? null : key;
    setActive(next);
    if (next !== null)
      cards.current
        ?.querySelector(`[data-key="${next}"]`)
        ?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  };

  return (
    <div className="answer">
      <Md
        className="answer-main"
        cite={{ active, hearsay: (k) => hearsay(cites.find((c) => c.key === k)), onCite: pick }}
      >
        {answer.answer}
      </Md>

      {gaps && gaps !== "无" && (
        <p className="answer-gaps">
          <span>尚缺</span>
          <Md inline>{gaps}</Md>
        </p>
      )}

      {cites.length > 0 && (
        <div className="sources">
          <div className="sources-head">
            引用
            {noteCount > 0 && ` · ${noteCount} 条笔记`}
            {textCount > 0 && ` · ${textCount} 处原文`}
            {chapters.length > 0 &&
              ` · 第 ${Math.min(...chapters)}${
                Math.max(...chapters) !== Math.min(...chapters) ? `–${Math.max(...chapters)}` : ""
              } 章`}
          </div>
          <ol className="source-cards" ref={cards}>
            {cites.map((c, i) => (
              <li
                key={c.key}
                data-key={c.key}
                className={`source${active === c.key ? " on" : ""}${hearsay(c) ? " hearsay" : ""}`}
              >
                <button type="button" onClick={() => setActive(active === c.key ? null : c.key)}>
                  <span className="source-meta">
                    <b>{i + 1}</b>
                    {c.kind === "note"
                      ? `${c.note.chapter ? `第 ${c.note.chapter} 章` : "章节不明"} · ${speaker(c.note)}`
                      : `原文 · ${c.place}`}
                  </span>
                  <span className="source-text">
                    {c.kind === "note"
                      ? c.note.content
                      : c.notes.map((n) => n.content).join(" ") || "这几段没有整理成笔记，去书里看。"}
                  </span>
                </button>
              </li>
            ))}
          </ol>
        </div>
      )}

      <div className="answer-foot">
        <span className={`conf conf-${answer.confidence}`}>把握 {answer.confidence}</span>
        <span>{CONFIDENCE[answer.confidence]}</span>
        {cutoff && <span>· 截至第 {cutoff} 章</span>}
        {answer.unchecked.length > 0 && <span className="warn">· 有几处没通过自动检查，仅供参考</span>}
      </div>

      {answer.reasons.length > 0 && (
        <details className="reasoning">
          <summary>推理过程 · {answer.reasons.length} 步</summary>
          <ol>
            {answer.reasons.map((r, i) => (
              <li key={i}>
                <Md inline>{r.point}</Md>
                {(r.note_ids.length > 0 || r.places.length > 0) && (
                  <span className="reason-refs">
                    {r.note_ids.length > 0 &&
                      `笔记 ${r.note_ids
                        .map((id) => cites.findIndex((c) => c.key === `n${id}`) + 1 || null)
                        .filter(Boolean)
                        .join("、") || r.note_ids.length + " 条"}`}
                    {r.note_ids.length > 0 && r.places.length > 0 && " · "}
                    {r.places.length > 0 && `原文 ${compact(r.places)}`}
                  </span>
                )}
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  );
}

function SettingsDialog({
  value,
  latest,
  defaultLookups,
  range,
  onClose,
  onSave,
}: {
  value: Settings;
  latest: number | null;
  defaultLookups: number;
  range: [number, number];
  onClose: () => void;
  onSave: (s: Settings) => void;
}) {
  const [s, setS] = useState(value);
  const [probe, setProbe] = useState<
    { ok: boolean; message: string } | "testing" | null
  >(null);
  async function testConnection() {
    if (!s.key.trim()) {
      setProbe({ ok: false, message: "先填 API key。" });
      return;
    }
    setProbe("testing");
    try {
      const res = await fetch("/api/ask/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          api_key: s.key.trim(),
          base_url: baseUrlToSend(s.baseUrl),
        }),
      });
      const data = await res.json().catch(() => null);
      if (!res.ok)
        setProbe({
          ok: false,
          message:
            typeof data?.detail === "string"
              ? data.detail
              : `请求失败（${res.status}）`,
        });
      else setProbe(data);
    } catch {
      setProbe({ ok: false, message: "连不上本站服务器。" });
    }
  }
  useEffect(() => {
    const esc = (e: globalThis.KeyboardEvent) =>
      e.key === "Escape" && onClose();
    document.addEventListener("keydown", esc);
    return () => document.removeEventListener("keydown", esc);
  }, [onClose]);
  return (
    <div
      className="dialog-backdrop"
      onMouseDown={(e) => e.target === e.currentTarget && onClose()}
    >
      <form
        className="dialog"
        role="dialog"
        aria-label="设置"
        onSubmit={(e) => {
          e.preventDefault();
          const n = Number(s.maxLookups);
          if (
            s.maxLookups &&
            !(Number.isInteger(n) && n >= range[0] && n <= range[1])
          ) {
            setProbe({
              ok: false,
              message: `最多查阅次数要填 ${range[0]}–${range[1]} 之间的整数。`,
            });
            return;
          }
          onSave(s);
        }}
      >
        <h2>设置</h2>
        <label>
          <span>DeepSeek API key</span>
          <input
            type="password"
            autoComplete="off"
            value={s.key}
            placeholder="sk-…"
            onChange={(e) => {
              setS({ ...s, key: e.target.value });
              setProbe(null);
            }}
            autoFocus
          />
        </label>
        <label>
          <span>接口地址（base URL）</span>
          <input
            value={s.baseUrl}
            placeholder={DEFAULT_BASE}
            onChange={(e) => {
              setS({ ...s, baseUrl: e.target.value });
              setProbe(null);
            }}
          />
          <small>
            默认是 DeepSeek 官方；也可以填兼容 DeepSeek 的地址，必须是 https。
          </small>
        </label>
        <div className="probe">
          <button
            type="button"
            onClick={testConnection}
            disabled={probe === "testing"}
          >
            {probe === "testing" ? "测试中…" : "测试连接"}
          </button>
          {probe && probe !== "testing" && (
            <span className={probe.ok ? "probe-ok" : "probe-bad"}>
              {probe.ok ? "✓ " : "✗ "}
              {probe.message}
            </span>
          )}
        </div>
        <label>
          <span>读到第几章</span>
          <input
            type="number"
            min={1}
            max={latest ?? undefined}
            value={s.chapter}
            placeholder={latest ? `${latest}（目前最新）` : ""}
            onChange={(e) => setS({ ...s, chapter: e.target.value })}
          />
          <small>只用这一章以前的内容回答，不剧透。</small>
        </label>
        <label>
          <span>每个问题最多查阅几次</span>
          <input
            type="number"
            min={range[0]}
            max={range[1]}
            value={s.maxLookups}
            placeholder={`${defaultLookups}（默认）`}
            onChange={(e) => setS({ ...s, maxLookups: e.target.value })}
          />
          <small>
            可填 {range[0]}–{range[1]}
            。查得越多，越可能找全证据，但更慢、更费钱；难题可以调高。
          </small>
        </label>
        <label className="check">
          <input
            type="checkbox"
            checked={s.remember}
            onChange={(e) => setS({ ...s, remember: e.target.checked })}
          />
          <span>记在这个浏览器里（不勾的话，刷新页面就要重新填）</span>
        </label>
        <p className="dialog-note">
          key 只随每次提问发给本站服务器，用来调用
          DeepSeek，服务器不保存、不记录。费用从你的账户扣。
        </p>
        <div className="dialog-actions">
          <button type="button" onClick={onClose}>
            取消
          </button>
          <button type="submit" className="primary">
            保存
          </button>
        </div>
      </form>
    </div>
  );
}

function describeProgress(step?: Step): { role?: string; detail: string } {
  switch (step?.type) {
    case "queued":
      return { detail: "排队中…" };
    case "search":
      return {
        role: "荡江翻卷",
        detail:
          step.tool === "read"
            ? `正在翻原文 ${compact(step.places)}`
            : `正在${step.tool === "notes" ? "搜笔记" : "搜原文"}「${step.query}」`,
      };
    case "found":
      return {
        role: "少翙执笔",
        detail: step.count > 0 ? "正在整理查到的出处" : "这次没查到相关内容",
      };
    case "writing":
      return {
        role: "真诰阅卷",
        detail: step.retry ? "回答没通过检查，正在改写" : "正在撰写答复",
      };
    default:
      return { role: "荡江翻卷", detail: "开卷中…" };
  }
}

function StepRow({ step }: { step: Exclude<Step, { type: "queued" }> }) {
  switch (step.type) {
    case "start":
      return (
        <li className="step">
          只看第 {step.chapter} 章以前
          {step.persons.length > 0 &&
            `；先调出 ${step.persons.join("、")} 的相关笔记`}
        </li>
      );
    case "search":
      return (
        <li className="step search">
          <span className={`tag ${step.tool}`}>
            {step.tool === "notes"
              ? "搜笔记"
              : step.tool === "text"
                ? "搜原文"
                : "翻原文"}
          </span>
          {step.tool === "read" ? compact(step.places) : step.query}
        </li>
      );
    case "found":
      if (step.tool === "notes")
        return (
          <li className="step found">
            {step.notes.length > 0 ? (
              <details>
                <summary>找到 {step.count} 条笔记</summary>
                <ul>
                  {step.notes.map((n) => (
                    <li key={n.id}>
                      <span className="found-ch">第 {n.chapter} 章</span>
                      {n.content}
                    </li>
                  ))}
                </ul>
              </details>
            ) : (
              "没有新的笔记"
            )}
          </li>
        );
      return (
        <li className="step found">
          {step.count ? `出现在 ${compact(step.places)}` : "原文里没找到"}
        </li>
      );
    case "writing":
      return (
        <li className="step writing">
          {step.retry
            ? "没通过检查，改写"
            : step.capped
              ? "查阅次数到上限，开始整理回答"
              : "资料够了，开始整理回答"}
        </li>
      );
  }
}

function GearIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      width="16"
      height="16"
      aria-hidden="true"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
    >
      <circle cx="12" cy="12" r="3" />
      <path d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" />
    </svg>
  );
}

// 「第 94 章第 14 段、第 94 章第 15 段…」→「第 94 章第 14–15 段」
function compact(places: string[]): string {
  const out: string[] = [];
  let ch = "";
  let from = 0;
  let to = 0;
  const flush = () =>
    ch &&
    out.push(
      from === to
        ? `第 ${ch} 章第 ${from} 段`
        : `第 ${ch} 章第 ${from}–${to} 段`,
    );
  for (const p of places) {
    const m = p.match(/第 (\d+) 章第 (\d+) 段/);
    if (!m) continue;
    const [c, i] = [m[1], Number(m[2])];
    if (c === ch && i === to + 1) to = i;
    else {
      flush();
      [ch, from, to] = [c, i, i];
    }
  }
  flush();
  return out.join("、");
}
