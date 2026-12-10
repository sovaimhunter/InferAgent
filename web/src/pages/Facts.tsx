import { useEffect, useState, type FormEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { api, KINDS, type NoteQuery, type Overview, type PersonBrief } from "../api";
import { NoteList } from "../components/NoteList";

// 事实浏览：所有笔记，按类别 / 章节 / 人物 / 关键词筛。条件都放在网址里，链接可以直接分享。
export function Facts({ overview }: { overview: Overview | null }) {
  const [params, setParams] = useSearchParams();
  const kinds = params.getAll("kind");
  const num = (k: string) => (params.get(k) ? Number(params.get(k)) : undefined);
  const query: NoteQuery = {
    kind: kinds,
    person: params.get("person") ?? undefined,
    q: params.get("q") ?? undefined,
    chapter_from: num("from"),
    chapter_to: num("to"),
  };
  const page = num("page") ?? 1;

  // 改条件时回到第 1 页
  const update = (change: (p: URLSearchParams) => void) => {
    const next = new URLSearchParams(params);
    change(next);
    next.delete("page");
    setParams(next);
  };
  const toggleKind = (k: string) =>
    update((p) => {
      const rest = kinds.filter((x) => x !== k);
      p.delete("kind");
      for (const x of kinds.includes(k) ? rest : [...kinds, k]) p.append("kind", x);
    });

  // 文本框先在本地改，按"筛选"再生效
  const [form, setForm] = useState({ q: "", person: "", from: "", to: "" });
  useEffect(() => {
    setForm({
      q: params.get("q") ?? "",
      person: params.get("person") ?? "",
      from: params.get("from") ?? "",
      to: params.get("to") ?? "",
    });
  }, [params]);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    update((p) => {
      for (const [k, v] of Object.entries(form)) {
        if (v.trim()) p.set(k, v.trim());
        else p.delete(k);
      }
    });
  };

  const [names, setNames] = useState<PersonBrief[]>([]);
  useEffect(() => {
    api.persons(undefined, 600).then(setNames).catch(() => {});
  }, []);

  const filtered = kinds.length || query.person || query.q || query.chapter_from || query.chapter_to;

  return (
    <div className="facts">
      <aside className="filters">
        <h2>筛选</h2>
        <div className="filter-group">
          <h3>类别</h3>
          <div className="kind-chips">
            {KINDS.map((k) => (
              <button
                key={k}
                type="button"
                className={`chip kind-${k}${kinds.includes(k) ? " on" : ""}`}
                aria-pressed={kinds.includes(k)}
                onClick={() => toggleKind(k)}
              >
                {k}
                {overview && <span className="count">{overview.kinds[k]?.toLocaleString()}</span>}
              </button>
            ))}
          </div>
        </div>
        <form onSubmit={submit} className="filter-group">
          <label>
            <span>关键词</span>
            <input
              value={form.q}
              placeholder="例如 地点、称号"
              onChange={(e) => setForm({ ...form, q: e.target.value })}
            />
          </label>
          <label>
            <span>人物</span>
            <input
              value={form.person}
              list="person-names"
              placeholder="输入人物名称"
              onChange={(e) => setForm({ ...form, person: e.target.value })}
            />
            <datalist id="person-names">
              {names.map((p) => (
                <option key={p.name} value={p.name} />
              ))}
            </datalist>
          </label>
          <div className="chapter-range">
            <span>章节</span>
            <input
              type="number"
              min={1}
              value={form.from}
              placeholder="从"
              aria-label="从第几章"
              onChange={(e) => setForm({ ...form, from: e.target.value })}
            />
            <span>–</span>
            <input
              type="number"
              min={1}
              value={form.to}
              placeholder="到"
              aria-label="到第几章"
              onChange={(e) => setForm({ ...form, to: e.target.value })}
            />
          </div>
          <div className="form-actions">
            <button type="submit" className="primary">
              筛选
            </button>
            {filtered && (
              <button type="button" onClick={() => setParams(new URLSearchParams())}>
                清空
              </button>
            )}
          </div>
        </form>
        <p className="hint">
          标着“某某说”“某某心想”的是书中人物的说法，人物可能说错或说谎，只有“旁白”是作者叙述。
        </p>
      </aside>
      <section className="results">
        <NoteList
          query={query}
          page={page}
          onPage={(p) => {
            const next = new URLSearchParams(params);
            next.set("page", String(p));
            setParams(next);
          }}
        />
      </section>
    </div>
  );
}
