import { useEffect, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { api, KINDS, type Person as PersonData } from "../api";
import { NoteList } from "../components/NoteList";

// 人物页：状态时间线（代码从笔记里排出来的，不经过 LLM）+ 这个人的全部笔记
export function Person() {
  const name = useParams().name ?? "";
  const [params, setParams] = useSearchParams();
  const kind = params.get("kind") ?? undefined;
  const page = Number(params.get("page") ?? 1);
  const [person, setPerson] = useState<PersonData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setPerson(null);
    setError(null);
    api
      .person(name)
      .then((d) => alive && setPerson(d))
      .catch((e: Error) => alive && setError(e.message));
    return () => {
      alive = false;
    };
  }, [name]);

  if (error)
    return (
      <p className="empty">
        {error}：{name}。<Link to="/persons">回到人物列表</Link>
      </p>
    );
  if (!person) return <p className="empty">加载中…</p>;

  const setKind = (k?: string) => setParams(k ? { kind: k } : {});
  const states = Object.entries(person.states).filter(([, steps]) => steps.length > 0);
  const facts = ["境界", "生死", "身份"].map((field) => person.facts[field]).filter(Boolean);

  return (
    <div className="person-page">
      <p className="crumb">
        <Link to="/persons">人物</Link> / {person.name}
      </p>
      <header className="person-header">
        <h1>{person.name}</h1>
        <p>
          {person.notes} 条相关笔记
          {person.first_chapter && ` · 出现于第 ${person.first_chapter}–${person.last_chapter} 章`}
        </p>
      </header>

      {facts.length > 0 && (
        <section className="timeline-section verified-section">
          <h2>核实信息</h2>
          <dl className="timeline verified-facts">
            {facts.map((fact) => (
              <div key={fact.field} className="timeline-row">
                <dt>{fact.field}</dt>
                <dd>
                  <span className="step-value">{fact.value ?? "查不到（沿用笔记时间线）"}</span>
                  {fact.chapter && <span className="step-chapter">第 {fact.chapter} 章</span>}
                  <p className="fact-reason">{fact.reason}</p>
                </dd>
              </div>
            ))}
          </dl>
        </section>
      )}

      <section className="timeline-section">
        <h2>状态变化</h2>
        {states.length === 0 ? (
          <p className="empty small">笔记里没有记下这个人的修为、身份、生死或所在势力的变化。</p>
        ) : (
          <dl className="timeline">
            {states.map(([label, steps]) => (
              <div key={label} className="timeline-row">
                <dt>{label}</dt>
                <dd>
                  <ol>
                    {steps.map((s) => (
                      <li key={s.note_id} title={`笔记 #${s.note_id}`}>
                        <span className="step-value">{s.value}</span>
                        <span className="step-chapter">
                          {s.chapter ? `第 ${s.chapter} 章` : "章节不明"}
                        </span>
                      </li>
                    ))}
                  </ol>
                </dd>
              </div>
            ))}
          </dl>
        )}
      </section>

      <section>
        <h2>全部笔记</h2>
        <div className="kind-chips inline">
          <button type="button" className={`chip${!kind ? " on" : ""}`} onClick={() => setKind()}>
            全部<span className="count">{person.notes}</span>
          </button>
          {KINDS.filter((k) => person.kinds[k]).map((k) => (
            <button
              key={k}
              type="button"
              className={`chip kind-${k}${kind === k ? " on" : ""}`}
              aria-pressed={kind === k}
              onClick={() => setKind(k)}
            >
              {k}
              <span className="count">{person.kinds[k]}</span>
            </button>
          ))}
        </div>
        <NoteList
          query={{ person: person.name, kind: kind ? [kind] : [] }}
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
