import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type PersonBrief } from "../api";

// 人物列表：按相关笔记多少排，可以搜名字
export function Persons() {
  const [q, setQ] = useState("");
  const [list, setList] = useState<PersonBrief[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const timer = setTimeout(() => {
      api
        .persons(q.trim() || undefined)
        .then((d) => alive && setList(d))
        .catch((e: Error) => alive && setError(e.message));
    }, 200);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [q]);

  return (
    <div className="persons-page">
      <div className="page-head">
        <h1>人物</h1>
        <input
          className="search"
          value={q}
          placeholder="搜名字…"
          aria-label="搜人物名字"
          onChange={(e) => setQ(e.target.value)}
        />
      </div>
      {error && <p className="empty">出错了：{error}</p>}
      {!list && !error && <p className="empty">加载中…</p>}
      {list && list.length === 0 && <p className="empty">没有找到这个名字。</p>}
      {list && (
        <ul className="person-grid">
          {list.map((p) => (
            <li key={p.name}>
              <Link to={`/persons/${encodeURIComponent(p.name)}`} className="person-card">
                <span className="person-name">{p.name}</span>
                <span className="person-meta">
                  {p.notes} 条笔记{p.first_chapter && ` · 第 ${p.first_chapter} 章登场`}
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
