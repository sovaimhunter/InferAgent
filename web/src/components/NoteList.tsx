import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type Note, type NotePage, type NoteQuery } from "../api";

// 笔记列表：按条件取一页，下面翻页。条件变了回到第 1 页由调用方负责（page 放在网址里）。
export function NoteList({
  query,
  page,
  onPage,
}: {
  query: NoteQuery;
  page: number;
  onPage: (page: number) => void;
}) {
  const size = 50;
  const [data, setData] = useState<NotePage | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const key = JSON.stringify({ ...query, page });

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setError(null);
    api
      .notes({ ...query, page, size })
      .then((d) => alive && setData(d))
      .catch((e: Error) => alive && setError(e.message))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  if (error) return <p className="empty">出错了：{error}</p>;
  if (!data) return <p className="empty">加载中…</p>;

  const pages = Math.max(1, Math.ceil(data.total / size));
  return (
    <div className={loading ? "notes loading" : "notes"}>
      <p className="result-count">
        共 <strong>{data.total.toLocaleString()}</strong> 条笔记
        {pages > 1 && `，第 ${page} / ${pages} 页`}
      </p>
      {data.items.length === 0 ? (
        <p className="empty">没有符合条件的笔记。</p>
      ) : (
        <ol className="note-list">
          {data.items.map((n) => (
            <NoteCard key={n.id} note={n} />
          ))}
        </ol>
      )}
      {pages > 1 && <Pager page={page} pages={pages} onPage={onPage} />}
    </div>
  );
}

function speaker(n: Note): string {
  if (n.speaker_type === "旁白") return "旁白";
  const who = n.speaker_name ?? "某人";
  return n.speaker_type === "对话" ? `${who} 说` : `${who} 心想`;
}

export function NoteCard({ note }: { note: Note }) {
  const claimed = note.speaker_type !== "旁白";
  return (
    <li className="note">
      <div className="note-head">
        <span className={`kind kind-${note.kind}`}>{note.kind}</span>
        <span className="chapter">{note.chapter ? `第 ${note.chapter} 章` : "章节不明"}</span>
        <span
          className={claimed ? "speaker claimed" : "speaker"}
          title={claimed ? "人物的说法，不一定是真的" : "作者叙述"}
        >
          {speaker(note)}
        </span>
      </div>
      <p className="note-text">{note.content}</p>
      <div className="note-foot">
        {note.persons.map((p) => (
          <Link key={p} to={`/persons/${encodeURIComponent(p)}`} className="person-tag">
            {p}
          </Link>
        ))}
        <span className="note-id">笔记 #{note.id}</span>
      </div>
    </li>
  );
}

function Pager({
  page,
  pages,
  onPage,
}: {
  page: number;
  pages: number;
  onPage: (p: number) => void;
}) {
  const go = (p: number) => {
    onPage(p);
    window.scrollTo({ top: 0 });
  };
  return (
    <nav className="pager" aria-label="翻页">
      <button disabled={page <= 1} onClick={() => go(1)}>
        首页
      </button>
      <button disabled={page <= 1} onClick={() => go(page - 1)}>
        上一页
      </button>
      <span>
        {page} / {pages}
      </span>
      <button disabled={page >= pages} onClick={() => go(page + 1)}>
        下一页
      </button>
      <button disabled={page >= pages} onClick={() => go(pages)}>
        末页
      </button>
    </nav>
  );
}
