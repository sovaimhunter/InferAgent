import { useMemo, useState, type CSSProperties } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { catalogPaths, type BiographyBrief, type CitedNote, type Lineage as Tree, type Member } from "../api";
import { useCatalog } from "../catalog";
import { speaker } from "../components/Cite";
import { LineageCanvas } from "../components/LineageCanvas";


type Picked = { title: string; name: string; ids: number[]; pids: number[] };

function Node({
  m,
  review,
  written,
  pick,
  parentRow,
}: {
  m: Member;
  review: boolean;
  written: Set<string>;
  pick: (p: Picked) => void;
  parentRow?: number;
}) {
  const nextRow = (parentRow ?? -1) + 1;
  const row = nextRow;
  const pending = review && m.parent_status === "pending";
  const hasBiography = written.has(m.name);
  const fan = m.parent_source === "书友";
  const cardClass = `lin-card lin-${m.role}${hasBiography ? " lin-biography" : ""}${pending ? " lin-pending" : ""}`;
  const card = (
    <span className="lin-text">
      {m.title && <span className="lin-meta lin-title">{m.title}</span>}
      <span className="lin-name">{m.name}</span>
      <span className="lin-details">
        <span className="lin-meta">
          {m.stage ?? "修为不明"}
          {m.dead && " · 陨"}
        </span>
        {m.adopted_from && <span className="lin-meta lin-adopted">过继 · 生父{m.adopted_from}</span>}
        {hasBiography && <span className="lin-bio-label">人物志</span>}
      </span>
      {fan && <span className="lin-source-mark" role="img" aria-label="据书友整理" title="据书友整理">∗</span>}
    </span>
  );
  return (
    <li style={{ "--lin-row-skip": row - nextRow } as CSSProperties}>
      {parentRow !== undefined && m.gap && (
        <span className="lin-gap" title="书里只写明是这一脉的后人，中间几代没有记载">
          {m.gap === "代数不明" ? "中间几代未载" : m.gap}
        </span>
      )}
      <div className="lin-household" id={`世系-${m.name}`}>
        <div className="lin-couple">
          {review ? (
            <button
              type="button"
              className={cardClass}
              title={m.via_sibling ? `父母未载，按兄弟姐妹 ${m.via_sibling} 挂在此处` : undefined}
              onClick={() => pick({ title: `${m.name} 挂在这里的依据`, name: m.name, ids: m.parent_note_ids, pids: m.parent_pids })}
            >
              {card}
            </button>
          ) : (
            <Link to={`/${hasBiography ? "biography" : "persons"}/${encodeURIComponent(m.name)}`} className={cardClass}>
              {card}
            </Link>
          )}
          {m.spouses.map((s) => {
            const hasBiography = written.has(s.name);
            const className = `lin-card lin-spouse${hasBiography ? " lin-biography" : ""}${review && s.status === "pending" ? " lin-pending" : ""}`;
            const label = (
              <span className="lin-text">
                <span className="lin-name">{s.name}</span>
                <span className="lin-details">
                  <span className="lin-meta">{s.form}</span>
                  {hasBiography && <span className="lin-bio-label">人物志</span>}
                </span>
                {s.source === "书友" && (
                  <span className="lin-source-mark" role="img" aria-label="据书友整理" title="据书友整理">∗</span>
                )}
              </span>
            );
            if (review) {
              return (
                <button type="button" key={s.name} className={className}
                  onClick={() => pick({ title: `${m.name} 与 ${s.name}`, name: s.name, ids: s.note_ids, pids: s.pids })}>
                  {label}
                </button>
              );
            }
            return hasBiography ? (
              <Link key={s.name} to={`/biography/${encodeURIComponent(s.name)}`} className={className}>{label}</Link>
            ) : (
              <span key={s.name} className={className}>{label}</span>
            );
          })}
        </div>
      </div>
      {m.children.length > 0 && (
        <ul>
          {m.children.map((child) => (
            <Node key={child.name} m={child} review={review} written={written} pick={pick} parentRow={row} />
          ))}
        </ul>
      )}
    </li>
  );
}

export function Lineage() {
  const [params] = useSearchParams();
  const review = params.get("review") === "1";
  const { data: tree, error } = useCatalog<Tree>(
    review ? catalogPaths.lineageReview : catalogPaths.lineage,
    !review,
  );
  const { data: biographies } = useCatalog<BiographyBrief[]>(catalogPaths.biographies);
  const written = useMemo(() => new Set(biographies?.map((b) => b.name)), [biographies]);
  const [picked, setPicked] = useState<Picked | null>(null);
  const names = useMemo(() => {
    const names: string[] = [];
    function add(member: Member) {
      names.push(member.name);
      member.children.forEach(add);
    }
    tree?.roots.forEach(add);
    return names;
  }, [tree]);
  const linkedPerson = params.get("person");
  const viewKey = `inferagent-lineage-view:${review ? "review" : "read"}:${linkedPerson ?? ""}`;

  const evidence = useMemo<CitedNote[]>(
    () => (picked && tree ? picked.ids.map((i) => tree.notes[String(i)]).filter(Boolean) : []),
    [picked, tree],
  );

  if (error) return <p className="empty">世系加载失败：{error}</p>;
  if (!tree) return <p className="empty">展卷中…</p>;
  if (!tree.roots.length)
    return <p className="empty">还没有可展示的亲属关系。</p>;

  const cardProps = { review, written, pick: setPicked };

  return (
    <div className="lineage">
      <header className="lineage-head">
        <h1 className="section-title"><span>人物世系</span></h1>
        <p className="lineage-legend">
          <span className="lin-card lin-血脉 lin-sample">本家血脉</span>
          <span className="lin-card lin-biography lin-sample">人物志</span>
          {review && <span className="lin-card lin-血脉 lin-pending lin-sample">待核</span>}
          <span className="lin-source-key"><span aria-hidden="true">∗</span> 据书友整理</span>
        </p>
        <p className="lineage-note">
          {tree.members} 人。按字辈对齐，亲缘连线以现有记载为准。
          {review && ` 核对模式：待核 ${tree.pending} 条，点人物卡片看依据。`}
        </p>
      </header>

      <LineageCanvas key={viewKey} storageKey={viewKey} names={names} initialPerson={linkedPerson}>
        <ul className="lin-tree" role="list" aria-label="人物世系全谱">
          {tree.roots.map((root) => <Node key={root.name} m={root} {...cardProps} />)}
        </ul>
      </LineageCanvas>
      {review && picked && (
        <aside className="lin-evidence" role="dialog">
          <button type="button" className="lin-close" onClick={() => setPicked(null)} aria-label="关闭">
            ×
          </button>
          <h2>{picked.title}</h2>
          {written.has(picked.name) && (
            <Link className="lin-evidence-bio" to={`/biography/${encodeURIComponent(picked.name)}`}>
              查看{picked.name}的人物志 →
            </Link>
          )}
          {picked.pids.length > 0 && (
            <p className="cite-note">
              <span className="cite-meta">原文依据（只标出处，不收录原文）</span>
              <span className="cite-content">
                {picked.pids.map((p) => tree.places[String(p)] ?? `段落 ${p}`).join("、")}
              </span>
            </p>
          )}
          {evidence.length === 0 && picked.pids.length === 0 ? (
            <p className="empty small">没有依据（祖先，或按兄弟姐妹挂上来的）。</p>
          ) : (
            evidence.map((n) => (
              <p key={n.id} className="cite-note">
                <span className="cite-meta">
                  第 {n.chapter} 章 · {speaker(n)} · #{n.id}
                </span>
                <span className="cite-content">{n.content}</span>
              </p>
            ))
          )}
        </aside>
      )}
    </div>
  );
}
