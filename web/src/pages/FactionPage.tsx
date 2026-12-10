import { useEffect, useMemo } from "react";
import { Link, useParams } from "react-router-dom";
import {
  catalogPaths,
  type BiographyBrief,
  type CitedSentence,
  type Daolun,
  type Faction,
  type FactionBrief,
} from "../api";
import { useCatalog } from "../catalog";
import { Cited } from "../components/Cite";
import { buildTree, daoHref, splitDoubt } from "../daolun";

// 势力志：版式同人物介绍。正文按百科的门派、世家词条分栏：概述 → 沿革（分期）→ 根基 → 传承 → 门规；
// 旁边是类型、历代主事、与其他势力。缺材料的栏目不显示。

export function FactionPage() {
  const name = useParams().name ?? "";
  const { data: f, error } = useCatalog<Faction>(catalogPaths.faction(name));
  const { data: biographies } = useCatalog<BiographyBrief[]>(catalogPaths.biographies);
  const { data: factionList } = useCatalog<FactionBrief[]>(catalogPaths.factions);
  const people = useMemo(() => new Set(biographies?.map((b) => b.name)), [biographies]);
  const factions = useMemo(() => new Set(factionList?.map((x) => x.name)), [factionList]);
  const { data: dao } = useCatalog<Daolun>(catalogPaths.daolun);
  const tree = useMemo(() => (dao ? buildTree(dao) : null), [dao]);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [name]);

  if (error)
    return (
      <p className="empty">
        还没有「{name}」的势力志。<Link to="/factions">回到势力</Link>
      </p>
    );
  if (!f) return <p className="empty">展卷中…</p>;

  let mark = 0;
  const para = (sentences: CitedSentence[]) =>
    sentences.map((s, j) => (
      <Cited
        key={j}
        sentence={s}
        notes={f.notes}
        places={f.places}
        mark={++mark}
      />
    ));
  const section = (title: string, sentences: CitedSentence[]) =>
    sentences.length > 0 && (
      <>
        <h2 className="profile-h">{title}</h2>
        <p className="profile-para">{para(sentences)}</p>
      </>
    );

  return (
    <article className="profile">
      <div className="profile-title">
        <h1 className="v-title">{f.name}</h1>
        <span className="seal" aria-hidden="true">
          {f.type.slice(0, 1)}
          <br />
          {f.type.slice(1, 2)}
        </span>
      </div>

      <div className="profile-main">
        <p className="epithet">
          <Cited
            sentence={{ text: f.epithet, note_ids: f.epithet_note_ids }}
            notes={f.notes}
            places={f.places}
            mark={++mark}
          />
        </p>
        <p className="profile-summary">{para(f.summary)}</p>

        <h2 className="profile-h">沿革</h2>
        {f.periods.map((p, i) => (
          <section key={i} className="period">
            <h3 className="period-title">
              {p.title}
              {p.chapters && (
                <span className="period-chapters">
                  出处 第 {p.chapters[0]}
                  {p.chapters[1] !== p.chapters[0] && `–${p.chapters[1]}`} 章
                </span>
              )}
            </h3>
            <p className="profile-para">{para(p.sentences)}</p>
          </section>
        ))}

        {section("根基", f.base)}
        {section("传承", f.legacy)}
        {section("门规家训", f.rules)}

        {f.appraisals.length > 0 && (
          <>
            <h2 className="profile-h">书中评价</h2>
            <ul className="appraisals">
              {f.appraisals.map((a, i) => (
                <li key={i}>
                  <span className="appraiser">{a.who}</span>
                  <Cited
                    sentence={{
                      text: a.text,
                      note_ids: a.note_ids,
                      pids: a.pids,
                    }}
                    notes={f.notes}
                    places={f.places}
                    mark={++mark}
                  />
                </li>
              ))}
            </ul>
          </>
        )}
        <p className="colophon">
          由 AI 依据截至第 {f.upto_chapter} 章的读书笔记写成。句末角标是出处：
          <span className="cm">银色</span>为作者叙述，
          <span className="cm hearsay">金色</span>
          为书中人物的说法；只凭人物说法照事实写的句子，点开角标可见理由。沿革各期旁的章节是这一期所引笔记的出处范围，不是起止年代。
        </p>
      </div>

      <aside className="profile-side">
        <section>
          <h2>类型</h2>
          <p className="side-value">{f.type}</p>
        </section>

        {tree && (() => {
          const self = tree.byName.get(f.name);
          if (!self || self.type !== "势力" || !self.parent) return null;
          const path = [...tree.path(f.name)];
          const peers = (tree.children.get(self.parent) ?? []).filter(
            (n) => n.type === "势力" && n.name !== f.name,
          );
          const daoNotes = dao!.notes;
          return (
            <>
              <section>
                <h2>道统</h2>
                <p className="dao-path">
                  {path.map((n, i) => (
                    <span key={n.name}>
                      {i > 0 && <span className="dao-sep">›</span>}
                      <Link to={daoHref(n)} className="dao-crumb">
                        {n.name}
                      </Link>
                    </span>
                  ))}
                  <Cited
                    sentence={{ text: "", note_ids: self.note_ids }}
                    notes={daoNotes}
                    mark={++mark}
                  />
                </p>
                {self.doubt && (
                  <p className="dao-doubt">
                    存疑：
                    {splitDoubt(self.doubt).map((part, i) =>
                      part.ids.length ? (
                        <Cited
                          key={i}
                          sentence={{ text: part.text, note_ids: part.ids }}
                          notes={daoNotes}
                          mark={++mark}
                        />
                      ) : (
                        <span key={i}>{part.text}</span>
                      ),
                    )}
                  </p>
                )}
              </section>
              {peers.length > 0 && (
                <section>
                  <h2>同承{self.parent}</h2>
                  <ul className="relations">
                    {peers.map((n) => (
                      <li key={n.name}>
                        {factions.has(n.name) ? (
                          <Link to={`/factions/${encodeURIComponent(n.name)}`} className="rel-name">
                            {n.name}
                          </Link>
                        ) : (
                          <span className="rel-name plain">{n.name}</span>
                        )}
                        {n.doubt && <span className="rel-kind">存疑</span>}
                      </li>
                    ))}
                  </ul>
                </section>
              )}
            </>
          );
        })()}

        {f.leaders.length > 0 && (
          <section>
            <h2>历代主事</h2>
            <ol className="relations leaders">
              {f.leaders.map((l, i) => (
                <li key={i}>
                  <Link
                    to={
                      people.has(l.name)
                        ? `/biography/${encodeURIComponent(l.name)}`
                        : `/persons/${encodeURIComponent(l.name)}`
                    }
                    className={
                      people.has(l.name) ? "rel-name" : "rel-name plain"
                    }
                  >
                    {l.name}
                  </Link>
                  <span className="rel-kind">{l.role}</span>
                </li>
              ))}
            </ol>
          </section>
        )}

        {f.relations.length > 0 && (
          <section>
            <h2>与其他势力</h2>
            <ul className="relations">
              {f.relations.map((r) => (
                <li key={r.name}>
                  {factions.has(r.name) ? (
                    <Link
                      to={`/factions/${encodeURIComponent(r.name)}`}
                      className="rel-name"
                    >
                      {r.name}
                    </Link>
                  ) : (
                    <span className="rel-name plain">{r.name}</span>
                  )}
                  <span className="rel-kind">{r.relation}</span>
                </li>
              ))}
            </ul>
          </section>
        )}
      </aside>
    </article>
  );
}
