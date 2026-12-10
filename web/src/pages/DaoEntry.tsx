import { useEffect, useMemo } from "react";
import { Link, useParams } from "react-router-dom";
import {
  catalogPaths,
  type BiographyBrief,
  type CitedSentence,
  type DaoEntry as Entry,
  type DaoNode,
  type Daolun,
} from "../api";
import { useCatalog } from "../catalog";
import { Cited } from "../components/Cite";
import { buildTree, daoHref } from "../daolun";

// 道论词条：版式同势力志。正文：定位 → 概述 → 位次与来历 → 要旨 → 书中要事 → 各家说法；
// 旁边是归属（道统树上的位置，手工定的）、执掌与传人、相关词条。缺材料的栏目不显示。

function familyLabel(family: string) {
  return family;
}

export function DaoEntry() {
  const name = useParams().name ?? "";
  const { data: e, error } = useCatalog<Entry>(catalogPaths.daoEntry(name));
  const { data: dao } = useCatalog<Daolun>(catalogPaths.daolun);
  const { data: biographies } = useCatalog<BiographyBrief[]>(catalogPaths.biographies);
  const tree = useMemo(() => (dao ? buildTree(dao) : null), [dao]);
  const people = useMemo(() => new Set(biographies?.map((b) => b.name)), [biographies]);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [name]);

  if (error)
    return (
      <p className="empty">
        还没有「{name}」的道论词条。<Link to="/daolun">回到道论</Link>
      </p>
    );
  if (!e) return <p className="empty">展卷中…</p>;

  const self = tree?.byName.get(name);
  let mark = 0;
  const para = (sentences: CitedSentence[]) =>
    sentences.map((s, j) => (
      <Cited key={j} sentence={s} notes={e.notes} places={e.places} mark={++mark} />
    ));
  const section = (title: string, sentences: CitedSentence[]) =>
    sentences.length > 0 && (
      <>
        <h2 className="profile-h">{title}</h2>
        <p className="profile-para">{para(sentences)}</p>
      </>
    );
  // 相关词条往哪儿链：写成词条的进词条，势力志进势力志，树上的进道论图，其余不链
  const relatedLink = (n: string): string | null => {
    const node: DaoNode | undefined = tree?.byName.get(n);
    if (node?.entry) return `/daolun/${encodeURIComponent(n)}`;
    if (node?.type === "势力" && node.writeup) return `/factions/${encodeURIComponent(n)}`;
    if (node) return daoHref(node);
    return null;
  };
  const seal = self?.type === "德" ? "果位" : (self?.type ?? "道论");

  return (
    <article className="profile">
      <div className="profile-title">
        <h1 className="v-title">{e.name}</h1>
        <span className="seal" aria-hidden="true">
          {seal.slice(0, 1)}
          <br />
          {seal.slice(1, 2)}
        </span>
      </div>

      <div className="profile-main">
        <p className="epithet">
          <Cited
            sentence={{ text: e.epithet, note_ids: e.epithet_note_ids }}
            notes={e.notes}
            places={e.places}
            mark={++mark}
          />
        </p>
        <p className="profile-summary">{para(e.summary)}</p>
        {section("位次与来历", e.origin)}
        {section("要旨", e.teachings)}
        {section("书中要事", e.events)}
        {e.sayings.length > 0 && (
          <>
            <h2 className="profile-h">各家说法</h2>
            <ul className="appraisals">
              {e.sayings.map((a, i) => (
                <li key={i}>
                  <span className="appraiser">{a.who}</span>
                  <Cited
                    sentence={{ text: a.text, note_ids: a.note_ids, pids: a.pids }}
                    notes={e.notes}
                    places={e.places}
                    mark={++mark}
                  />
                </li>
              ))}
            </ul>
          </>
        )}
        <p className="colophon">
          由 AI 依据截至第 {e.upto_chapter} 章的读书笔记写成。书中的设定多借人物之口交代，
          正文照事实转述，各执一词的列在「各家说法」。
          句末角标是出处：<span className="cm">银色</span>为作者叙述，
          <span className="cm hearsay">金色</span>为书中人物的说法，点开可见为什么照事实写。归属一栏是编者按笔记逐条定的。
        </p>
      </div>

      <aside className="profile-side">
        {self && tree && (
          <section>
            <h2>归属</h2>
            {self.family && <p className="side-value">{familyLabel(self.family)}</p>}
            {tree.path(name).length > 0 && (
              <p className="dao-path">
                {tree.path(name).map((n, i) => (
                  <span key={n.name}>
                    {i > 0 && <span className="dao-sep">›</span>}
                    <Link to={relatedLink(n.name) ?? daoHref(n)} className="dao-crumb">
                      {n.name}
                    </Link>
                  </span>
                ))}
              </p>
            )}
            {self.aliases.length > 0 && <p className="dao-alias">又称 {self.aliases.join("、")}</p>}
            {self.doubt && <p className="dao-doubt">存疑：{self.doubt.replace(/（?#\d+）?/g, "")}</p>}
            <p className="dao-alias">
              <Link to={daoHref(self)}>在{self.type === "德" ? "德表" : "道脉图"}中查看 →</Link>
            </p>
          </section>
        )}

        {e.holders.length > 0 && (
          <section>
            <h2>执掌与传人</h2>
            <ul className="relations">
              {e.holders.map((h, i) => (
                <li key={i}>
                  <Link
                    to={
                      people.has(h.name)
                        ? `/biography/${encodeURIComponent(h.name)}`
                        : `/persons/${encodeURIComponent(h.name)}`
                    }
                    className={people.has(h.name) ? "rel-name" : "rel-name plain"}
                  >
                    {h.name}
                  </Link>
                  <span className="rel-kind">{h.role}</span>
                </li>
              ))}
            </ul>
          </section>
        )}

        {e.related.length > 0 && (
          <section>
            <h2>相关词条</h2>
            <ul className="relations">
              {e.related.map((r) => {
                const to = relatedLink(r.name);
                return (
                  <li key={r.name}>
                    {to ? (
                      <Link to={to} className="rel-name">
                        {r.name}
                      </Link>
                    ) : (
                      <span className="rel-name plain">{r.name}</span>
                    )}
                    <span className="rel-kind">{r.relation}</span>
                  </li>
                );
              })}
            </ul>
          </section>
        )}
      </aside>
    </article>
  );
}
