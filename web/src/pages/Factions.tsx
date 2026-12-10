import { useEffect } from "react";
import { Link } from "react-router-dom";
import { catalogPaths, type DaoNode, type Daolun, type FactionBrief } from "../api";
import { prefetchCatalog, useCatalog } from "../catalog";
import { buildTree, daoHref } from "../daolun";


function FactionCard({ f }: { f: FactionBrief }) {
  return (
    <li>
      <Link
        to={`/factions/${encodeURIComponent(f.name)}`}
        className="bio-card"
        onPointerEnter={() => prefetchCatalog(catalogPaths.faction(f.name))}
        onFocus={() => prefetchCatalog(catalogPaths.faction(f.name))}
      >
        <span className="bio-card-text">
          <span className="bio-card-name">{f.name}</span>
          <span className="bio-card-epithet">{f.epithet}</span>
          <span className="bio-card-realm">{f.type}</span>
        </span>
      </Link>
    </li>
  );
}

export function Factions() {
  const { data: list, error } = useCatalog<FactionBrief[]>(catalogPaths.factions);
  const { data: dao, error: daoError } = useCatalog<Daolun>(catalogPaths.daolun);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, []);

  const head = (
    <header className="characters-head">
      <h1 className="section-title">
        <span>势力志</span>
      </h1>
      <div className="characters-intro">
        <p>按资料中的传承关系浏览组织。</p>
        <Link to="/daolun">道统全图 →</Link>
      </div>
    </header>
  );

  if (error) return <p className="empty">势力志加载失败，请刷新重试。</p>;
  if (!list || (!dao && !daoError)) return <p className="empty">展卷中…</p>;

  const briefs = new Map(list.map((f) => [f.name, f]));
  const tree = dao ? buildTree(dao) : null;
  const factions = dao?.nodes.filter((n) => n.type === "势力") ?? [];
  const onTree = new Set(factions.filter((n) => tree?.path(n.name).length).map((n) => n.name));
  const rest = list.filter((f) => !onTree.has(f.name));

  // 根 → 直接上承 → 势力
  const roots = [...new Set(factions.flatMap((n) => tree?.path(n.name)[0]?.name ?? []))];
  const groups = roots.map((root) => {
    const mine = factions.filter((n) => tree?.path(n.name)[0]?.name === root);
    const parents = [...new Set(mine.map((n) => n.parent!))];
    return {
      root,
      subs: parents.map((p) => ({
        parent: tree!.byName.get(p)!,
        between: tree!.path(p).slice(1).map((n) => n.name), // 根和上承之间的几层
        items: mine.filter((n) => n.parent === p),
      })),
    };
  }).filter((g) => g.subs.length > 0);

  const named = (n: DaoNode) => (
    <Link key={n.name} to={daoHref(n)} className="dao-crumb">
      {n.name}
    </Link>
  );

  return (
    <div className="factions">
      {head}
      {groups.map((g) => (
        <section key={g.root} className="home-section">
          <h2 className="section-title">
            <span>{g.root}</span>
          </h2>
          {g.subs.map((s) => {
            const written = s.items.filter((n) => briefs.has(n.name));
            const unwritten = s.items.filter((n) => !briefs.has(n.name));
            return (
              <div key={s.parent.name} className="faction-group">
                <h3 className="faction-group-title">
                  {s.parent.name === g.root ? (
                    <span>直承{g.root}</span>
                  ) : (
                    <>
                      {s.between.map((b) => (
                        <span key={b}>
                          {named(tree!.byName.get(b)!)}
                          <span className="dao-sep">›</span>
                        </span>
                      ))}
                      {named(s.parent)}
                    </>
                  )}
                </h3>
                {written.length > 0 && (
                  <ul className="bio-cards">
                    {written.map((n) => (
                      <FactionCard key={n.name} f={briefs.get(n.name)!} />
                    ))}
                  </ul>
                )}
                {unwritten.length > 0 && (
                  <p className="faction-unwritten">
                    <span>未成志</span>
                    {unwritten.map((n) => (
                      <span key={n.name} className="dao-chip plain">
                        {n.name}
                      </span>
                    ))}
                  </p>
                )}
              </div>
            );
          })}
        </section>
      ))}
      {rest.length > 0 && (
        <section className="home-section">
          <h2 className="section-title">
            <span>道统未载</span>
          </h2>
          <p className="home-lead">书里没写明承哪一道统的，多是世家。</p>
          <ul className="bio-cards">
            {rest.map((f) => (
              <FactionCard key={f.name} f={f} />
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
