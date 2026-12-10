import { useEffect } from "react";
import { Link } from "react-router-dom";
import { catalogPaths, type BiographyBrief } from "../api";
import { prefetchCatalog, useCatalog } from "../catalog";

export function Characters() {
  const { data: list, error } = useCatalog<BiographyBrief[]>(catalogPaths.biographies);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, []);

  return (
    <div className="characters">
      <header className="characters-head">
        <h1 className="section-title"><span>人物志</span></h1>
        <div className="characters-intro">
          <p>循着章节出处，读人物的生平、修行经历与书中评价。</p>
          <Link to="/persons">查全部人物笔记 →</Link>
        </div>
      </header>
      {error && <p className="empty">人物志加载失败，请刷新重试。</p>}
      {!list && !error && <p className="empty">展卷中…</p>}
      {list?.length === 0 && <p className="empty">还没有整理完的人物志。</p>}
      {list && list.length > 0 && (
        <ul className="bio-cards">
          {list.map((b) => (
            <li key={b.name}>
              <Link
                to={`/biography/${encodeURIComponent(b.name)}`}
                className="bio-card"
                onPointerEnter={() => prefetchCatalog(catalogPaths.biography(b.name))}
                onFocus={() => prefetchCatalog(catalogPaths.biography(b.name))}
              >
                <span className="bio-card-text">
                  <span className="bio-card-name">{b.name}</span>
                  <span className="bio-card-epithet">{b.epithet}</span>
                  <span className="bio-card-realm">
                    {b.realm ?? "修为不明"}
                    {b.dead && " · 已陨"}
                  </span>
                </span>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
