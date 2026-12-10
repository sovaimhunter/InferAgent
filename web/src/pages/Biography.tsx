import { useEffect, useMemo } from "react";
import { Link, useParams } from "react-router-dom";
import { catalogPaths, majorOf, type Biography as Bio, type BiographyBrief, type RealmStep } from "../api";
import { useCatalog } from "../catalog";
import { Cited } from "../components/Cite";

// 人物介绍：竖排题名 + 几段介绍（每句带出处角标）；旁边是修行（按大境界）和亲故

type Major = {
  name: string;
  chapter: number | null;
  detail: string;
  kind: RealmStep["kind"];
};

function majors(steps: RealmStep[]): Major[] {
  const out: Major[] = [];
  for (const s of steps) {
    if (s.kind === "death") {
      out.push({
        name: s.stage,
        chapter: s.chapter,
        detail: "",
        kind: "death",
      });
      continue;
    }
    if (s.kind === "unrecorded") {
      out.push({
        name: s.stage.replace("（笔记未记）", ""),
        chapter: null,
        detail: "",
        kind: "unrecorded",
      });
      continue;
    }
    const name = majorOf(s.level ?? 1);
    const last = out.at(-1);
    const where = s.chapter ? `第 ${s.chapter} 章` : "";
    if (last && last.name === name && last.kind === "stage")
      last.detail += `、${s.stage}（${where}）`;
    else
      out.push({
        name,
        chapter: s.chapter,
        detail: `${s.stage}（${where}）`,
        kind: "stage",
      });
  }
  return out;
}

export function Biography() {
  const name = useParams().name ?? "";
  const { data: bio, error } = useCatalog<Bio>(catalogPaths.biography(name));
  const { data: biographies } = useCatalog<BiographyBrief[]>(catalogPaths.biographies);
  const written = useMemo(() => new Set(biographies?.map((b) => b.name)), [biographies]);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [name]);

  if (error)
    return (
      <p className="empty">
        还没有「{name}」的介绍。<Link to="/">回到首页</Link>
      </p>
    );
  if (!bio) return <p className="empty">展卷中…</p>;

  let mark = 0;
  const road = majors(bio.realm);

  return (
    <article className="profile">
      <div className="profile-title">
        <h1 className="v-title">{bio.name}</h1>
        <span className="seal" aria-hidden="true">
          人<br />物
        </span>
      </div>

      <div className="profile-main">
        <p className="epithet">
          <Cited
            sentence={{ text: bio.epithet, note_ids: bio.epithet_note_ids }}
            notes={bio.notes}
            places={bio.places}
            mark={++mark}
          />
        </p>
        <p className="profile-summary">
          {bio.summary.map((s, j) => (
            <Cited
              key={j}
              sentence={s}
              notes={bio.notes}
              places={bio.places}
              mark={++mark}
            />
          ))}
        </p>

        <h2 className="profile-h">生平</h2>
        {bio.life.map((p, i) => (
          <div key={i}>
            <p className="profile-para">
              {p.sentences.map((s, j) => (
                <Cited
                  key={j}
                  sentence={s}
                  notes={bio.notes}
                  places={bio.places}
                  mark={++mark}
                />
              ))}
            </p>
          </div>
        ))}

        {bio.appraisals.length > 0 && (
          <>
            <h2 className="profile-h">书中评价</h2>
            <ul className="appraisals">
              {bio.appraisals.map((a, i) => (
                <li key={i}>
                  <span className="appraiser">{a.who}</span>
                  <Cited
                    sentence={{
                      text: a.text,
                      note_ids: a.note_ids,
                      pids: a.pids,
                    }}
                    notes={bio.notes}
                    places={bio.places}
                    mark={++mark}
                  />
                </li>
              ))}
            </ul>
          </>
        )}
        <p className="colophon">
          由 AI 依据截至第 {bio.upto_chapter} 章的读书笔记写成。句末角标是出处：
          <span className="cm">银色</span>为作者叙述，
          <span className="cm hearsay">金色</span>
          为书中人物的说法；只凭人物说法照事实写的句子，点开角标可见理由。
          <Link to={`/persons/${encodeURIComponent(bio.name)}`}>
            查看全部笔记
          </Link>
        </p>
      </div>

      <aside className="profile-side">
        <section>
          <h2>出场</h2>
          <p className="side-value">
            第 {bio.first_chapter}–{bio.last_chapter} 章
          </p>
        </section>

        {road.length > 0 && (
          <section>
            <h2>修行</h2>
            <ol className="road">
              {road.map((m, i) => (
                <li
                  key={i}
                  className={`road-${m.kind}`}
                  title={m.detail || undefined}
                >
                  <span className="road-name">{m.name}</span>
                  <span className="road-chapter">
                    {m.kind === "unrecorded"
                      ? "笔记未记"
                      : m.chapter
                        ? `第 ${m.chapter} 章${m.kind === "death" ? "记载" : "起"}`
                        : ""}
                  </span>
                </li>
              ))}
            </ol>
          </section>
        )}

        {bio.relations.length > 0 && (
          <section>
            <h2>亲故</h2>
            <ul className="relations">
              {bio.relations.map((r) => (
                <li key={r.name}>
                  <Link
                    to={
                      written.has(r.name)
                        ? `/biography/${encodeURIComponent(r.name)}`
                        : `/persons/${encodeURIComponent(r.name)}`
                    }
                    className={
                      written.has(r.name) ? "rel-name" : "rel-name plain"
                    }
                  >
                    {r.name}
                  </Link>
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
