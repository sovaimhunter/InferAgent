import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { catalogPaths, type Timeline, type TimelineEvent } from "../api";
import { useCatalog } from "../catalog";
import { Cited, speaker } from "../components/Cite";
import "./events.css";

const KINDS = ["证道", "陨落", "大战", "灭门", "立国", "灭国", "道统", "其他"] as const;

function chapterBand(event: TimelineEvent) {
  if (event.source === "往事") return "past";
  if (event.chapter == null) return "unknown";
  return String(Math.floor(event.chapter / 100) * 100);
}

function bandLabel(band: string, last: number | null) {
  if (band === "past") return "正文以前";
  if (band === "unknown") return "章节未载";
  const start = Number(band);
  return `第 ${start || 1}–${Math.min(start + 99, last ?? Infinity)} 章`;
}

function eventDate(event: TimelineEvent) {
  // 往事：所属时代（时代框架，见 inferagent/write/chrono.py）+ 书里给的年数
  if (event.source === "往事") return [event.era, event.ago].filter(Boolean).join(" · ");
  return event.chapter ? `第 ${event.chapter} 章` : "";
}

function EventEvidence({ event, data }: { event: TimelineEvent; data: Timeline }) {
  const [open, setOpen] = useState(false);
  const notes = [...new Set(event.note_ids)].flatMap((id) => data.notes[String(id)] ?? []);
  const places = [...new Set(event.pids)].flatMap((id) => data.places[String(id)] ?? []);
  if (!notes.length && !places.length && !event.doubt) return null;

  return (
    <details className="ev-evidence" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>{event.doubt ? "脉络与依据 · 先后存疑" : "脉络与依据"}</summary>
      {open && <div className="ev-evidence-body">
        {event.doubt && <p><strong>存疑</strong> {event.doubt}</p>}
        {notes.length > 0 && (
          <ol className="ev-source-notes" aria-label="读书笔记">
            {notes.map((note) => (
              <li key={note.id}>
                <small>{note.chapter ? `第 ${note.chapter} 章 · ` : ""}{speaker(note)}</small>
                <p>{note.content}</p>
              </li>
            ))}
          </ol>
        )}
        {places.length > 0 && <p className="ev-text-sources"><strong>原文出处</strong> {places.join("、")}</p>}
      </div>}
    </details>
  );
}

function RecordEntry({ event, data, mark, mixed, linked }: {
  event: TimelineEvent;
  data: Timeline;
  mark: number;
  mixed: boolean;
  linked: boolean;
}) {
  return (
    <li className="ev-entry" id={`event-${event.id}`} data-kind={event.kind} data-linked={linked}>
      <div className="ev-entry-text">
        <span className="ev-kind">{event.kind}</span>
        {mixed && event.tier === "主线" && <span className="ev-main-mark" title="主线" aria-label="主线">◆</span>}
        <Cited
          sentence={{ text: event.text, note_ids: event.note_ids, pids: event.pids }}
          notes={data.notes}
          places={data.places}
          mark={mark}
        />
      </div>
      {(!!event.who?.length || event.source === "往事" && event.chapter != null) && (
        <div className="ev-entry-meta">
          {event.source === "往事" && event.chapter != null && <span>见第 {event.chapter} 章</span>}
          {event.who?.map((name) => data.links[name]
            ? <Link key={name} to={data.links[name]}>{name}</Link>
            : <span key={name}>{name}</span>)}
        </div>
      )}
      {event.after_text && <p className="ev-prelude"><strong>前序</strong> {event.after_text}</p>}
      <EventEvidence event={event} data={data} />
    </li>
  );
}

function ChronicleBand({ band, events, data, mixed, linked }: {
  band: string;
  events: TimelineEvent[];
  data: Timeline;
  mixed: boolean;
  linked?: string;
}) {
  const dated: { label: string; entries: TimelineEvent[] }[] = [];
  for (const event of events) {
    const label = eventDate(event);
    const previous = dated.at(-1);
    if (previous?.label === label) previous.entries.push(event);
    else dated.push({ label, entries: [event] });
  }

  let mark = 0;
  return (
    <section className="ev-volume" data-band={band} id={`ev-band-${band}`} aria-labelledby={`ev-label-${band}`}>
      <header className="ev-ledger-head">
        <h3 id={`ev-label-${band}`}>{bandLabel(band, data.upto_chapter)}</h3>
        <span>{events.length} 件</span>
      </header>
      <div className="ev-records">
        {dated.map(({ label, entries }) => (
          <div className="ev-date-group" key={entries[0].id}>
            {label && <h4>{label}</h4>}
            <ol aria-label={label || "时间未详的事件"}>
              {entries.map((event) => (
                <RecordEntry key={event.id} event={event} data={data}
                  mark={++mark} mixed={mixed} linked={event.id === linked} />
              ))}
            </ol>
          </div>
        ))}
      </div>
    </section>
  );
}

export function Events() {
  const { data, error } = useCatalog<Timeline>(catalogPaths.timeline);
  const [params, setParams] = useSearchParams();
  const [kinds, setKinds] = useState<Set<string>>(new Set());
  const ledger = useRef<HTMLDivElement>(null);
  const controls = useRef<HTMLDivElement>(null);
  const [activeBand, setActiveBand] = useState<string>();
  const all = params.get("all") !== "0";

  useEffect(() => {
    const previous = document.title;
    document.title = "大事 · InferAgent";
    return () => { document.title = previous; };
  }, []);

  const groups = new Map<string, TimelineEvent[]>();
  const counts = new Map<string, number>();
  let shown = 0;
  for (const event of data?.events ?? []) {
    if (!all && event.tier !== "主线") continue;
    counts.set(event.kind, (counts.get(event.kind) ?? 0) + 1);
    const band = chapterBand(event);
    const group = groups.get(band) ?? [];
    if (!kinds.size || kinds.has(event.kind)) {
      group.push(event);
      shown++;
    }
    groups.set(band, group);
  }

  const bands = [...groups.keys()];
  const requestedBand = params.get("band");
  const selectedBand = activeBand && groups.get(activeBand)?.length
    ? activeBand : bands.find((band) => groups.get(band)?.length);
  const requestedEvent = params.get("event");
  const eventAnchor = requestedEvent && [...groups.values()].some(
    (events) => events.some(({ id }) => id === requestedEvent),
  ) ? requestedEvent : undefined;
  const loaded = !!data;

  useEffect(() => {
    if (!loaded) return;
    const target = eventAnchor ? document.getElementById(`event-${eventAnchor}`)
      : requestedBand ? document.getElementById(`ev-band-${requestedBand}`) : null;
    target?.scrollIntoView({ block: eventAnchor ? "center" : "start" });
  }, [loaded, eventAnchor, requestedBand, all]);

  useEffect(() => {
    if (!loaded) return;
    let frame = 0;
    function update() {
      frame = 0;
      const sections = ledger.current?.querySelectorAll<HTMLElement>("[data-band]");
      if (!sections?.length) return;
      let active = sections[0];
      const boundary = (controls.current?.getBoundingClientRect().bottom ?? 120) + 20;
      for (const section of sections) {
        if (section.getBoundingClientRect().top > boundary) break;
        active = section;
      }
      setActiveBand(active.dataset.band);
    }
    function schedule() {
      if (!frame) frame = requestAnimationFrame(update);
    }
    update();
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    return () => {
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
      cancelAnimationFrame(frame);
    };
  }, [loaded, all, kinds]);

  function toggle(kind: string) {
    setKinds((old) => {
      const next = new Set(old);
      if (next.has(kind)) next.delete(kind);
      else next.add(kind);
      return next;
    });
  }

  function selectBand(band: string) {
    setActiveBand(band);
    if (band === requestedBand && !requestedEvent) {
      document.getElementById(`ev-band-${band}`)?.scrollIntoView({ block: "start" });
      return;
    }
    const next = new URLSearchParams(params);
    next.set("band", band);
    next.delete("event");
    setParams(next, { replace: true });
  }

  function changeScope(nextAll: boolean) {
    if (nextAll === all) return;
    const next = new URLSearchParams(params);
    if (activeBand && !requestedEvent) next.set("band", activeBand);
    if (nextAll) next.delete("all");
    else {
      next.set("all", "0");
      const available = new Set(data?.events.filter((e) => e.tier === "主线").map((e) => e.kind));
      setKinds((old) => new Set([...old].filter((kind) => available.has(kind))));
    }
    setParams(next);
  }

  return (
    <div className="events">
      <header className="ev-headed">
        <div className="ev-heading">
          <h1>大事纪</h1>
          {data && (
            <p>{shown} 件大事{data.upto_chapter ? ` · 收录至第 ${data.upto_chapter} 章` : ""}</p>
          )}
        </div>
        {data && (
          <div className="ev-chronology" role="group" aria-label="章节刻度">
            {bands.filter((band) => band === "past").map((band) => (
              <button key={band} type="button" className="ev-past"
                aria-pressed={band === selectedBand} disabled={!groups.get(band)?.length}
                onClick={() => selectBand(band)}>正文以前</button>
            ))}
            <div className="ev-ticks">
              {bands.filter((band) => band !== "past" && band !== "unknown").map((band) => {
                const label = bandLabel(band, data.upto_chapter);
                const count = groups.get(band)?.length ?? 0;
                const labeled = Number(band) % 400 === 0;
                return (
                  <button key={band} type="button" className="ev-tick" data-labeled={labeled}
                    aria-label={`${label}，${count} 件`} title={`${label} · ${count} 件`}
                    aria-pressed={band === selectedBand} disabled={!count} onClick={() => selectBand(band)}>
                    {labeled && <span aria-hidden="true">{band === "0" ? "1" : band}</span>}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </header>

      {error && <p className="empty">大事线还没有定稿。</p>}
      {!data && !error && <p className="empty">展卷中…</p>}
      {data && (
        <>
          <div className="ev-controls" ref={controls}>
            <div className="ev-scope" role="group" aria-label="收录范围">
              <button type="button" aria-pressed={all} onClick={() => changeScope(true)}>全部</button>
              <button type="button" aria-pressed={!all} onClick={() => changeScope(false)}>主线</button>
            </div>
            <details className="ev-categories">
              <summary>{kinds.size ? `类别 · ${[...kinds].join("、")}` : "按类别"}</summary>
              <div className="ev-filter" role="group" aria-label="按类别筛选">
                {KINDS.filter((kind) => counts.has(kind)).map((kind) => (
                  <button key={kind} type="button" className="ev-chip" data-kind={kind}
                    aria-pressed={kinds.has(kind)} onClick={() => toggle(kind)}>
                    {kind} <span>{counts.get(kind)}</span>
                  </button>
                ))}
                {kinds.size > 0 && <button type="button" className="ev-clear" onClick={() => setKinds(new Set())}>清除</button>}
              </div>
            </details>
            <label className="ev-jump">
              <span>跳到章段</span>
              <select aria-label="跳到章段" value={selectedBand ?? ""} onChange={(event) => selectBand(event.target.value)}>
                {!selectedBand && <option value="" disabled>暂无大事</option>}
                {bands.map((band) => (
                  <option key={band} value={band} disabled={!groups.get(band)?.length}>
                    {bandLabel(band, data.upto_chapter)}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {shown ? (
            <div className="ev-ledger" ref={ledger}>
              {!!groups.get("past")?.length && (
                <section className="ev-part" aria-labelledby="ev-part-past">
                  <h2 className="ev-part-title" id="ev-part-past">往事</h2>
                  <ChronicleBand band="past" events={groups.get("past")!} data={data} mixed={all} linked={eventAnchor} />
                </section>
              )}
              {bands.some((band) => band !== "past" && groups.get(band)?.length) && (
                <section className="ev-part" aria-labelledby="ev-part-main">
                  <h2 className="ev-part-title" id="ev-part-main">正文大事</h2>
                  {bands.map((band) => {
                    const events = groups.get(band);
                    return band !== "past" && events?.length ? (
                      <ChronicleBand key={band} band={band} events={events} data={data} mixed={all} linked={eventAnchor} />
                    ) : null;
                  })}
                </section>
              )}
            </div>
          ) : <p className="empty">当前筛选没有大事。</p>}
        </>
      )}
    </div>
  );
}
