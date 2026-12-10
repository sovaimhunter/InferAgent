import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { CitedNote, CitedSentence } from "../api";

// 一句话 + 后面的出处角标。点角标弹出依据的笔记（只有笔记和章节，没有原文）。

export function speaker(n: CitedNote): string {
  if (n.speaker_type === "旁白") return "旁白";
  const who = n.speaker_name ?? "某人";
  return n.speaker_type === "对话" ? `${who} 说` : `${who} 心想`;
}

export function Cited({
  sentence,
  notes,
  mark,
  places = {},
}: {
  sentence: CitedSentence;
  notes: Record<string, CitedNote>;
  mark: number; // 角标上显示的序号
  places?: Record<string, string>; // 原文依据：段落号 → 「第几章第几段」（不显示原文）
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLSpanElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const popover = useRef<HTMLSpanElement>(null);
  const popoverId = useId();

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent | KeyboardEvent) => {
      if (
        e instanceof KeyboardEvent
          ? e.key === "Escape"
          : !ref.current?.contains(e.target as Node) && !popover.current?.contains(e.target as Node)
      )
        setOpen(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);

  useLayoutEffect(() => {
    if (!open) return;
    const button = trigger.current;
    const panel = popover.current;
    if (!button || !panel) return;

    const viewport = window.visualViewport;
    const place = () => {
      const anchor = button.getBoundingClientRect();
      const viewLeft = viewport?.offsetLeft ?? 0;
      const viewTop = viewport?.offsetTop ?? 0;
      const viewWidth = viewport?.width ?? document.documentElement.clientWidth;
      const viewHeight = viewport?.height ?? document.documentElement.clientHeight;
      const viewBottom = viewTop + viewHeight;
      if (anchor.bottom <= viewTop || anchor.top >= viewBottom) {
        setOpen(false);
        return;
      }

      const margin = 12;
      const gap = 8;
      const width = Math.max(1, Math.min(420, viewWidth - 2 * margin));
      panel.style.width = `${width}px`;
      panel.style.left = `${Math.max(viewLeft + margin, Math.min(anchor.left, viewLeft + viewWidth - width - margin))}px`;

      const naturalHeight = panel.scrollHeight + (panel.offsetHeight - panel.clientHeight);
      const below = viewBottom - margin - anchor.bottom - gap;
      const above = anchor.top - viewTop - margin - gap;
      const opensAbove = naturalHeight > below && above > below;
      const space = opensAbove ? above : below;
      // 极矮的视口可覆盖角标，避免只剩一条无法阅读的窄缝。
      const fallback = space < 96 && naturalHeight > space;
      const height = Math.max(1, Math.min(naturalHeight, fallback ? viewHeight - 2 * margin : space));
      panel.style.maxHeight = `${height}px`;
      panel.style.top = `${fallback ? viewTop + margin : opensAbove ? anchor.top - gap - height : anchor.bottom + gap}px`;
    };

    place();
    const onScroll = (e: Event) => {
      if (!(e.target instanceof Node) || !panel.contains(e.target)) place();
    };
    window.addEventListener("resize", place);
    window.addEventListener("scroll", onScroll, true);
    viewport?.addEventListener("resize", place);
    viewport?.addEventListener("scroll", place);
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", onScroll, true);
      viewport?.removeEventListener("resize", place);
      viewport?.removeEventListener("scroll", place);
    };
  }, [open]);

  const cited = sentence.note_ids
    .map((id) => notes[String(id)])
    .filter(Boolean);
  const where = (sentence.pids ?? [])
    .map((p) => places[String(p)])
    .filter(Boolean);
  // 只有原文依据时说不清是谁说的，按作者叙述（银色）算
  const hearsay =
    cited.length > 0 &&
    where.length === 0 &&
    cited.every((n) => n.speaker_type !== "旁白");
  // 既没有笔记也没有原文出处：不画角标，免得点开是空的
  if (cited.length === 0 && where.length === 0)
    return <span className="cited-text">{sentence.text} </span>;
  const head = [
    cited.length && `${cited.length} 条笔记`,
    where.length && `${where.length} 处原文`,
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <span ref={ref} className={`cited${open ? " open" : ""}`}>
      <span className="cited-text">{sentence.text}</span>
      <button
        ref={trigger}
        type="button"
        className={hearsay ? "cite-mark hearsay" : "cite-mark"}
        aria-expanded={open}
        aria-controls={open ? popoverId : undefined}
        aria-label={`出处：${head}`}
        onClick={() => setOpen(!open)}
      >
        {mark}
      </button>
      {open && createPortal(
        <span className="cite-pop" role="dialog" id={popoverId} aria-label={`出处：${head}`} ref={popover} tabIndex={0}>
          <span className="cite-pop-head">出处 · {head}</span>
          {hearsay && sentence.why && (
            <span className="cite-why">
              <span className="cite-why-label">人物所说，照事实写</span>
              {sentence.why}
            </span>
          )}
          {cited.map((n) => (
            <span key={n.id} className="cite-note">
              <span className="cite-meta">
                {n.chapter ? `第 ${n.chapter} 章` : "章节不明"}
                <span className={n.speaker_type === "旁白" ? "" : "claim"}>
                  {speaker(n)}
                </span>
                <span className="cite-kind">{n.kind}</span>
              </span>
              <span className="cite-content">{n.content}</span>
            </span>
          ))}
          {where.length > 0 && (
            <span className="cite-note">
              <span className="cite-meta">原文（只标出处，不收录原文）</span>
              <span className="cite-content">{where.join("、")}</span>
            </span>
          )}
        </span>,
        document.body,
      )}{" "}
    </span>
  );
}
