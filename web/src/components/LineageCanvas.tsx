import { useCallback, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";

type Point = { x: number; y: number };
type View = Point & { scale: number };
type ViewMode = "fit" | "person" | "manual";
type SavedView = { view: View; person: string; mode: ViewMode };

const MAX_SCALE = 2;
const STEP = 1.25;
const PADDING = 20;

function readView(key: string): SavedView | null {
  try {
    const saved = JSON.parse(sessionStorage.getItem(key) ?? "null") as SavedView | null;
    if (!saved || !saved.view || typeof saved.person !== "string") return null;
    const { x, y, scale } = saved.view;
    if (![x, y, scale].every(Number.isFinite) || scale <= 0 || scale > MAX_SCALE) return null;
    return ["fit", "person", "manual"].includes(saved.mode) ? saved : null;
  } catch {
    return null;
  }
}

export function LineageCanvas({ children, names, initialPerson, storageKey }: {
  children: ReactNode;
  names: string[];
  initialPerson: string | null;
  storageKey: string;
}) {
  const [restored] = useState(() => readView(storageKey));
  const viewport = useRef<HTMLDivElement>(null);
  const tree = useRef<HTMLDivElement>(null);
  const minScale = useRef(1);
  const mode = useRef<ViewMode>(restored?.mode ?? (initialPerson ? "person" : "fit"));
  const pointers = useRef(new Map<number, Point>());
  const gesture = useRef<{ center: Point; distance: number } | null>(null);
  const highlight = useRef<Animation | null>(null);
  const dragged = useRef(false);
  const [view, setView] = useState<View>(restored?.view ?? { x: 0, y: 0, scale: 1 });
  const [person, setPerson] = useState(restored?.person ?? initialPerson ?? "");
  const latestView = useRef<SavedView>({ view, person, mode: mode.current });

  useLayoutEffect(() => {
    latestView.current = { view, person, mode: mode.current };
  }, [view, person]);

  useEffect(() => {
    const save = () => {
      try {
        sessionStorage.setItem(storageKey, JSON.stringify(latestView.current));
      } catch {
        // 浏览器禁用会话存储时，谱图仍可正常使用。
      }
    };
    window.addEventListener("pagehide", save);
    return () => {
      window.removeEventListener("pagehide", save);
      save();
    };
  }, [storageKey]);

  const fit = useCallback(() => {
    const box = viewport.current;
    const content = tree.current;
    if (!box || !content || !content.offsetWidth || !content.offsetHeight) return;
    const { clientWidth: width, clientHeight: height } = box;
    const scale = Math.min(1, (width - 2 * PADDING) / content.offsetWidth, (height - 2 * PADDING) / content.offsetHeight);
    minScale.current = Math.max(0.01, scale);
    if (mode.current === "fit") {
      setView({ x: (width - content.offsetWidth * scale) / 2, y: PADDING, scale });
    }
  }, []);

  const locate = useCallback((name: string, flash = false) => {
    const box = viewport.current;
    const content = tree.current;
    const target = document.getElementById(`世系-${name}`);
    const card = target?.querySelector<HTMLElement>(".lin-couple > .lin-card");
    if (!box || !content || !card || !content.contains(card)) return false;
    const bounds = content.getBoundingClientRect();
    const node = card.getBoundingClientRect();
    const scale = bounds.width / content.offsetWidth;
    mode.current = "person";
    setPerson(name);
    setView({
      x: box.clientWidth / 2 - (node.left - bounds.left + node.width / 2) / scale,
      y: box.clientHeight / 2 - (node.top - bounds.top + node.height / 2) / scale,
      scale: 1,
    });
    if (flash) {
      highlight.current?.cancel();
      const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
      const ink = getComputedStyle(card).getPropertyValue("--lin-ink").trim() || "#e1ddd8";
      highlight.current = card.animate({
        outlineColor: [ink, ink, "transparent"],
        outlineStyle: ["solid", "solid", "solid"],
        outlineWidth: ["2px", "2px", "2px"],
        outlineOffset: ["3px", "3px", "3px"],
        offset: [0, 0.3, 1],
      }, { duration: 1800, easing: reducedMotion ? "steps(1, end)" : "ease-out" });
    }
    return true;
  }, []);

  useLayoutEffect(() => {
    const box = viewport.current;
    const content = tree.current;
    if (!box || !content) return;
    const update = () => {
      if (mode.current === "person" && !locate(person)) mode.current = "fit";
      fit();
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(box);
    observer.observe(content);
    return () => observer.disconnect();
  }, [fit, locate, person]);

  useEffect(() => {
    if (!restored && initialPerson) locate(initialPerson, true);
    return () => highlight.current?.cancel();
  }, [initialPerson, locate, restored]);

  function reset() {
    highlight.current?.cancel();
    mode.current = "fit";
    setPerson("");
    fit();
  }

  const adjust = useCallback((factor: number, from: Point, to = from) => {
    mode.current = "manual";
    setView((current) => {
      const scale = Math.max(minScale.current, Math.min(MAX_SCALE, current.scale * factor));
      const ratio = scale / current.scale;
      return { x: to.x - (from.x - current.x) * ratio, y: to.y - (from.y - current.y) * ratio, scale };
    });
  }, []);

  function zoom(factor: number) {
    const box = viewport.current;
    if (box) adjust(factor, { x: box.clientWidth / 2, y: box.clientHeight / 2 });
  }

  useEffect(() => {
    const box = viewport.current;
    if (!box) return;
    const wheel = (e: WheelEvent) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      const bounds = box.getBoundingClientRect();
      adjust(Math.exp(-e.deltaY * 0.008), { x: e.clientX - bounds.left, y: e.clientY - bounds.top });
    };
    box.addEventListener("wheel", wheel, { passive: false });
    return () => box.removeEventListener("wheel", wheel);
  }, [adjust]);

  function readGesture() {
    const [a, b] = pointers.current.values();
    if (!b) return { center: a, distance: 0 };
    return {
      center: { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 },
      distance: Math.hypot(a.x - b.x, a.y - b.y),
    };
  }

  function pointerDown(e: PointerEvent<HTMLDivElement>) {
    if (e.button !== 0 || pointers.current.size >= 2) return;
    if (pointers.current.size === 0) dragged.current = false;
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    gesture.current = readGesture();
  }

  function pointerMove(e: PointerEvent<HTMLDivElement>) {
    const last = gesture.current;
    if (!last || !pointers.current.has(e.pointerId)) return;
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const next = readGesture();
    const dx = next.center.x - last.center.x;
    const dy = next.center.y - last.center.y;
    if (!dragged.current && !next.distance && Math.hypot(dx, dy) < 5) return;
    dragged.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    gesture.current = next;
    const bounds = e.currentTarget.getBoundingClientRect();
    adjust(last.distance && next.distance ? next.distance / last.distance : 1,
      { x: last.center.x - bounds.left, y: last.center.y - bounds.top },
      { x: next.center.x - bounds.left, y: next.center.y - bounds.top });
  }

  function pointerEnd(e: PointerEvent<HTMLDivElement>) {
    if (!pointers.current.delete(e.pointerId)) return;
    gesture.current = pointers.current.size ? readGesture() : null;
  }

  function keyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.altKey || e.ctrlKey || e.metaKey) return;
    const direction: Record<string, Point> = {
      ArrowLeft: { x: 80, y: 0 },
      ArrowRight: { x: -80, y: 0 },
      ArrowUp: { x: 0, y: 80 },
      ArrowDown: { x: 0, y: -80 },
    };
    if (e.key === "+" || e.key === "=") zoom(STEP);
    else if (e.key === "-") zoom(1 / STEP);
    else if (e.key.toLowerCase() === "f") reset();
    else if (direction[e.key]) adjust(1, { x: 0, y: 0 }, direction[e.key]);
    else return;
    e.preventDefault();
  }

  return (
    <section className="lin-diagram" aria-label="人物世系全图">
      <div className="lin-toolbar">
        <label>
          <span className="lin-visually-hidden">定位人物</span>
          <select value={person} onChange={(e) => e.target.value ? locate(e.target.value, true) : reset()}>
            <option value="">定位人物</option>
            {names.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        <div className="lin-zoom" role="group" aria-label="谱图缩放">
          <button type="button" onClick={() => zoom(1 / STEP)} aria-label="缩小" disabled={view.scale <= minScale.current}>−</button>
          <output aria-label="缩放比例">{Math.round(view.scale * 100)}%</output>
          <button type="button" onClick={() => zoom(STEP)} aria-label="放大" disabled={view.scale >= MAX_SCALE}>+</button>
          <button type="button" onClick={reset}>查看全谱</button>
        </div>
      </div>
      <div
        className="lin-viewport"
        ref={viewport}
        role="region"
        aria-label="世系图画布，可拖动"
        tabIndex={0}
        onKeyDown={keyDown}
        onPointerDown={pointerDown}
        onPointerMove={pointerMove}
        onPointerUp={pointerEnd}
        onPointerCancel={pointerEnd}
        onLostPointerCapture={(e) => { if (e.target === e.currentTarget) pointerEnd(e); }}
        onPointerLeave={(e) => { if (!e.currentTarget.hasPointerCapture(e.pointerId)) pointerEnd(e); }}
        onDragStart={(e) => e.preventDefault()}
        onFocus={(e) => {
          const target = e.target.closest<HTMLElement>(".lin-household");
          if (!target || !e.target.matches(":focus-visible")) return;
          const box = e.currentTarget.getBoundingClientRect();
          const card = e.target.getBoundingClientRect();
          if (view.scale < 0.75 || card.left < box.left || card.right > box.right ||
              card.top < box.top || card.bottom > box.bottom) {
            locate(target.id.slice("世系-".length));
          }
        }}
        onClickCapture={(e) => { if (dragged.current && e.detail > 0) { e.preventDefault(); e.stopPropagation(); } }}
      >
        <div className="lin-plane" ref={tree} style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }}>
          {children}
        </div>
      </div>
    </section>
  );
}
