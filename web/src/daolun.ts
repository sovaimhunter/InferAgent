import type { DaoNode, Daolun } from "./api";

export type Tree = {
  byName: Map<string, DaoNode>;
  children: Map<string, DaoNode[]>;
  path: (name: string) => DaoNode[];
};

export function buildTree(d: Daolun): Tree {
  const byName = new Map(d.nodes.map((n) => [n.name, n]));
  const children = new Map<string, DaoNode[]>();
  for (const n of d.nodes) {
    if (!n.parent) continue;
    children.set(n.parent, [...(children.get(n.parent) ?? []), n]);
  }
  const path = (name: string) => {
    const out: DaoNode[] = [];
    const seen = new Set<string>([name]);
    let up = byName.get(name)?.parent;
    while (up && !seen.has(up)) {
      seen.add(up);
      const node = byName.get(up);
      if (!node) break;
      out.unshift(node);
      up = node.parent;
    }
    return out;
  };
  return { byName, children, path };
}

// 道论页上一个节点的锚点
export const daoHref = (n: Pick<DaoNode, "name" | "type">) =>
  `/daolun?tab=${n.type === "德" ? "de" : "daotong"}#${encodeURIComponent(n.name)}`;

// 存疑的话里「（#12）」这样的笔记号拆出来，好画成角标
export function splitDoubt(text: string): { text: string; ids: number[] }[] {
  const parts: { text: string; ids: number[] }[] = [];
  let last = 0;
  for (const m of text.matchAll(/（?#(\d+)）?/g)) {
    parts.push({ text: text.slice(last, m.index), ids: [Number(m[1])] });
    last = (m.index ?? 0) + m[0].length;
  }
  if (last < text.length) parts.push({ text: text.slice(last), ids: [] });
  return parts;
}
