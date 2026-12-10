import { useEffect, useState } from "react";
import { get } from "./api";

const FRESH_MS = 120_000;
const MAX_ENTRIES = 64;
const entries = new Map<string, { data: unknown; loadedAt: number }>();
const inFlight = new Map<string, Promise<unknown>>();

function load<T>(path: string): Promise<T> {
  const entry = entries.get(path);
  if (entry && Date.now() - entry.loadedAt < FRESH_MS) {
    return Promise.resolve(entry.data as T);
  }
  const pending = inFlight.get(path);
  if (pending) return pending as Promise<T>;

  const request = get<T>(path)
    .then((data) => {
      entries.delete(path);
      entries.set(path, { data, loadedAt: Date.now() });
      const oldest = entries.keys().next().value;
      if (entries.size > MAX_ENTRIES && oldest !== undefined) entries.delete(oldest);
      return data;
    })
    .finally(() => inFlight.delete(path));
  inFlight.set(path, request);
  return request;
}

export function prefetchCatalog(path: string) {
  void load(path).catch(() => {});
}

export function useCatalog<T>(path: string, shared = true) {
  const [result, setResult] = useState<{
    path: string;
    data?: T;
    error?: string;
  }>();
  const current = result?.path === path ? result : undefined;
  const cached = shared ? (entries.get(path)?.data as T | undefined) : undefined;

  useEffect(() => {
    let active = true;
    const request = shared ? load<T>(path) : get<T>(path, {}, "no-store");
    request
      .then((data) => {
        if (active) setResult({ path, data });
      })
      .catch((error: Error) => {
        if (active) setResult({ path, error: error.message });
      });
    return () => {
      active = false;
    };
  }, [path, shared]);

  const data = cached ?? current?.data;
  return { data, error: data === undefined ? current?.error : undefined };
}
