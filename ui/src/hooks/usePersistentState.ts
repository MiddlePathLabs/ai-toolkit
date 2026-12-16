'use client';
// useState that survives a remount, so closing and reopening a panel does not
// throw away the toggles you just set. Job-scoped keys keep jobs apart; any
// unreadable or unavailable storage silently falls back to the default.
import { useCallback, useEffect, useRef, useState } from 'react';

const PREFIX = 'aitk:ui:';

function read<T>(key: string): T | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = window.localStorage.getItem(PREFIX + key);
    return raw === null ? null : (JSON.parse(raw) as T);
  } catch {
    return null;
  }
}

export default function usePersistentState<T>(key: string, initial: T): [T, (next: T) => void] {
  const [value, setValue] = useState<T>(initial);
  // set() before hydration means the caller already chose a value — the stored
  // one must not overwrite it when the mount effect reads localStorage
  const dirty = useRef(false);

  // read after mount so server and first client render agree
  useEffect(() => {
    const stored = read<T>(key);
    if (stored !== null && !dirty.current) setValue(stored);
  }, [key]);

  const set = useCallback(
    (next: T) => {
      dirty.current = true;
      setValue(next);
      if (typeof window === 'undefined') return;
      try {
        window.localStorage.setItem(PREFIX + key, JSON.stringify(next));
      } catch {
        // quota/private mode: the toggle still works for this session
      }
    },
    [key],
  );

  return [value, set];
}
