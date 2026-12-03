import { api } from './api.js';

export const keyOf = (item) => `${item.origin.link_id ?? 'local'}:${item.id}`;

/** One cursor chain for a fixed set of artifact library filters. */
export function createArtifactPager(params) {
  const filters = { ...params, source: [...(params.source ?? [])] };
  const controller = new AbortController();
  const { signal } = controller;
  const state = { items: [], sources: [], done: false, loading: false, error: null };
  const seenItems = new Set();
  const seenCursors = new Set();
  let cursor = null;

  async function more({ retry = false } = {}) {
    if (signal.aborted || state.done || state.loading || (state.error && !retry)) return false;
    state.loading = true;
    state.error = null;
    try {
      // A linked page can contain only duplicates. Keep going while the server advances.
      while (!state.done) {
        const page = await api.library({ ...filters, cursor, signal });
        if (signal.aborted) return false;
        const next = page.next_cursor;
        if (next && seenCursors.has(next)) throw new Error('The artifact library cursor did not advance.');

        state.sources = page.sources;
        const before = state.items.length;
        for (const item of page.items) {
          const key = keyOf(item);
          if (seenItems.has(key)) continue;
          seenItems.add(key);
          state.items.push(item);
        }
        cursor = next;
        state.done = !next;
        if (next) seenCursors.add(next);
        if (state.items.length > before) return true;
      }
    } catch (error) {
      // Leave the cursor on the failed request so Retry can continue the same list.
      if (!signal.aborted) state.error = error.message || 'Could not read the artifact library.';
    } finally {
      state.loading = false;
    }
    return false;
  }

  return { state, more, cancel: () => controller.abort() };
}
