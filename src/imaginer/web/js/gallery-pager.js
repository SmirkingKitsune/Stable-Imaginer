function createView(archived) {
  return {
    state: { archived, items: [], sources: [], done: false, loading: false, loaded: false, error: null },
    controller: new AbortController(), cursor: null, seenCursors: new Set(), pending: null, failed: null,
  };
}

/** Keep the current cursor chain separate from a refresh of the first page. */
export function createGalleryPager({ fetchPage, includeItem, onChange, onPage, onError }) {
  let view = createView(false);

  function setArchived(archived) {
    if (view.state.archived === archived) return;
    view.controller.abort();
    view = createView(archived);
    onChange();
  }

  async function fetchPages(owner, { cursor, refresh }) {
    const { state, controller: { signal } } = owner;
    try {
      do {
        const page = await fetchPage({ cursor, archived: state.archived, signal });
        if (signal.aborted) return;
        const next = page.next_cursor;
        if (!refresh && next && owner.seenCursors.has(next)) throw new Error('The gallery cursor did not advance.');

        const available = page.items.filter(includeItem);
        const items = available.filter((item) => Boolean(item.archived_at) === state.archived);
        if (!state.loaded || refresh) state.sources = page.sources;
        state.loaded = true;
        if (refresh) {
          const seen = new Set(items.map((item) => item.id));
          state.items = [...items, ...state.items.filter((item) => !seen.has(item.id))];
          onPage(available, items);
          return;
        }

        const seen = new Set(state.items.map((item) => item.id));
        const before = state.items.length;
        for (const item of items) {
          if (seen.has(item.id)) continue;
          seen.add(item.id);
          state.items.push(item);
        }
        owner.cursor = next;
        state.done = !next;
        if (next) owner.seenCursors.add(next);
        onPage(available, items);
        if (state.items.length > before) return;
        // A page in the archive can contain only active conversations.
        cursor = next;
      } while (cursor);
    } catch (error) {
      if (signal.aborted) return;
      owner.failed = { cursor, refresh };
      state.error = error.message || 'Could not load conversations.';
      onError(error);
    }
  }

  function load({ fresh = false, retry = false } = {}) {
    const owner = view;
    const { state } = owner;
    if (owner.pending) return owner.pending;
    if (retry && !owner.failed) return Promise.resolve();
    if (!fresh && !retry && (state.done || owner.failed)) return Promise.resolve();

    const target = owner.failed ?? { cursor: fresh ? null : owner.cursor, refresh: fresh && state.loaded };
    owner.failed = null;
    state.error = null;
    state.loading = true;
    owner.pending = fetchPages(owner, target).finally(() => {
      owner.pending = null;
      state.loading = false;
      if (owner === view) onChange();
    });
    onChange();
    return owner.pending;
  }

  return { get state() { return view.state; }, setArchived, load };
}
