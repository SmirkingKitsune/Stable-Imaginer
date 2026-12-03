import { api } from './api.js';

const DEBOUNCE_MS = 250;
const FIELDS = { all: 'title,prompt,label,reply', titles: 'title', prompts: 'prompt' };

function newSearch(q, filter, archived) {
  return { q, filter, archived, items: [], scanned: 0, total: 0, done: !q, error: null };
}

/** Own the current query and its cursor chain, including the wait before the first request. */
export function createGallerySearch({ archived, includeItem, onChange, onPage, onError, onComplete }) {
  let state = newSearch('', 'all', archived);
  let timer = null;
  let controller = null;

  async function load(search, signal) {
    const { q, filter, archived } = search;
    let cursor = null;
    do {
      let page;
      try {
        page = await api.search({ q, fields: FIELDS[filter], archived, cursor, signal });
      } catch (error) {
        if (signal.aborted) return;
        search.done = true;
        search.error = error.message;
        onError(error);
        onChange();
        return;
      }
      if (signal.aborted) return;
      const items = page.items.filter(includeItem);
      search.items.push(...items);
      search.scanned += page.scanned;
      search.total = page.total;
      cursor = page.next_cursor;
      search.done = !cursor;
      onPage(items);
      onChange();
    } while (cursor);
    onComplete(search.items.length);
  }

  function start() {
    controller = new AbortController();
    void load(state, controller.signal);
  }

  function flush() {
    if (timer === null) return false;
    clearTimeout(timer);
    timer = null;
    start();
    return true;
  }

  function cancel() {
    clearTimeout(timer);
    timer = null;
    controller?.abort();
    controller = null;
  }

  function restart({ q = state.q, filter = state.filter, archived = state.archived, debounce = false }) {
    cancel();
    state = newSearch(q, filter, archived);
    if (q && debounce) timer = setTimeout(flush, DEBOUNCE_MS);
    onChange();
    if (q && !debounce) start();
  }

  return {
    get state() { return state; },
    pruneItems() { state.items = state.items.filter(includeItem); },
    setQuery(value) {
      const q = value.trim();
      if (q !== state.q) restart({ q, debounce: true });
    },
    setFilter: (filter) => restart({ filter }),
    toggleArchived: () => restart({ archived: !state.archived }),
    flush,
    cancel,
  };
}
