import { api } from './api.js';
import { looksLikeRef } from './model-files.js';

const DEFAULT_FORMAT = { llamacpp: 'gguf', sdcpp: 'any', diffusers: 'diffusers' };
export const TRENDING_TASK = { sdcpp: 'text-to-image', diffusers: 'text-to-image' };
const isRepoId = (value) => /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/.test(value);

/** Own the current search, repo lookup, or refresh for one Hub dialog. */
export function createHubNavigation(target, { ref, picking, onChange, onError, onPickRepo }) {
  const state = {
    view: ref ? 'repo' : 'search', query: '', format: DEFAULT_FORMAT[target.type] ?? 'any', base: null,
    results: null, repo: null, ref, loading: false, expanded: new Set(),
  };
  const engine = picking || target.card ? null : target.name;
  const model = picking ? null : target.card;
  let active = null;
  let closed = false;

  function cancelRequest() {
    active?.abort();
    active = null;
  }

  async function request(load, apply, fail) {
    cancelRequest();
    const owner = new AbortController();
    active = owner;
    let result;
    try {
      result = await load(owner.signal);
    } catch (error) {
      if (active !== owner) return;
      active = null;
      fail?.(error);
      return;
    }
    if (active !== owner) return;
    active = null;
    apply(result);
  }

  function search({ query = state.query, format = state.format, base = state.base } = {}) {
    if (closed) return;
    const trending = !query && !base;
    const params = { q: query, format, sort: trending ? 'trending' : 'downloads', limit: 30 };
    if (trending && TRENDING_TASK[target.type]) params.task = TRENDING_TASK[target.type];
    if (target.agent) {
      Object.assign(params, { format: 'gguf', vision: 'true' });
      if (trending) params.task = 'image-text-to-text';
    }
    if (base) Object.assign(params, { base_model: base, relation: 'quantized' });
    Object.assign(state, { view: 'search', query, format, base, results: null, repo: null, ref: null, loading: true });
    onChange();
    return request((signal) => api.hubSearch(params, signal), showResults, (error) => {
      onError(error);
      showResults([]);
    });
  }

  function showResults(results) {
    Object.assign(state, { results, loading: false });
    onChange();
  }

  function showRepo(repo) {
    Object.assign(state, { repo, loading: false });
    onChange();
  }

  function openRepo(refText, { fallback = false, quiet = false } = {}) {
    if (closed) return;
    Object.assign(state, { view: 'repo', ref: refText, repo: null, loading: true });
    state.expanded.clear();
    onChange();
    return request((signal) => api.hubRepo(refText, engine, model, signal), showRepo, (error) => {
      if (!quiet) onError(error);
      if (fallback) {
        void search({ query: refText, base: null });
      } else {
        Object.assign(state, { view: 'search', ref: null, loading: false });
        onChange();
      }
    });
  }

  function submit(text) {
    if (closed) return;
    const value = text.trim();
    const hasRef = looksLikeRef(value);
    if (!hasRef && !isRepoId(value)) return search({ query: value, base: null });
    if (target.agent) return onPickRepo(value);
    return openRepo(value, { fallback: true, quiet: !hasRef });
  }

  function back() {
    if (closed) return;
    cancelRequest();
    if (state.results === null) return search();
    Object.assign(state, { view: 'search', ref: null, repo: null, loading: false });
    onChange();
  }

  function refreshRepo() {
    if (closed || state.view !== 'repo' || !state.repo) return;
    const { ref } = state;
    return request((signal) => api.hubRepo(ref, engine, model, signal), showRepo);
  }

  function close() {
    closed = true;
    cancelRequest();
  }

  return {
    state, submit, back, openRepo, refreshRepo, close,
    start: () => (ref ? openRepo(ref) : search()),
    setFormat: (format) => search({ format, base: null }),
    clearBase: () => search({ base: null }),
    quantized: (base) => search({ base, query: '', format: target.type === 'llamacpp' ? 'gguf' : 'any' }),
  };
}
