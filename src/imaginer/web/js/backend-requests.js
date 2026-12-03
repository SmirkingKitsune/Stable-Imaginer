import { api } from './api.js';

/** Route changes and newer reads invalidate older backend requests. */
export function createBackendRequests({ onList, onError }) {
  let selection = { base: null };
  let request = null;

  function select(base) {
    if (selection.base === base) return false;
    selection = { base };
    const previous = request;
    request = null;
    previous?.controller.abort();
    return true;
  }

  async function read(owner) {
    const { selection, controller } = owner;
    const base = selection.base ?? '';
    try {
      const list = await api.backends(base, controller.signal);
      if (request !== owner) return null;
      onList(list, base);
      return { selection, reachable: true, loaded: true };
    } catch (error) {
      if (request !== owner) return null;
      return { selection, reachable: onError(error, base), loaded: false };
    } finally {
      if (request === owner) request = null;
    }
  }

  function load() {
    const previous = request;
    const owner = { selection, controller: new AbortController() };
    request = owner;
    previous?.controller.abort();
    // A reconnect probe can follow the next request even if the old response is still arriving.
    const canceled = new Promise((resolve) => {
      owner.controller.signal.addEventListener('abort', () => resolve(null), { once: true });
    });
    owner.promise = Promise.race([read(owner), canceled]);
    return owner.promise;
  }

  async function probe() {
    let result;
    do {
      result = await (request?.promise ?? load());
    } while (result?.selection !== selection);
    return result;
  }

  return {
    get selection() { return selection; },
    get base() { return selection.base ?? ''; },
    select, load, probe,
  };
}
