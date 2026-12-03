/** Own the before selection and controls for the current comparison. */
export function createComparison({ loadSource, onSource }) {
  let state = null;

  async function resolveSource(comparison) {
    const before = await loadSource(comparison.after);
    // The same image can be opened again in a new comparison while this lookup runs.
    if (state !== comparison || comparison.before) return;
    comparison.before = before;
    comparison.loading = false;
    onSource();
  }

  function start(after) {
    const comparison = {
      after, before: null, loading: after.source === 'edited', mode: state?.mode ?? 'slider', split: 50,
    };
    state = comparison;
    if (comparison.loading) void resolveSource(comparison);
  }

  function clear() {
    state = null;
  }

  return {
    get state() { return state; },
    toggle(after) {
      if (state) clear();
      else start(after);
    },
    follow(after) {
      if (!state) return;
      if (after.source === 'edited') start(after);
      else clear();
    },
    pickBefore(artifact) {
      if (!state || state.before || state.after.id === artifact.id) return false;
      state.before = artifact;
      state.loading = false;
      return true;
    },
    setMode(mode) {
      if (state) state.mode = mode;
    },
    setSplit(split) {
      if (!state?.before) return;
      state.split = Math.max(2, Math.min(98, split));
    },
    clear,
  };
}
