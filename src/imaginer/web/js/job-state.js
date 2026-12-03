const isTerminal = (job) => ['succeeded', 'failed', 'cancelled'].includes(job?.status);

export function createJobState({ requestCancel, onCancelChange }) {
  const items = new Map();
  const cancelling = new Set();

  function apply(job, observed = items.get(job.id) ?? null) {
    const current = items.get(job.id) ?? null;
    if (isTerminal(current) && current.status !== job.status) return false;
    if (current?.status === 'running' && job.status === 'queued') return false;
    // A reply can settle an active job, but older snapshots must not rewind live progress.
    if (current !== observed && (!isTerminal(job) || isTerminal(current))) return false;
    items.set(job.id, job);
    return true;
  }

  function applySnapshot(jobs, observed) {
    for (const job of jobs) {
      // Use null for a job absent when the request started, distinct from the live update default.
      apply(job, observed.get(job.id) ?? null);
    }
  }

  async function cancel(id) {
    const observed = items.get(id);
    if (!observed || isTerminal(observed) || cancelling.has(id)) return;
    cancelling.add(id);
    onCancelChange();
    let updated = false;
    try {
      const job = await requestCancel(id);
      updated = apply(job, observed);
    } catch (error) {
      if (items.get(id)?.status !== 'cancelled') throw error;
    } finally {
      cancelling.delete(id);
      onCancelChange(updated);
    }
  }

  return {
    items, apply, applySnapshot, cancel,
    observe: () => new Map(items),
    isCancelling: (id) => cancelling.has(id),
  };
}
