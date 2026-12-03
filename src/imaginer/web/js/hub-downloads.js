import { api, readEvents } from './api.js';

const jobs = new Map();
const listeners = new Set();
let monitor = null;
let loaded = false;
let orderedJobs = null;
const MIN_RETRY_MS = 750;
const MAX_RETRY_MS = 8000;

export const isActiveDownload = (job) => job?.state === 'queued' || job?.state === 'running';
export const downloadAssignedTo = (job, prefix) => job?.assign.some((target) => target.startsWith(prefix));
export const downloadFailure = (job) => job?.state === 'failed' && (job.error ? `Download failed. ${job.error}` : 'Download failed.');
export const isDownloadProgress = ({ job, previous }) => isActiveDownload(job) && job.state === previous?.state
  && job.assign.length === previous.assign.length && job.assign.every((target, index) => target === previous.assign[index]);
export const downloadJobs = () => orderedJobs ??= [...jobs.values()].sort((a, b) => (b.started_at ?? '').localeCompare(a.started_at ?? ''));

/** Subscribers read the same job list and receive the changes that produced it. */
export function watchDownloads(listener) {
  listeners.add(listener);
  if (!monitor) {
    monitor = new AbortController();
    void follow(monitor.signal);
  }
  return () => {
    listeners.delete(listener);
    if (listeners.size) return;
    monitor?.abort();
    monitor = null;
  };
}

export async function startHubDownload(body) {
  const before = new Map(jobs);
  const job = await api.hubDownload(body);
  return recordResponse(job, before.get(job.id));
}

export async function cancelHubDownload(id) {
  const before = jobs.get(id);
  return recordResponse(await api.cancelHubDownload(id), before);
}

function recordResponse(job, before) {
  const changes = [];
  record(job, changes, { preferCurrent: jobs.get(job.id) !== before });
  publish(changes);
  return jobs.get(job.id);
}

function record(job, changes, { preferCurrent = false } = {}) {
  const previous = jobs.get(job.id);
  // A delayed list, POST response or initial stream frame cannot put a finished job
  // back in progress. A retry always gets a new job ID.
  const older = previous && isActiveDownload(job) && (!isActiveDownload(previous)
    || (previous.state === 'running' && job.state === 'queued') || (preferCurrent && previous.state === job.state));
  if (previous) {
    // Coalesced downloads can acquire another assignment while the file is in flight.
    const assign = [...new Set([...previous.assign, ...job.assign])];
    job = { ...(older ? previous : job), assign };
    if (JSON.stringify(previous) === JSON.stringify(job)) return;
  }
  jobs.set(job.id, job);
  changes.push({ job, previous });
}

function publish(changes, { initial = false } = {}) {
  if (!changes.length) return;
  orderedJobs = null;
  for (const listener of [...listeners]) listener(changes, { initial });
}

async function reconcile(signal) {
  const before = new Map(jobs);
  const snapshot = await api.hubDownloads(signal);
  if (signal.aborted) return;
  const changes = [];
  const ids = new Set();
  for (const job of snapshot) {
    ids.add(job.id);
    record(job, changes, { preferCurrent: jobs.get(job.id) !== before.get(job.id) });
  }
  // A server restart or history pruning can remove a job. Leave alone any job that
  // was first observed or changed after this snapshot was requested.
  for (const [id, previous] of before) {
    if (ids.has(id) || jobs.get(id) !== previous) continue;
    jobs.delete(id);
    changes.push({ job: null, previous });
  }
  const initial = !loaded;
  loaded = true;
  publish(changes, { initial });
}

async function follow(signal) {
  let delay = MIN_RETRY_MS;
  while (!signal.aborted) {
    const connection = new AbortController();
    const attempt = AbortSignal.any([signal, connection.signal]);
    const started = Date.now();
    try {
      const response = await api.hubEvents(attempt).catch(() => null);
      if (attempt.aborted) return;
      if (response) {
        // Open the stream first so a job finishing during the list request is observed.
        // The list supplies terminal jobs that the stream's initial active jobs omit.
        const stream = readEvents(response, (type, _id, job) => {
          if (attempt.aborted || type !== 'download') return;
          const changes = [];
          record(job, changes);
          publish(changes);
        });
        await Promise.race([stream, reconcile(attempt).then(() => stream)]);
      } else {
        // Keep cards current if the stream is temporarily unavailable.
        await reconcile(attempt);
      }
    } catch {
      // Reopen the stream and take a fresh snapshot on the next attempt.
    } finally {
      connection.abort();
    }
    if (signal.aborted) return;
    if (Date.now() - started >= MAX_RETRY_MS) delay = MIN_RETRY_MS;
    await pause(delay, signal);
    delay = Math.min(delay * 2, MAX_RETRY_MS);
  }
}

function pause(ms, signal) {
  return new Promise((resolve) => {
    function done() {
      clearTimeout(timer);
      signal.removeEventListener('abort', done);
      resolve();
    }
    const timer = setTimeout(done, ms);
    signal.addEventListener('abort', done, { once: true });
  });
}
