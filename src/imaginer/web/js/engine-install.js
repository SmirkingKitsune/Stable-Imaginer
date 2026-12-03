import { api, readEvents } from './api.js';

const versionOf = (tag) => tag.trim() || 'latest';
const TAG_DELAY_MS = 250;

/** Owns the preview and install job for one open installer. */
export function createEngineInstall(engine, { force, onChange, onError, onTerminal, onRefresh }) {
  let options = { method: 'auto', accelerator: '', version: 'latest', force };
  let hardware = null;
  let readyPlan = null;
  let planRequest = null;
  let planTimer;
  let planFailed = false;
  let starting = false;
  let job = engine.install?.state === 'running' ? engine.install : null;
  let cancelling = false;
  let events = null;
  let closed = false;

  function canInstall() {
    return !closed && !starting && !job && Boolean(readyPlan?.preview.attempts?.length);
  }

  function stopPlanning() {
    clearTimeout(planTimer);
    planRequest?.abort();
    planRequest = null;
  }

  async function requestPlan(owner, snapshot) {
    try {
      const preview = await api.installPlan(engine.name, snapshot, owner.signal);
      if (planRequest !== owner) return;
      hardware = preview.hardware;
      // The planner uses this detected accelerator when the request leaves it empty.
      const accelerator = snapshot.accelerator || hardware?.accelerator || '';
      options = { ...options, accelerator };
      readyPlan = { preview, options: { ...snapshot, accelerator } };
    } catch (error) {
      if (planRequest !== owner) return;
      planFailed = true;
      onError(error);
    } finally {
      if (planRequest === owner) {
        planRequest = null;
        onChange();
      }
    }
  }

  function plan(delay = 0) {
    stopPlanning();
    readyPlan = null;
    planFailed = false;
    const owner = new AbortController();
    planRequest = owner;
    const snapshot = { ...options, version: versionOf(options.version) };
    onChange();
    if (delay) planTimer = setTimeout(() => requestPlan(owner, snapshot), delay);
    else void requestPlan(owner, snapshot);
  }

  function setOption(key, value) {
    if (closed || starting || job) return;
    const previous = options[key];
    options = { ...options, [key]: value };
    if (key === 'version') {
      if (versionOf(previous) !== versionOf(value) || planFailed) plan(TAG_DELAY_MS);
    } else if (previous !== value || planFailed) plan();
  }

  function updateJob(next) {
    job = next;
    onChange();
    if (job.state === 'running') return;
    events?.abort();
    onTerminal(job);
  }

  async function followJob() {
    const owner = new AbortController();
    events = owner;
    try {
      const response = await api.engineEvents(engine.name, owner.signal);
      await readEvents(response, (type, _id, data) => {
        if (type === 'install' && !owner.signal.aborted) updateJob(data);
      });
    } catch {
      // The dialog or stream closed.
    }
  }

  async function start() {
    if (!canInstall()) return;
    const snapshot = readyPlan.options;
    starting = true;
    onChange();
    try {
      const updated = await api.install(engine.name, snapshot);
      if (closed) {
        onRefresh();
        return;
      }
      updateJob(updated.install);
      if (job.state === 'running') void followJob();
    } catch (error) {
      onError(error);
    } finally {
      starting = false;
      if (!closed && !job) onChange();
    }
  }

  async function cancel() {
    if (closed || cancelling || job?.state !== 'running') return;
    cancelling = true;
    onChange();
    try {
      const updated = await api.cancelInstall(engine.name);
      if (!closed && job.state === 'running' && updated.install) updateJob(updated.install);
    } catch (error) {
      if (!closed) onError(error);
    } finally {
      cancelling = false;
      if (!closed) onChange();
    }
  }

  return {
    get state() {
      return { options, hardware, preview: readyPlan?.preview, planFailed, starting, canInstall: canInstall(), job, cancelling };
    },
    open() {
      if (job) {
        onChange();
        void followJob();
      } else plan();
    },
    setOption,
    start,
    cancel,
    close() {
      if (closed) return;
      closed = true;
      stopPlanning();
      events?.abort();
      onRefresh();
    },
  };
}
