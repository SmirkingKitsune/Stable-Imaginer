import { api } from './api.js';

// One queue for this instance's settings, including when the Links screen is reopened.
const pending = [];
const listeners = new Set();
let saved = null;
let revision = 0;
let saving = false;
let needsOverview = false;

const settingsOf = ({ share, gallery }) => ({
  share: Object.fromEntries(Object.entries(share).map(([name, { remote_start }]) => [name, { remote_start }])),
  gallery,
});

function notify(error) {
  for (const listener of listeners) listener(error);
}

async function drain() {
  if (saving || needsOverview || !saved) return;
  saving = true;
  try {
    while (pending.length && !needsOverview) {
      const patch = pending[0](saved);
      let error;
      if (patch) {
        try {
          saved = settingsOf(await api.linkSettings(patch));
        } catch (err) {
          error = err;
          // Reconcile before issuing another full share map after an uncertain result.
          needsOverview = true;
        }
        revision += 1;
      }
      pending.shift();
      notify(error);
    }
  } finally {
    saving = false;
  }
}

function enqueue(change) {
  pending.push(change);
  notify();
  void drain();
}

export const linkSharing = {
  get revision() { return revision; },
  get pending() { return pending.length > 0; },
  get needsOverview() { return needsOverview; },
  get settings() {
    return pending.reduce((settings, change) => ({ ...settings, ...change(settings) }), saved);
  },
  applyOverview(overview, readRevision) {
    if (readRevision !== revision) return;
    saved = settingsOf(overview);
    needsOverview = false;
    void drain();
  },
  setShared(name, enabled) {
    enqueue(({ share }) => {
      if (enabled) return { share: { ...share, [name]: { remote_start: false } } };
      const next = { ...share };
      delete next[name];
      return { share: next };
    });
  },
  setRemoteStart(name, enabled) {
    enqueue(({ share }) => (Object.hasOwn(share, name)
      ? { share: { ...share, [name]: { remote_start: enabled } } }
      : null));
  },
  setGallery(gallery) {
    enqueue((settings) => (settings.gallery === gallery ? null : { gallery }));
  },
  subscribe(listener) {
    listeners.add(listener);
    return () => listeners.delete(listener);
  },
};
