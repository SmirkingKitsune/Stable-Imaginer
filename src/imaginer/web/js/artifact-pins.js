import { api } from './api.js';
import { keyOf } from './artifact-pager.js';
import { createCardEditor } from './card-editor.js';

// Pinning is by content, even when the library replaces a linked image with its local copy.
export const pinKey = (item) => item.sha256 ? `sha256:${item.sha256}` : keyOf(item);

const pending = new Map();
const listeners = new Set();
const editors = new Map();

export const pinPending = (key) => pending.has(key);

export function watchPinSaves(listener) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function notify(key, result = null) {
  for (const listener of listeners) listener(key, result);
}

export function pinEditorFor(id) {
  if (!editors.has(id)) editors.set(id, createCardEditor());
  return editors.get(id);
}

export const publishPinMetadata = (key, pin) => notify(key, { pin });

async function writePin(item, pinned) {
  if (pinned) return api.pinImage({ ref: item.ref });
  const { id } = item.pin;
  // Let any committed field edits finish before deleting the pin.
  await pinEditorFor(id).run(async () => {
    await api.unpin(id);
    return null;
  });
  editors.delete(id);
  return item.live ? { ...item, pin: null } : null;
}

/** Keep one pin operation per artifact while any detail or library view comes and goes. */
export function savePin(item, pinned) {
  const key = pinKey(item);
  if (pending.has(key)) return pending.get(key);
  const request = writePin(item, pinned).then((next) => {
    pending.delete(key);
    notify(key, { next });
  }, (error) => {
    pending.delete(key);
    notify(key);
    throw error;
  });
  pending.set(key, request);
  notify(key);
  return request;
}
