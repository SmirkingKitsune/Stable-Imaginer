import { api } from './api.js';
import { createCardEditor } from './card-editor.js';

const editors = new Map();

export function openLoraEditor(id) {
  if (!editors.has(id)) editors.set(id, { editor: createCardEditor(), users: 0 });
  const entry = editors.get(id);
  entry.users += 1;
  return {
    editor: entry.editor,
    release() {
      // Keep the same queue available if another view opens while a save is in flight.
      void entry.editor.run((card) => {
        entry.users -= 1;
        if (entry.users === 0) editors.delete(id);
        return card;
      });
    },
  };
}

export function editLoraList(id, field, change) {
  const { editor, release } = openLoraEditor(id);
  return editor.run(async (card) => {
    card ??= await api.lora(id);
    const current = card[field];
    const next = change(current);
    if (next.length === current.length && next.every((value, i) => value === current[i])) return card;
    return api.updateLora(id, { [field]: next });
  }).finally(release);
}
