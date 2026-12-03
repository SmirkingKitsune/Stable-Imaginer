/** Keep the confirmed card, local drafts, and server operations in one place. */
export function createCardEditor() {
  let card = null;
  let tail = Promise.resolve();
  const drafts = new Map();

  // Reads share the queue so a background snapshot cannot overtake a pending edit.
  function run(operation) {
    const task = tail.then(async () => {
      card = await operation(card);
      return card;
    });
    tail = task.catch(() => {});
    return task;
  }

  function edit(key, value, confirmedValue) {
    const previous = drafts.get(key);
    if (previous?.value === value || (!previous && value === confirmedValue)) return;
    drafts.set(key, { value, status: 'edited' });
  }

  function saveDraft(key, write) {
    const draft = drafts.get(key);
    if (!draft || draft.status === 'saving') return null;
    draft.status = 'saving';
    return run(async (current) => {
      try {
        const saved = await write(draft.value, current);
        if (drafts.get(key) === draft) drafts.delete(key);
        return saved;
      } catch (error) {
        if (drafts.get(key) === draft) draft.status = 'failed';
        throw error;
      }
    });
  }

  return {
    get card() { return card; },
    value: (key, fallback) => drafts.get(key)?.value ?? fallback,
    draft: (key) => drafts.get(key),
    discard: (key) => drafts.delete(key),
    edit, saveDraft, run,
  };
}

/** Bind card fields to the editor, keeping redraws separate from user commits. */
export function bindCardDrafts(editor, { isActive, write, finishSave }) {
  let rebuilding = false;

  function redraw(draw) {
    rebuilding = true;
    try {
      draw();
    } finally {
      rebuilding = false;
    }
  }

  function bindDraft(input, confirmed, prepare, { event = 'blur', onCommit, word = null, field = input.dataset.key } = {}) {
    const savedValue = () => String((typeof confirmed === 'function' ? confirmed() : confirmed) ?? '');
    input.value = editor.value(field, savedValue());
    const remember = () => editor.edit(field, input.value, savedValue());
    input.addEventListener('input', () => {
      input.setCustomValidity('');
      remember();
    });
    function commit() {
      const draft = editor.draft(field);
      if (!draft || draft.status === 'saving') return false;
      let body;
      try {
        body = prepare(draft.value);
      } catch (error) {
        if (input.isConnected) {
          input.setCustomValidity(error.message);
          input.reportValidity();
        }
        return false;
      }
      if (!body) {
        editor.discard(field);
        if (input.isConnected) input.value = savedValue();
        return false;
      }
      const request = editor.saveDraft(field, (_value, card) => write(body, card));
      if (!request) return false;
      void finishSave(request, {
        word: typeof word === 'function' ? word(draft.value) : word,
        retry: {
          available: () => editor.draft(field) === draft && draft.status === 'failed',
          run: () => { if (isActive() && editor.draft(field) === draft) commit(); },
        },
      });
      return true;
    }
    input.addEventListener(event, () => {
      // Chromium can blur a focused field while it is being removed by a redraw.
      if (rebuilding || !isActive() || !input.isConnected) return;
      if (event === 'change') remember();
      const saving = commit();
      onCommit?.(saving);
    });
    return input;
  }

  return { bindDraft, redraw };
}
