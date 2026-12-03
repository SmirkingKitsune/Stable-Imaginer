/** A draft and its in-flight submission outlive the prompt bar that displays them. */
export function createPromptDraft(onChange) {
  const attachments = [];
  let text = '';
  let textRevision = 0;
  let submitting = false;
  let error = null;

  async function submit(send, { options, mode, qa }) {
    const content = text.trim();
    if (submitting || (!content && (mode === 'raw' || !attachments.length))) return false;
    const revision = textRevision;
    const submitted = attachments.slice();
    submitting = true;
    error = null;
    onChange();
    try {
      await send({ text: content, attachments: submitted, options, mode, qa });
      // New text belongs to the next message, even if it was edited back to the same value.
      if (textRevision === revision) text = '';
      for (let i = attachments.length - 1; i >= 0; i -= 1) {
        const attachment = attachments[i];
        if (!submitted.includes(attachment)) continue;
        attachments.splice(i, 1);
        if (attachment.preview) URL.revokeObjectURL(attachment.preview);
      }
      return true;
    } catch (err) {
      error = err;
      return false;
    } finally {
      submitting = false;
      onChange();
    }
  }

  return {
    attachments,
    get text() { return text; },
    set text(value) {
      if (value === text) return;
      text = value;
      textRevision += 1;
    },
    get submitting() { return submitting; },
    get error() { return error; },
    clearError() { error = null; onChange(); },
    submit,
  };
}
