/** A branch submission belongs to the editor session that started it. */
export function createBranchEdit({ send, isBusy, onChange, onError }) {
  let session = null;
  let submitting = false;

  async function submit(owner, attachments) {
    if (owner !== session || submitting || isBusy()) return;
    const { message } = owner;
    const text = owner.text.trim();
    if (!text && !attachments.length) return;

    submitting = true;
    onChange();
    try {
      await send({
        text, attachments, options: message.metadata?.image_options ?? null,
        mode: message.metadata?.mode ?? null, qa: message.metadata?.qa ?? null, editOf: message.id,
      });
      if (session === owner) session = null;
    } catch (error) {
      if (session === owner) onError(error);
    } finally {
      submitting = false;
      onChange();
    }
  }

  return {
    get session() { return session; },
    get submitting() { return submitting; },
    open(message) {
      session = { message, text: message.content_text ?? '' };
    },
    close(owner = session) {
      if (session === owner) session = null;
    },
    submit,
  };
}
