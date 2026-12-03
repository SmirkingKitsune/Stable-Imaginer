/** One submission at a time, with a draft that can keep changing while it runs. */
export function createLinkPairing({ pair, onChange, onLinked, onError }) {
  let draft = { url: '', code: '', name: '' };
  let pending = false;

  function edit(field, value) {
    if (draft[field] === value) return;
    draft = { ...draft, [field]: value };
    onChange();
  }

  async function submit() {
    if (pending) return;
    const submitted = draft;
    const url = submitted.url.trim().replace(/\/+$/, '');
    const code = submitted.code.trim();
    const name = submitted.name.trim();
    if (!url || !code) {
      onError(new Error('Enter the other instance’s address and the code it shows.'));
      return;
    }

    pending = true;
    onChange();
    try {
      const link = await pair({ url, code, ...(name ? { name } : {}) });
      if (draft === submitted) draft = { ...draft, code: '', name: '' };
      onLinked(link);
    } catch (error) {
      onError(error);
    } finally {
      pending = false;
      onChange();
    }
  }

  return { get draft() { return draft; }, get pending() { return pending; }, edit, submit };
}
