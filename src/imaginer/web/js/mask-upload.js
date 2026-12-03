/** Track the canvas revision and the mask artifact produced from it. */
export function createMaskUpload({ upload, onChange }) {
  let revision = 0;
  let saved = null;
  let busy = false;
  let closed = false;

  function currentArtifact() {
    return saved?.revision === revision ? saved.artifact : null;
  }

  async function use(action) {
    if (busy) throw new Error('A mask action is already in progress.');
    const captured = revision;
    const isCurrent = () => !closed && captured === revision;
    busy = true;
    try {
      onChange();
      const artifact = currentArtifact() ?? await upload();
      if (closed) throw new Error('The mask editor closed before the upload finished.');
      if (!isCurrent()) throw new Error('The mask changed during upload. Try again to use the latest strokes.');
      saved = { revision: captured, artifact };
      onChange();
      await action(artifact, isCurrent);
    } finally {
      busy = false;
      if (!closed) onChange();
    }
  }

  return {
    get artifact() { return currentArtifact(); },
    get busy() { return busy; },
    get dirty() { return revision > 0 && !currentArtifact(); },
    edit() { revision += 1; },
    close() { closed = true; },
    use,
  };
}
