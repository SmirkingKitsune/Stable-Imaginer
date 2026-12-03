/** Choose the stage image independently of the reel and job progress. */
export function createViewerFollow(label) {
  let requestedLabel = label;
  let selectedId = null;
  let selectionRevision = 0;
  let following = true;
  let watchedTurn = false;
  let previousCount = null;

  function choose(image) {
    selectionRevision += 1;
    requestedLabel = null;
    following = false;
    selectedId = image.id;
  }

  function open(label) {
    selectionRevision += 1;
    requestedLabel = label;
    // A named navigation in an open viewer is an explicit selection.
    following = !label;
    selectedId = null;
  }

  function update(images, running) {
    watchedTurn ||= running;
    const grew = previousCount !== null && images.length > previousCount;
    previousCount = images.length;
    const latest = images.at(-1) ?? null;

    if (requestedLabel && latest) {
      const requested = images.find((image) => image.label === requestedLabel);
      requestedLabel = null;
      if (requested) {
        selectedId = requested.id;
        if (requested.id !== latest.id) following = false;
      } else {
        following = true;
      }
    }

    const selected = images.find((image) => image.id === selectedId);
    const next = following && watchedTurn && grew ? latest : selected ?? latest;
    selectedId = next?.id ?? null;
    return next;
  }

  return {
    get selectionRevision() { return selectionRevision; },
    get following() { return following; },
    get watchedTurn() { return watchedTurn; },
    choose,
    open,
    update,
  };
}
