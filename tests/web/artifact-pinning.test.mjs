import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const library = '/v1/artifact-library';
const titles = ['Image A', 'Image B'];
const [a, b] = titles;
const aRef = { origin: 'local', artifact_id: 'image-1' };
const now = '2026-11-27T12:00:00Z';
const aPin = { id: 'pin-image-1', pinned_at: now };
const editPath = `${library}/pins/${aPin.id}`;
const imageUrl = 'data:image/gif;base64,R0lGODlhAQABAPAAAP///wAAACH5BAAAAAAALAAAAAABAAEAAAICRAEAOw==';

async function artifactBrowser(t, { initiallyPinned = false, editPin } = {}) {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const requests = [];
  const items = titles.map((title, i) => {
    const id = `image-${i + 1}`;
    return {
      id, label: `img-${i + 1}`, conversation_title: title, live: true,
      kind: 'image', source: 'generated', created_at: now, width: 1, height: 1, sha256: `test-bytes-${id}`,
      origin: { name: 'This server' }, ref: { origin: 'local', artifact_id: id }, content_url: imageUrl,
      pin: initiallyPinned && i === 0 ? aPin : null,
    };
  });
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/backends': return respond([]);
      case `GET ${library}`: return respond({ items, sources: [], next_cursor: null });
      case `POST ${library}/pins`: {
        const { ref } = request.postDataJSON();
        requests.push({ method: 'POST', ref });
        started.resolve();
        return release.promise.then(() => {
          const index = items.findIndex((item) => item.id === ref.artifact_id);
          const next = { ...items[index], pin: { id: `pin-${ref.artifact_id}`, pinned_at: now } };
          items[index] = next;
          return respond(next, 201);
        });
      }
      case `DELETE ${library}/pins/${aPin.id}`:
        requests.push({ method: 'DELETE', id: aPin.id });
        started.resolve();
        return release.promise.then(() => {
          items[0] = { ...items[0], pin: null };
          return route.fulfill({ status: 204 });
        });
      case `PATCH ${editPath}`: {
        const patch = request.postDataJSON();
        requests.push({ method: 'PATCH', patch });
        return editPin(patch, respond, (fields = patch) => {
          items[0] = { ...items[0], pin: { ...items[0].pin, ...fields } };
          return items[0];
        });
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
  const open = (title) => page.getByRole('button', { name: `${title}, details`, exact: true }).click();
  const detail = (title) => page.getByRole('dialog', { name: title, exact: true });
  const pinnedTile = page.locator('.art-tile[data-key="local:image-1"] .art-badge').getByText('pinned', { exact: true });
  const visibleDetails = () => page.locator('.dialog.art-detail').evaluateAll((nodes) => nodes.map((node) => node.getAttribute('aria-label')));
  return { page, errors, started, release, requests, open, detail, pinnedTile, visibleDetails };
}

function trackPinWrites(page) {
  return page.addInitScript((path) => {
    const fetch = window.fetch.bind(window);
    window.pinWrites = [];
    window.fetch = (input, options) => {
      if (new URL(input, location.href).pathname === path) window.pinWrites.push(options?.method);
      return fetch(input, options);
    };
  }, editPath);
}

test('pinning A in the background leaves B open and updates A when reopened', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, requests, open, detail, pinnedTile, visibleDetails } = await artifactBrowser(t);
  try {
    await page.goto(`${origin}/#/artifacts`);
    await open(a);
    await detail(a).getByRole('button', { name: 'Pin', exact: true }).click();
    await started.promise;
    await detail(a).getByRole('button', { name: 'Close', exact: true }).click();
    await open(b);
    assert.equal(await detail(b).getByRole('button', { name: 'Pin', exact: true }).isEnabled(), true);

    release.resolve();
    await pinnedTile.waitFor();
    assert.deepEqual(await visibleDetails(), [b], 'the completed pin must leave B as the only open detail');

    await detail(b).getByRole('button', { name: 'Close', exact: true }).click();
    await open(a);
    await detail(a).getByRole('button', { name: 'Unpin', exact: true }).waitFor();
    assert.deepEqual(requests, [{ method: 'POST', ref: aRef }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('reopening A while its pin is pending shares the save and keeps the new dialog', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, requests, open, detail, visibleDetails } = await artifactBrowser(t);
  try {
    await page.goto(`${origin}/#/artifacts`);
    await open(a);
    const aPinButton = detail(a).getByRole('button', { name: 'Pin', exact: true });
    await aPinButton.click();
    await started.promise;
    await page.keyboard.press('Escape');
    await detail(a).waitFor({ state: 'hidden' });
    await open(a);
    await detail(a).evaluate((node) => { node.dataset.reopened = 'true'; });
    assert.equal(await aPinButton.isDisabled(), true);

    release.resolve();
    await detail(a).getByRole('button', { name: 'Unpin', exact: true }).waitFor();
    assert.equal(await detail(a).getAttribute('data-reopened'), 'true');
    assert.deepEqual(await visibleDetails(), [a]);
    assert.deepEqual(requests, [{ method: 'POST', ref: aRef }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('unpinning A in the background leaves B open and clears A’s pin', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, requests, open, detail, pinnedTile, visibleDetails } = await artifactBrowser(t, { initiallyPinned: true });
  try {
    await page.goto(`${origin}/#/artifacts`);
    await pinnedTile.waitFor();
    await open(a);
    await detail(a).getByRole('button', { name: 'Unpin', exact: true }).click();
    await started.promise;
    await detail(a).getByRole('button', { name: 'Close', exact: true }).click();
    await open(b);

    release.resolve();
    await pinnedTile.waitFor({ state: 'hidden' });
    assert.deepEqual(await visibleDetails(), [b]);
    await detail(b).getByRole('button', { name: 'Close', exact: true }).click();
    await open(a);
    await detail(a).getByRole('button', { name: 'Pin', exact: true }).waitFor();
    assert.deepEqual(requests, [{ method: 'DELETE', id: aPin.id }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('Notes saves once behind a held rename and both edits survive reopening the pin', { timeout: 20_000 }, async (t) => {
  const renameStarted = Promise.withResolvers();
  const releaseRename = Promise.withResolvers();
  const name = 'Renamed pin';
  const text = 'Notes edited while the rename is pending';
  const { page, errors, requests, open, detail } = await artifactBrowser(t, {
    initiallyPinned: true,
    editPin(patch, respond, save) {
      const snapshot = save();
      if (!('name' in patch)) return respond(snapshot);
      renameStarted.resolve();
      return releaseRename.promise.then(() => respond(snapshot));
    },
  });
  await trackPinWrites(page);

  try {
    await page.goto(`${origin}/#/artifacts`);
    await open(a);
    const pinName = page.getByRole('textbox', { name: 'Pin name', exact: true });
    const notes = page.getByRole('textbox', { name: 'Pin notes', exact: true });
    await pinName.fill(name);
    await notes.fill(text);
    await renameStarted.promise;
    await notes.blur();
    await notes.focus();
    await notes.blur();
    assert.deepEqual(await page.evaluate(() => window.pinWrites), ['PATCH'], 'Notes waits for the pending rename');

    const savedNotes = page.waitForResponse((response) => new URL(response.url()).pathname === editPath
      && response.request().method() === 'PATCH' && response.request().postDataJSON().notes === text);
    releaseRename.resolve();
    await savedNotes;
    await detail(name).getByRole('button', { name: 'Close', exact: true }).click();
    await open(name);
    assert.equal(await pinName.inputValue(), name);
    assert.equal(await notes.inputValue(), text);
    await notes.focus();
    await notes.blur();
    assert.deepEqual(await page.evaluate(() => window.pinWrites), ['PATCH', 'PATCH'], 'one rename and one Notes save');
    assert.deepEqual(requests, [{ method: 'PATCH', patch: { name } }, { method: 'PATCH', patch: { notes: text } }]);
    assert.deepEqual(errors, []);
  } finally {
    releaseRename.resolve();
  }
});

test('a rename keeps Notes focused and a rejected draft can be retried after reopening', { timeout: 20_000 }, async (t) => {
  const renameStarted = Promise.withResolvers();
  const releaseRename = Promise.withResolvers();
  const name = 'Renamed while typing';
  const draft = '  Keep this draft  ';
  let refused = false;
  const { page, errors, requests, open, detail } = await artifactBrowser(t, {
    initiallyPinned: true,
    editPin(patch, respond, save) {
      if ('name' in patch) {
        renameStarted.resolve();
        return releaseRename.promise.then(() => respond(save()));
      }
      if (!refused) {
        refused = true;
        return respond({ detail: 'Could not save pin notes' }, 503);
      }
      return respond(save({ notes: patch.notes.trim() }));
    },
  });
  await trackPinWrites(page);

  try {
    await page.goto(`${origin}/#/artifacts`);
    await open(a);
    const notes = page.getByRole('textbox', { name: 'Pin notes', exact: true });
    await page.getByRole('textbox', { name: 'Pin name', exact: true }).fill(name);
    await notes.fill(draft);
    await renameStarted.promise;
    await notes.evaluate((field) => {
      field.addEventListener('blur', () => { field.dataset.blurred = 'true'; }, { once: true });
    });
    releaseRename.resolve();

    await detail(name).waitFor();
    assert.equal(await notes.inputValue(), draft);
    assert.equal(await notes.evaluate((field) => field === document.activeElement), true);
    assert.equal(await notes.getAttribute('data-blurred'), null);
    assert.deepEqual(await page.evaluate(() => window.pinWrites), ['PATCH']);

    await notes.blur();
    const alert = page.getByRole('alert').filter({ hasText: 'Could not save pin notes' });
    await alert.waitFor();
    await detail(name).getByRole('button', { name: 'Close', exact: true }).click();
    await open(name);
    assert.equal(await notes.inputValue(), draft);
    await alert.getByRole('button', { name: 'Retry', exact: true }).click();
    await page.waitForFunction((text) => document.querySelector('textarea[aria-label="Pin notes"]')?.value === text, draft.trim());
    assert.deepEqual(requests, [
      { method: 'PATCH', patch: { name } }, { method: 'PATCH', patch: { notes: draft } }, { method: 'PATCH', patch: { notes: draft } },
    ]);
    assert.deepEqual(errors, []);
  } finally {
    releaseRename.resolve();
  }
});

test('unpin waits for committed metadata edits and then clears the pin', { timeout: 20_000 }, async (t) => {
  const renameStarted = Promise.withResolvers();
  const releaseRename = Promise.withResolvers();
  const name = 'Rename before unpin';
  const { page, errors, requests, started, release, open, detail, pinnedTile } = await artifactBrowser(t, {
    initiallyPinned: true,
    editPin(_patch, respond, save) {
      const snapshot = save();
      renameStarted.resolve();
      return releaseRename.promise.then(() => respond(snapshot));
    },
  });
  await trackPinWrites(page);

  try {
    await page.goto(`${origin}/#/artifacts`);
    await open(a);
    const pinName = page.getByRole('textbox', { name: 'Pin name', exact: true });
    await pinName.fill(name);
    await pinName.blur();
    await renameStarted.promise;
    const unpin = detail(a).getByRole('button', { name: 'Unpin', exact: true });
    await unpin.click();
    assert.equal(await unpin.isDisabled(), true);
    assert.deepEqual(await page.evaluate(() => window.pinWrites), ['PATCH']);

    releaseRename.resolve();
    await started.promise;
    release.resolve();
    await detail(a).getByRole('button', { name: 'Pin', exact: true }).waitFor();
    assert.equal(await pinName.count(), 0);
    assert.equal(await pinnedTile.count(), 0);
    assert.deepEqual(requests, [{ method: 'PATCH', patch: { name } }, { method: 'DELETE', id: aPin.id }]);
    assert.deepEqual(errors, []);
  } finally {
    releaseRename.resolve();
    release.resolve();
  }
});
