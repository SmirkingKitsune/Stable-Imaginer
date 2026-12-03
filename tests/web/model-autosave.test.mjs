import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'autosave-model';
const path = `/v1/models/${id}`;
const originalName = 'Example model';
const newName = 'Renamed model';
const draft = 'A note typed while the rename is saving.';
const refreshedFile = '/weights/confirmed.gguf';

function gate() {
  let release;
  const promise = new Promise((resolve) => { release = resolve; });
  return { promise, release };
}

async function modelCard(t, patchCard) {
  let card = {
    id, name: originalName, notes: 'Existing notes', family: null, main_file: '/weights/example.gguf',
    components: [], missing: [], problems: [], warnings: [], engines: [], tags: [],
    capabilities: [], detected: [], defaults: {}, presets: {},
    launch: { model_args: {}, extra_args: [] }, recent_images: [],
  };
  const patches = [];
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/models': return respond({ items: [card], families: [], components: [], engines: [] });
      case 'GET /v1/hub/downloads': return respond([]);
      case `GET ${path}`: return respond(card);
      case `PATCH ${path}`: {
        const patch = request.postDataJSON();
        patches.push(patch);
        return patchCard(patch, respond, (fields) => {
          card = { ...card, ...fields };
          return respond(card);
        });
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });

  await page.goto(`${origin}/#/models/${id}`);
  await page.locator('#mc-notes summary').click();
  return { page, errors, patches, notes: page.getByRole('textbox', { name: 'Notes', exact: true }) };
}

test('Notes survives a delayed rename response and saves exactly once on blur', { timeout: 20_000 }, async (t) => {
  const renameStarted = gate();
  const releaseRename = gate();
  const { page, errors, patches, notes } = await modelCard(t, (patch, _respond, save) => {
    if (patch.name) {
      renameStarted.release();
      return releaseRename.promise.then(() => save({ ...patch, main_file: refreshedFile }));
    }
    return save(patch);
  });
  try {
    await page.getByRole('textbox', { name: 'Name', exact: true }).fill(newName);
    await notes.focus();
    await renameStarted.promise;
    await notes.fill(draft);
    assert.deepEqual(patches, [{ name: newName }]);

    releaseRename.release();
    await page.getByText(refreshedFile, { exact: true }).waitFor();
    assert.equal(await notes.inputValue(), draft);
    assert.equal(await notes.evaluate((el) => el === document.activeElement), true);
    assert.deepEqual(patches, [{ name: newName }]);

    await Promise.all([
      page.waitForResponse((response) => response.url() === `${origin}${path}`
        && response.request().method() === 'PATCH' && response.request().postDataJSON().notes === draft),
      notes.blur(),
    ]);
    await notes.focus();
    await notes.blur();
    assert.equal(await notes.inputValue(), draft);
    assert.deepEqual(patches, [{ name: newName }, { notes: draft }]);
    assert.deepEqual(errors, []);
  } finally {
    releaseRename.release();
  }
});

test('a rejected Notes save keeps the draft and retries the same edit', { timeout: 20_000 }, async (t) => {
  let attempts = 0;
  const { page, errors, patches, notes } = await modelCard(t, (patch, respond, save) => {
    if (++attempts === 1) return respond({ detail: 'Could not save the notes' }, 503);
    return save({ ...patch, main_file: refreshedFile });
  });
  await notes.fill(draft);
  await notes.blur();
  const alert = page.getByRole('alert').filter({ hasText: 'Could not save the notes' });
  await alert.waitFor();
  assert.equal(await notes.inputValue(), draft);
  assert.deepEqual(patches, [{ notes: draft }]);

  await alert.getByRole('button', { name: 'Retry', exact: true }).click();
  await page.getByText(refreshedFile, { exact: true }).waitFor();
  assert.equal(await notes.inputValue(), draft);
  assert.deepEqual(patches, [{ notes: draft }, { notes: draft }]);
  assert.deepEqual(errors, []);
});
