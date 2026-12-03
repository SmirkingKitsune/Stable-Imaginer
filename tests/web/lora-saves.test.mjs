import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'lora-saves';
const otherId = 'other-lora';
const url = `${origin}/#/loras/${id}`;
const libraryUrl = `${origin}/#/loras`;
const word = (text, on = true) => ({ text, on });
const initial = {
  id, name: 'Example LoRA', file_name: 'example.safetensors', path: 'example.safetensors',
  notes: '', default_weight: 1, triggers: [word('existing')], tags: ['Style'],
  compat_models: [], presets: [], recent_images: [], used_in: [], engines: [], files: [], file_triggers: [],
  local: false, origin: 'Example instance', uses: 0, conversations: 0,
  compat: { state: 'unknown', text: 'Unknown' },
};
const other = { ...initial, id: otherId, name: 'Other LoRA', file_name: 'other.safetensors', path: 'other.safetensors' };

async function loraBrowser(t, { holdSave, fields = {}, otherCards = [] } = {}) {
  const cards = new Map([{ ...initial, ...fields }, ...otherCards].map((card) => [card.id, card]));
  const saves = [];
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond) => {
    const method = request.method();
    switch (`${method} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/loras': {
        const items = [...cards.values()];
        return respond({ items, roots: [], origins: { 'Example instance': items.length },
          tags: [...new Set(items.flatMap((item) => item.tags))] });
      }
    }
    const cardId = pathname.match(/^\/v1\/loras\/([^/]+)$/)?.[1];
    const card = cards.get(cardId);
    if (card && method === 'GET') return respond(card);
    if (card && method === 'PATCH') {
      const body = request.postDataJSON();
      saves.push(body);
      // Both triggers and tags replace the prior list when supplied.
      const saved = { ...card, ...body };
      cards.set(cardId, saved);
      return Promise.resolve(holdSave?.(saves.length)).then(() => respond(saved));
    }
    return respond({ detail: `Unexpected request ${method} ${pathname}` }, 404);
  });
  return { page, errors, saves };
}

function waitForSave(page, match, cardId = id) {
  return page.waitForResponse((response) => new URL(response.url()).pathname === `/v1/loras/${cardId}`
    && response.request().method() === 'PATCH' && match(response.request().postDataJSON()));
}

async function selectBoth(page) {
  await page.getByRole('button', { name: 'Table', exact: true }).click();
  for (const card of [initial, other]) {
    await page.getByRole('checkbox', { name: `Select ${card.name}`, exact: true }).check();
  }
}

async function bulkTag(page, tag) {
  const toolbar = page.getByRole('toolbar', { name: 'Selected LoRAs' });
  await toolbar.getByRole('button', { name: 'Tag', exact: true }).click();
  await page.getByRole('menuitemradio', { name: tag, exact: true }).click();
}

async function rowTags(page, name) {
  const row = page.getByRole('row').filter({ hasText: name });
  await row.waitFor();
  return row.locator('.lib-tags .hub-tag').allTextContents();
}

test('two bulk tag edits survive reload on both selected LoRAs', { timeout: 20_000 }, async (t) => {
  const lightingStarted = Promise.withResolvers();
  const releaseLighting = Promise.withResolvers();
  const { page, errors, saves } = await loraBrowser(t, {
    otherCards: [other],
    holdSave(attempt) {
      if (attempt === 2) lightingStarted.resolve();
      if (attempt <= 2) return releaseLighting.promise;
    },
  });
  try {
    await page.goto(libraryUrl);
    await selectBoth(page);
    await bulkTag(page, 'Lighting');
    await lightingStarted.promise;

    const photoSaved = [id, otherId].map((cardId) => waitForSave(page, (body) => body.tags?.includes('Photo'), cardId));
    await bulkTag(page, 'Photo');
    releaseLighting.resolve();
    await Promise.all(photoSaved);

    await page.reload();
    for (const card of [initial, other]) {
      assert.deepEqual(await rowTags(page, card.name), ['Style', 'Lighting', 'Photo']);
    }
    assert.deepEqual(saves, [
      { tags: ['Style', 'Lighting'] }, { tags: ['Style', 'Lighting'] },
      { tags: ['Style', 'Lighting', 'Photo'] }, { tags: ['Style', 'Lighting', 'Photo'] },
    ]);
    assert.deepEqual(errors, []);
  } finally {
    releaseLighting.resolve();
  }
});

test('bulk tagging waits for a pending card edit only on the same LoRA', { timeout: 20_000 }, async (t) => {
  const lightingStarted = Promise.withResolvers();
  const releaseLighting = Promise.withResolvers();
  const { page, errors, saves } = await loraBrowser(t, {
    otherCards: [other],
    holdSave(attempt) {
      if (attempt !== 1) return;
      lightingStarted.resolve();
      return releaseLighting.promise;
    },
  });
  try {
    await page.goto(url);
    await page.getByRole('button', { name: 'Lighting', exact: true }).click();
    await lightingStarted.promise;
    await page.getByRole('button', { name: 'LoRAs', exact: true }).click();
    await selectBoth(page);

    const includesPhoto = (body) => body.tags?.includes('Photo');
    const cardPhoto = waitForSave(page, includesPhoto);
    const otherPhoto = waitForSave(page, includesPhoto, otherId);
    await bulkTag(page, 'Photo');
    await otherPhoto;
    const writesWhileLightingHeld = saves.slice();
    releaseLighting.resolve();
    await cardPhoto;

    await page.reload();
    assert.deepEqual(await rowTags(page, initial.name), ['Style', 'Lighting', 'Photo']);
    assert.deepEqual(await rowTags(page, other.name), ['Style', 'Photo']);
    assert.deepEqual(writesWhileLightingHeld, [{ tags: ['Style', 'Lighting'] }, { tags: ['Style', 'Photo'] }]);
    assert.deepEqual(errors, []);
  } finally {
    releaseLighting.resolve();
  }
});

test('adding grain while clay is saving keeps both trigger words after reload', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { page, errors, saves } = await loraBrowser(t, {
    holdSave(attempt) {
      if (attempt !== 1) return;
      started.resolve();
      return release.promise;
    },
  });

  try {
    await page.goto(url);
    const input = page.getByRole('textbox', { name: 'Add a trigger word', exact: true });
    await input.fill('clay');
    await input.press('Enter');
    await started.promise;

    const grainSaved = waitForSave(page, (body) => body.triggers?.some(({ text }) => text === 'grain'));
    await input.fill('grain');
    await input.press('Enter');
    await input.fill('unfinished trigger');
    release.resolve();
    await grainSaved;
    await page.getByRole('button', { name: 'grain', exact: true }).waitFor();
    assert.equal(await input.inputValue(), 'unfinished trigger');
    assert.equal(await input.evaluate((el) => el === document.activeElement), true);

    await page.reload();
    await input.waitFor();
    assert.equal(await page.getByRole('button', { name: 'clay', exact: true }).count(), 1);
    assert.equal(await page.getByRole('button', { name: 'grain', exact: true }).count(), 1);
    assert.deepEqual(saves, [
      { triggers: [word('existing'), word('clay')] },
      { triggers: [word('existing'), word('clay'), word('grain')] },
    ]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('adding a tag while another tag is being removed preserves both edits', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { page, errors, saves } = await loraBrowser(t, {
    holdSave(attempt) {
      if (attempt !== 1) return;
      started.resolve();
      return release.promise;
    },
  });

  try {
    await page.goto(url);
    const style = page.getByRole('button', { name: 'Style', exact: true });
    const lighting = page.getByRole('button', { name: 'Lighting', exact: true });
    await style.click();
    await started.promise;
    const lightingSaved = waitForSave(page, (body) => body.tags?.includes('Lighting'));
    await lighting.click();
    release.resolve();
    await lightingSaved;

    await page.reload();
    await lighting.waitFor();
    assert.equal(await style.getAttribute('aria-pressed'), 'false');
    assert.equal(await lighting.getAttribute('aria-pressed'), 'true');
    assert.deepEqual(saves, [{ tags: [] }, { tags: ['Lighting'] }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('a trigger toggle follows the word after a removal and the Notes draft survives both saves', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { page, errors, saves } = await loraBrowser(t, {
    fields: { triggers: [word('existing'), word('detail'), word('texture')] },
    holdSave(attempt) {
      if (attempt !== 1) return;
      started.resolve();
      return release.promise;
    },
  });

  try {
    await page.goto(url);
    const remove = page.getByRole('button', { name: 'Remove existing', exact: true });
    const detail = page.getByRole('button', { name: 'detail', exact: true });
    const notes = page.getByRole('textbox', { name: 'Notes', exact: true });
    const draft = 'Keep these notes while trigger words save.';
    await remove.click();
    await started.promise;
    await detail.click();
    await notes.fill(draft);

    release.resolve();
    await page.getByRole('button', { name: /^detail/, pressed: false }).waitFor();
    assert.equal(await notes.inputValue(), draft);
    assert.equal(await notes.evaluate((el) => el === document.activeElement), true);
    assert.deepEqual(saves, [
      { triggers: [word('detail'), word('texture')] },
      { triggers: [word('detail', false), word('texture')] },
    ]);

    const notesSaved = waitForSave(page, (body) => body.notes === draft);
    await notes.blur();
    await notesSaved;
    await notes.focus();
    await notes.blur();
    assert.deepEqual(saves.slice(2), [{ notes: draft }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
