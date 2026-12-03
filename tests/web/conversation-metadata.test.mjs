import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'conversation-metadata';
const path = `/v1/conversations/${id}`;
const originalTitle = 'Original title';
const newTitle = 'Renamed while refreshing';
const now = '2026-11-27T12:00:00Z';
const other = { id: 'other-chat', title: 'Other chat', created_at: now, updated_at: now, image_count: 0 };
const otherPath = `/v1/conversations/${other.id}`;

const hold = () => ({ started: Promise.withResolvers(), release: Promise.withResolvers() });

function heldResponse(gate, route, snapshot) {
  gate.started.resolve();
  return gate.release.promise.then(() => route.fulfill({ json: snapshot, headers: { 'X-Held-Metadata': 'yes' } }));
}

async function metadataBrowser(t, { refresh, gallery, search, write, deletion }) {
  let info = { id, title: originalTitle, created_at: now, updated_at: now, archived_at: null };
  let deleted = false;
  let reads = 0;
  let galleryReads = 0;
  const patches = [];
  const { page, errors } = await openBrowser(t, (request, { pathname, searchParams }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents':
      case 'GET /v1/loras':
      case `GET ${path}/artifacts`:
      case `GET ${otherPath}/artifacts`:
      case `GET ${otherPath}/jobs`:
      case `GET ${path}/jobs`: return respond({ items: [] });
      case 'GET /v1/gallery': {
        const items = !deleted && (!info.archived_at || searchParams.get('include_archived')) ? [{ ...info, image_count: 0 }] : [];
        items.push(other);
        const result = { items, sources: [] };
        return ++galleryReads === (gallery?.read ?? 2) && gallery ? heldResponse(gallery, route, result) : respond(result);
      }
      case 'GET /v1/conversations/search': {
        const items = deleted ? [] : [{ ...info, image_count: 0, match: { field: 'title' } }];
        const result = { items, scanned: items.length, total: items.length, next_cursor: null };
        if (!search) return respond(result);
        if (!searchParams.has('cursor')) return respond({ ...result, next_cursor: 'held' });
        return heldResponse(search, route, result);
      }
      case `GET ${path}/messages`:
      case `GET ${otherPath}/messages`: return respond({ items: [], has_more: false });
      case `GET ${path}/branches`:
      case `GET ${otherPath}/branches`: return respond([]);
      case `GET ${path}/turn`:
      case `GET ${otherPath}/turn`: return respond({ running: false });
      case `GET ${otherPath}`: return respond(other);
      case `GET ${path}`:
        if (deleted) return respond({ detail: 'This conversation was deleted' }, 404);
        return ++reads === 2 && refresh ? heldResponse(refresh, route, info) : respond(info);
      case `DELETE ${path}`:
        if (!deletion) return respond({ detail: 'Unexpected deletion' }, 400);
        deletion.started.resolve();
        return deletion.release.promise.then(() => {
          deleted = true;
          return route.fulfill({ status: 204 });
        });
      case `PATCH ${path}`: {
        const patch = request.postDataJSON();
        patches.push(patch);
        const save = () => {
          if ('title' in patch) info = { ...info, title: patch.title };
          if ('archived' in patch) info = { ...info, archived_at: patch.archived ? now : null };
          return respond(info);
        };
        if (!write) return save();
        write.started.resolve();
        return write.release.promise.then(save);
      }
      case `POST ${path}/messages`: {
        const message = {
          id: 'reply', conversation_id: id, seq: 1, role: 'user', status: 'complete',
          content_text: request.postDataJSON().content, attachments: [], created_at: now,
        };
        return route.fulfill({ contentType: 'text/event-stream', body: [
          `id: 1\nevent: message\ndata: ${JSON.stringify({ message })}\n\n`,
          'id: 2\nevent: done\ndata: {"turn_id":"metadata-turn","finish_reason":"stop"}\n\n',
        ].join('') });
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
  await page.addInitScript(() => {
    const fetch = window.fetch.bind(window);
    window.fetch = async (url, options) => {
      const response = await fetch(url, options);
      const marker = response.headers.has('X-Held-Metadata') ? 'heldMetadataRendered'
        : ['PATCH', 'DELETE'].includes(options?.method) ? 'conversationActionRendered' : null;
      if (!marker) return response;
      const rendered = () => requestAnimationFrame(() => requestAnimationFrame(() => {
        window[marker] = (window[marker] ?? 0) + 1;
      }));
      if (response.status === 204) rendered();
      else {
        const json = response.json.bind(response);
        response.json = async () => {
          const payload = await json();
          rendered();
          return payload;
        };
      }
      return response;
    };
  });
  const tile = (title) => page.getByRole('link', { name: `${title}, 0 images`, exact: true });
  return { page, errors, patches, tile };
}

async function renameInChat(page, title) {
  await page.getByRole('button', { name: 'More', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Rename', exact: true }).click();
  const dialog = page.getByRole('dialog', { name: 'Rename', exact: true });
  await dialog.getByRole('textbox').fill(title);
  await dialog.getByRole('button', { name: 'Save', exact: true }).click();
}

async function deleteInChat(page) {
  await page.getByRole('button', { name: 'More', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Delete conversation', exact: true }).click();
  const confirm = page.getByRole('alertdialog', { name: 'Delete this conversation?', exact: true });
  await confirm.getByRole('button', { name: 'Delete', exact: true }).click();
}

async function archiveInChat(page) {
  await page.getByRole('button', { name: 'Archive', exact: true }).click();
}

for (const [action, start, gateKey] of [
  ['Archive', archiveInChat, 'write'],
  ['Delete', deleteInChat, 'deletion'],
]) {
  test(`a late ${action} response updates the gallery and leaves the other chat open`, { timeout: 20_000 }, async (t) => {
    const response = hold();
    const gallery = { ...hold(), read: 3 };
    const { page, errors, tile } = await metadataBrowser(t, { [gateKey]: response, gallery });
    const title = page.locator('.topbar-title');
    const back = page.getByRole('button', { name: 'Back', exact: true });

    try {
      await page.goto(`${origin}/#/`);
      await tile(originalTitle).click();
      await title.getByText(originalTitle, { exact: true }).waitFor();
      await start(page);
      await response.started.promise;

      await back.click();
      await tile(other.title).click();
      await title.getByText(other.title, { exact: true }).waitFor();
      response.release.resolve();
      await page.waitForFunction(() => window.conversationActionRendered === 1);
      assert.equal(page.url(), `${origin}/#/c/${other.id}/chat`);
      assert.equal(await title.textContent(), other.title);

      await back.click();
      await gallery.started.promise;
      await tile(other.title).waitFor();
      assert.equal(await tile(originalTitle).count(), 0);
      assert.deepEqual(errors, []);
    } finally {
      response.release.resolve();
      gallery.release.resolve();
    }
  });

  test(`${action} still returns to the gallery when the original chat stays open`, { timeout: 20_000 }, async (t) => {
    const response = hold();
    const { page, errors, tile } = await metadataBrowser(t, { [gateKey]: response });
    try {
      await page.goto(`${origin}/#/`);
      await tile(originalTitle).click();
      await page.locator('.topbar-title').getByText(originalTitle, { exact: true }).waitFor();
      await start(page);
      await response.started.promise;

      response.release.resolve();
      await page.waitForURL(`${origin}/#/`);
      await tile(other.title).waitFor();
      assert.equal(await tile(originalTitle).count(), 0);
      assert.deepEqual(errors, []);
    } finally {
      response.release.resolve();
    }
  });
}

test('a late post-turn refresh leaves the renamed title in chat and the gallery', { timeout: 20_000 }, async (t) => {
  const refresh = hold();
  const gallery = hold();
  const { page, errors, patches, tile } = await metadataBrowser(t, { refresh, gallery });
  const oldTile = tile(originalTitle);

  try {
    await page.goto(`${origin}/#/`);
    await oldTile.click();
    const title = page.locator('.topbar-title');
    await title.getByText(originalTitle, { exact: true }).waitFor();
    await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill('Finish a turn');
    await page.getByRole('button', { name: 'Send', exact: true }).click();
    await refresh.started.promise;

    await renameInChat(page, newTitle);
    await title.getByText(newTitle, { exact: true }).waitFor();

    refresh.release.resolve();
    await page.waitForFunction(() => window.heldMetadataRendered);
    assert.equal(await title.textContent(), newTitle, 'the old refresh must leave the new title in chat');

    await page.getByRole('button', { name: 'Back', exact: true }).click();
    await gallery.started.promise;
    await tile(newTitle).waitFor();
    assert.equal(await oldTile.count(), 0, 'the cached gallery tile must keep the new title');
    gallery.release.resolve();
    await page.waitForFunction(() => window.heldMetadataRendered === 2);
    assert.equal(await tile(newTitle).isVisible(), true);
    assert.deepEqual(patches, [{ title: newTitle }]);
    assert.deepEqual(errors, []);
  } finally {
    refresh.release.resolve();
    gallery.release.resolve();
  }
});

for (const archive of [false, true]) {
  test(`an older gallery page cannot undo a confirmed ${archive ? 'archive' : 'rename'}`, { timeout: 20_000 }, async (t) => {
    const gallery = hold();
    const write = hold();
    const { page, errors, patches, tile } = await metadataBrowser(t, { gallery, write });
    const oldTile = tile(originalTitle);

    try {
      await page.goto(`${origin}/#/`);
      await oldTile.click();
      await page.locator('.topbar-title').getByText(originalTitle, { exact: true }).waitFor();
      if (archive) await page.getByRole('button', { name: 'Archive', exact: true }).click();
      else await renameInChat(page, newTitle);
      await write.started.promise;

      await page.getByRole('button', { name: 'Back', exact: true }).click();
      await gallery.started.promise;
      await oldTile.waitFor();
      write.release.resolve();
      await oldTile.waitFor({ state: 'hidden' });

      gallery.release.resolve();
      await page.waitForFunction(() => window.heldMetadataRendered);
      assert.equal(await oldTile.count(), 0);
      if (!archive) assert.equal(await tile(newTitle).isVisible(), true);
      assert.deepEqual(patches, [archive ? { archived: true } : { title: newTitle }]);
      assert.deepEqual(errors, []);
    } finally {
      write.release.resolve();
      gallery.release.resolve();
    }
  });
}

test('an older gallery page cannot restore a deleted conversation', { timeout: 20_000 }, async (t) => {
  const gallery = hold();
  const deletion = hold();
  const { page, errors, tile } = await metadataBrowser(t, { gallery, deletion });
  const oldTile = tile(originalTitle);

  try {
    await page.goto(`${origin}/#/`);
    await oldTile.click();
    await page.locator('.topbar-title').getByText(originalTitle, { exact: true }).waitFor();
    await deleteInChat(page);
    await deletion.started.promise;

    await page.getByRole('button', { name: 'Back', exact: true }).click();
    await gallery.started.promise;
    await oldTile.waitFor();
    deletion.release.resolve();
    await oldTile.waitFor({ state: 'hidden' });

    gallery.release.resolve();
    await page.waitForFunction(() => window.heldMetadataRendered);
    assert.equal(await oldTile.count(), 0, 'the confirmed deletion must survive the late gallery page');
    assert.deepEqual(errors, []);
  } finally {
    deletion.release.resolve();
    gallery.release.resolve();
  }
});

test('a pending gallery search cannot return a conversation after its deletion', { timeout: 20_000 }, async (t) => {
  const search = hold();
  const deletion = hold();
  const { page, errors, tile } = await metadataBrowser(t, { search, deletion });
  const hit = page.getByRole('link', { name: `${originalTitle}, matched in title`, exact: true });

  try {
    await page.goto(`${origin}/#/`);
    await tile(originalTitle).click();
    await page.locator('.topbar-title').getByText(originalTitle, { exact: true }).waitFor();
    await deleteInChat(page);
    await deletion.started.promise;
    await page.getByRole('button', { name: 'Back', exact: true }).click();
    await page.getByRole('searchbox', { name: 'Search conversations', exact: true }).fill('Original');
    await search.started.promise;
    await hit.waitFor();

    deletion.release.resolve();
    await hit.waitFor({ state: 'hidden' });
    search.release.resolve();
    await page.waitForFunction(() => window.heldMetadataRendered);
    assert.equal(await hit.count(), 0);
    assert.equal(await page.locator('.search-count').textContent(), '0 conversations');
    assert.deepEqual(errors, []);
  } finally {
    deletion.release.resolve();
    search.release.resolve();
  }
});
