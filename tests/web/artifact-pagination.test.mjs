import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const library = '/v1/artifact-library';
const image = {
  id: 'late-image', label: 'img-1', conversation_title: 'Image after the empty pages',
  kind: 'image', source: 'generated', created_at: '2026-11-27T12:00:00Z',
  content_url: 'data:image/gif;base64,R0lGODlhAQABAPAAAP///wAAACH5BAAAAAAALAAAAAABAAEAAAICRAEAOw==',
  origin: { name: 'This server' },
};
const pageOf = (items = [], next_cursor = null) => ({ items, next_cursor, sources: [] });
const a = { id: 'picker-a', title: 'Chat A' };
const b = { id: 'picker-b', title: 'Chat B' };
const chatUrl = (chat) => `${origin}/#/c/${chat.id}/chat`;

function withLibrary(t, handlePage) {
  return openBrowser(t, (_request, { pathname, searchParams }, respond) => {
    switch (pathname) {
      case '/v1/agents':
      case '/v1/loras': return respond({ items: [] });
      case '/v1/backends': return respond([]);
      case '/v1/gallery': return respond(pageOf());
      case library: return handlePage(searchParams, respond);
    }
    const [, id, section] = pathname.match(/^\/v1\/conversations\/([^/]+)(?:\/(\w+))?$/) ?? [];
    const chat = [a, b].find((item) => item.id === id);
    if (chat) {
      if (!section) return respond({ ...chat, created_at: image.created_at, updated_at: image.created_at });
      if (section === 'branches') return respond([]);
      if (section === 'turn') return respond({ running: false });
      if (['messages', 'artifacts', 'jobs'].includes(section)) return respond({ items: [] });
    }
    return respond({ detail: `Unexpected request ${pathname}` }, 404);
  });
}

async function openPicker(page) {
  await page.getByRole('button', { name: 'Attach images', exact: true }).click();
  await page.getByRole('menuitem', { name: /^From the artifact library/ }).click();
  return page.getByRole('dialog', { name: 'From the artifact library' });
}

function observeFirstImagePage(page) {
  return page.addInitScript((path) => {
    const fetch = window.fetch.bind(window);
    const observed = { started: false, aborted: false, delivered: false };
    window.oldLibraryRequest = observed;
    window.fetch = async (input, options) => {
      const url = new URL(input, location.href);
      if (observed.started || url.pathname !== path || url.searchParams.get('kind') !== 'image') return fetch(input, options);
      observed.started = true;
      options?.signal?.addEventListener('abort', () => { observed.aborted = true; }, { once: true });
      // Allow a late response to arrive even after the browser requested cancellation.
      const response = await fetch(input, { ...options, signal: undefined });
      const json = response.json.bind(response);
      response.json = async () => {
        const data = await json();
        setTimeout(() => { observed.delivered = true; });
        return data;
      };
      return response;
    };
  }, library);
}

test('the artifact library keeps following cursors after five empty pages', { timeout: 20_000 }, async (t) => {
  const requests = [];
  const { page, errors } = await withLibrary(t, (params, respond) => {
    requests.push(params.get('cursor'));
    return respond(requests.length <= 5 ? pageOf([], `page-${requests.length}`) : pageOf([image]));
  });
  await page.goto(`${origin}/#/artifacts`);
  await page.getByRole('button', { name: `${image.conversation_title}, details` }).waitFor({ timeout: 5_000 });
  assert.deepEqual(requests, [null, 'page-1', 'page-2', 'page-3', 'page-4', 'page-5']);
  assert.deepEqual(errors, []);
});

test('library retry resumes the failed cursor and keeps the tiles already loaded', { timeout: 20_000 }, async (t) => {
  const first = { ...image, id: 'first-image', conversation_title: 'First image' };
  const requests = [];
  const { page, errors } = await withLibrary(t, (params, respond) => {
    const cursor = params.get('cursor');
    requests.push(cursor);
    if (!cursor) return respond(pageOf([first], 'next'));
    if (requests.length === 2) return respond({ detail: 'Peer temporarily unavailable' }, 503);
    return respond(pageOf([first, image]));
  });
  await page.goto(`${origin}/#/artifacts`);
  const firstTile = page.getByRole('button', { name: 'First image, details' });
  await firstTile.waitFor();
  await page.getByText('Peer temporarily unavailable', { exact: true }).waitFor();
  assert.deepEqual(requests, [null, 'next']);

  await page.getByRole('button', { name: 'Retry', exact: true }).click();
  await page.getByRole('button', { name: `${image.conversation_title}, details` }).waitFor();
  assert.equal(await firstTile.count(), 1);
  assert.deepEqual(requests, [null, 'next', 'next']);
  assert.deepEqual(errors, []);
});

test('the attachment picker cancels the old filter and retries within the new filter', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const requests = [];
  let maskAttempts = 0;
  const mask = { ...image, id: 'mask', kind: 'mask', label: 'mask-1', conversation_title: 'Mask after retry' };
  const { page, errors } = await withLibrary(t, (params, respond) => {
    const kind = params.get('kind');
    const cursor = params.get('cursor');
    requests.push([kind, cursor]);
    if (kind === 'image' && !cursor) {
      started.resolve();
      return release.promise.then(() => respond(pageOf([], 'obsolete')));
    }
    if (kind === 'mask' && !cursor) return respond(pageOf([], 'mask-page'));
    if (kind === 'mask' && cursor === 'mask-page') {
      if (++maskAttempts === 1) return respond({ detail: 'Mask source unavailable' }, 503);
      return respond(pageOf([mask]));
    }
    return respond(pageOf());
  });
  await observeFirstImagePage(page);

  try {
    await page.goto(`${origin}/#/`);
    const picker = await openPicker(page);
    await started.promise;
    await picker.getByRole('button', { name: 'Masks', exact: true }).click();
    await picker.getByText('Mask source unavailable', { exact: true }).waitFor();
    await page.waitForFunction(() => window.oldLibraryRequest.aborted);
    release.resolve();
    await page.waitForFunction(() => window.oldLibraryRequest.delivered);
    assert.deepEqual(requests, [['image', null], ['mask', null], ['mask', 'mask-page']]);

    await picker.getByRole('button', { name: 'Retry', exact: true }).click();
    await picker.getByRole('img', { name: 'Mask after retry', exact: true }).waitFor();
    assert.deepEqual(requests, [['image', null], ['mask', null], ['mask', 'mask-page'], ['mask', 'mask-page']]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('Back from A closes its attachment picker and leaves B usable after the late page', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const fresh = { ...image, id: 'new-image', label: 'img-2', conversation_title: 'Image for B' };
  let requests = 0;
  const { page, errors } = await withLibrary(t, (_params, respond) => {
    if (++requests > 1) return respond(pageOf([fresh]));
    started.resolve();
    return release.promise.then(() => respond(pageOf([image])));
  });
  await observeFirstImagePage(page);
  const title = (chat) => page.locator('.topbar-title').getByText(chat.title, { exact: true });
  const inert = () => page.locator('#app').evaluate((app) => app.inert);
  try {
    await page.goto(chatUrl(b));
    await title(b).waitFor();
    await page.goto(chatUrl(a));
    await title(a).waitFor();
    const picker = await openPicker(page);
    await started.promise;
    await page.goBack();
    await title(b).waitFor();
    const inertWhilePending = await inert();
    const abortedWhilePending = await page.evaluate(() => window.oldLibraryRequest.aborted);

    release.resolve();
    await page.waitForFunction(() => window.oldLibraryRequest.delivered);
    assert.equal(await inert(), false, 'A’s late response must leave B interactive');
    assert.equal(inertWhilePending, false);
    assert.equal(abortedWhilePending, true);
    assert.equal(await picker.count(), 0);
    assert.equal(page.url(), chatUrl(b));

    const prompt = page.getByRole('textbox', { name: 'Prompt', exact: true });
    await prompt.fill('Continue in chat B');
    assert.equal(await prompt.innerText(), 'Continue in chat B');
    const current = await openPicker(page);
    await current.getByRole('img', { name: fresh.conversation_title, exact: true }).click();
    await current.getByRole('button', { name: 'Add 1 image', exact: true }).click();
    await current.waitFor({ state: 'hidden' });
    await page.locator('.pbar-atts').getByText('lib-img-2', { exact: true }).waitFor();
    assert.equal(await prompt.evaluate((el) => el === document.activeElement), true);
    assert.equal(requests, 2);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
