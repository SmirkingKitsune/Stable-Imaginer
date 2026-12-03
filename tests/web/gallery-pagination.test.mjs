import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const now = '2026-11-27T12:00:00Z';
const activePage = (start) => Array.from({ length: 48 }, (_, index) => ({
  id: `active-${start + index}`, title: `Active ${start + index}`, image_count: 0, updated_at: now,
}));
const archived = (id, title) => ({ id, title, image_count: 0, updated_at: now, archived_at: now });
const galleryPage = (items, next_cursor = null) => ({ items, next_cursor, sources: [] });

async function galleryBrowser(t, loadPage) {
  const requests = [];
  const { page, errors } = await openBrowser(t, (_request, { pathname, searchParams }, respond) => {
    switch (pathname) {
      case '/v1/backends': return respond([]);
      case '/v1/agents':
      case '/v1/loras': return respond({ items: [] });
      case '/v1/artifact-library': return respond(galleryPage([]));
      case '/v1/gallery': {
        const request = { archived: searchParams.get('include_archived'), cursor: searchParams.get('cursor') };
        requests.push(request);
        return loadPage(request, respond);
      }
      default: return respond({ detail: `Unexpected request ${pathname}` }, 404);
    }
  });
  return { page, errors, requests };
}

test('the archive finds older conversations after two active-only pages without scrolling', { timeout: 20_000 }, async (t) => {
  const { page, errors, requests } = await galleryBrowser(t, ({ cursor }, respond) => {
    if (!cursor) return respond(galleryPage(activePage(0), 'page-two'));
    if (cursor === 'page-two') return respond(galleryPage(activePage(48), 'page-three'));
    return respond(galleryPage([archived('old', 'Older archived conversation')]));
  });

  await page.goto(`${origin}/#/archived`);
  await page.getByRole('link', { name: /Older archived conversation/ }).waitFor({ timeout: 3_000 });
  assert.equal(await page.locator('.gallery-scroll').evaluate((el) => el.scrollTop), 0);
  assert.equal(await page.locator('.masonry .tile').count(), 1);
  assert.deepEqual(requests, [null, 'page-two', 'page-three'].map((cursor) => ({ archived: 'true', cursor })));
  assert.deepEqual(errors, []);
});

test('retry resumes the failed archive cursor after skipping a page and keeps the tiles already shown', { timeout: 20_000 }, async (t) => {
  let attempts = 0;
  const first = archived('first', 'First archived conversation');
  const { page, errors, requests } = await galleryBrowser(t, ({ cursor }, respond) => {
    if (!cursor) return respond(galleryPage([first], 'page-two'));
    if (cursor === 'page-two') return respond(galleryPage(activePage(0), 'page-three'));
    if (++attempts === 1) return respond({ detail: 'The archive page is temporarily unavailable' }, 503);
    return respond(galleryPage([first, archived('old', 'Older archived conversation')]));
  });

  await page.goto(`${origin}/#/archived`);
  const firstTile = page.getByRole('link', { name: /First archived conversation/ });
  const error = page.getByRole('alert');
  await error.getByText('The archive page is temporarily unavailable', { exact: true }).waitFor();
  assert.equal(await firstTile.count(), 1);
  assert.deepEqual(requests.map(({ cursor }) => cursor), [null, 'page-two', 'page-three']);

  await error.getByRole('button', { name: 'Retry', exact: true }).click();
  await page.getByRole('link', { name: /Older archived conversation/ }).waitFor();
  assert.equal(await firstTile.count(), 1);
  assert.deepEqual(requests, [null, 'page-two', 'page-three', 'page-three'].map((cursor) => ({ archived: 'true', cursor })));
  assert.deepEqual(errors, []);
});

test('reopening the archive refreshes the first page and keeps older tiles', { timeout: 20_000 }, async (t) => {
  let topReads = 0;
  const first = archived('first', 'First archived conversation');
  const { page, errors, requests } = await galleryBrowser(t, ({ cursor }, respond) => {
    if (cursor) return respond(galleryPage([archived('old', 'Older archived conversation')]));
    if (++topReads === 1) return respond(galleryPage([first], 'page-two'));
    return respond(galleryPage([archived('new', 'Newly archived conversation'), first], 'page-two'));
  });

  await page.goto(`${origin}/#/archived`);
  const older = page.getByRole('link', { name: /Older archived conversation/ });
  await older.waitFor();
  await page.getByRole('link', { name: 'Artifact library', exact: true }).click();
  await page.waitForURL(`${origin}/#/artifacts`);
  await page.goBack();

  await page.getByRole('link', { name: /Newly archived conversation/ }).waitFor();
  assert.equal(await older.count(), 1);
  assert.equal(await page.getByRole('link', { name: /First archived conversation/ }).count(), 1);
  assert.deepEqual(requests.map(({ cursor }) => cursor), [null, 'page-two', null]);
  assert.deepEqual(errors, []);
});
