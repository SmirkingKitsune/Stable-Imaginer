import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const searchPath = '/v1/conversations/search';
const allFields = 'title,prompt,label,reply';
const hit = (id, title) => ({
  id, title, image_count: 0, updated_at: '2026-11-27T12:00:00Z', match: { field: 'title' },
});
const results = (items, scanned, total, next_cursor = null) => ({ items, scanned, total, next_cursor });

function galleryBrowser(t, handleSearch) {
  return openBrowser(t, (_request, { pathname, searchParams }, respond) => {
    switch (pathname) {
      case '/v1/backends': return respond([]);
      case '/v1/agents':
      case '/v1/loras': return respond({ items: [] });
      case '/v1/gallery': return respond({ items: [hit('gallery', 'Gallery conversation')], sources: [], next_cursor: null });
      case searchPath: return handleSearch(searchParams, respond);
      default: return respond({ detail: `Unexpected request ${pathname}` }, 404);
    }
  });
}

test('typing and selecting Titles cancels the old search and ignores its late page', { timeout: 20_000 }, async (t) => {
  const oldStarted = Promise.withResolvers();
  const releaseOld = Promise.withResolvers();
  const newStarted = Promise.withResolvers();
  const releaseNew = Promise.withResolvers();
  const requests = [];
  const { page, errors } = await galleryBrowser(t, (searchParams, respond) => {
    const query = searchParams.get('q');
    const fields = searchParams.get('fields');
    const cursor = searchParams.get('cursor');
    requests.push([query, fields, cursor]);
    if (query === 'lighthouse' && fields === allFields && !cursor) {
      return respond(results([hit('old-first', 'Lighthouse first')], 10, 30, 'old-page-two'));
    }
    if (cursor === 'old-page-two') {
      oldStarted.resolve();
      return releaseOld.promise.then(() => respond(results([hit('old-late', 'Lighthouse late')], 10, 30, 'obsolete')));
    }
    if (query === 'garden' && fields === 'title' && !cursor) {
      return respond(results([hit('new-first', 'Garden first')], 3, 12, 'new-page-two'));
    }
    if (cursor === 'new-page-two') {
      newStarted.resolve();
      return releaseNew.promise.then(() => respond(results([hit('new-last', 'Garden second')], 9, 12)));
    }
    return respond(results([], 1, 1));
  });
  await page.clock.install();
  await page.addInitScript(() => {
    const fetch = window.fetch.bind(window);
    const latePage = { aborted: false, read: false };
    window.lateSearchPage = latePage;
    window.fetch = async (input, options) => {
      const url = new URL(input, location.href);
      if (url.pathname !== '/v1/conversations/search' || url.searchParams.get('cursor') !== 'old-page-two') {
        return fetch(input, options);
      }
      options?.signal?.addEventListener('abort', () => { latePage.aborted = true; }, { once: true });
      // Let the response arrive even after cancellation, as if it had already been delivered.
      const response = await fetch(input, { ...options, signal: undefined });
      const json = response.json.bind(response);
      response.json = async () => {
        const value = await json();
        setTimeout(() => { latePage.read = true; });
        return value;
      };
      return response;
    };
  });

  try {
    await page.goto(`${origin}/#/`);
    const query = page.getByRole('searchbox', { name: 'Search conversations', exact: true });
    const filters = page.getByRole('group', { name: 'Search in' });
    const titles = filters.getByRole('button', { name: 'Titles', exact: true });
    await query.fill('lighthouse');
    await oldStarted.promise;
    await page.getByText('searched 10 of 30', { exact: false }).waitFor();

    // Put both events in one browser task so the filter change is inside the debounce window.
    const abortedWhileTyping = await query.evaluate((input) => {
      input.value = 'garden';
      input.dispatchEvent(new Event('input', { bubbles: true }));
      const aborted = window.lateSearchPage.aborted;
      document.querySelector('[data-key="titles"]').click();
      return aborted;
    });
    await newStarted.promise;
    await page.getByRole('link', { name: 'Garden first, matched in title' }).waitFor();
    assert.equal(await titles.getAttribute('aria-pressed'), 'true');

    releaseOld.resolve();
    await page.waitForFunction(() => window.lateSearchPage.read);
    await page.clock.runFor(300);
    assert.deepEqual(requests, [
      ['lighthouse', allFields, null], ['lighthouse', allFields, 'old-page-two'],
      ['garden', 'title', null], ['garden', 'title', 'new-page-two'],
    ]);
    assert.equal(abortedWhileTyping, true, 'typing aborts page two before the Titles click');
    assert.equal(await page.getByRole('link', { name: /Lighthouse/ }).count(), 0);
    assert.equal(await page.getByText('searched 3 of 12 · titles', { exact: true }).count(), 1);

    releaseNew.resolve();
    await page.getByRole('link', { name: 'Garden second, matched in title' }).waitFor();
    assert.equal(await page.getByText('searched 12 · titles', { exact: true }).count(), 1);
    assert.deepEqual(errors, []);
  } finally {
    releaseOld.resolve();
    releaseNew.resolve();
  }
});

test('clearing the search aborts the browser request and restores the gallery', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { page, errors } = await galleryBrowser(t, (_params, respond) => {
    started.resolve();
    return release.promise.then(() => respond(results([], 1, 1)));
  });

  try {
    await page.goto(`${origin}/#/`);
    const galleryTile = page.getByRole('link', { name: 'Gallery conversation, 0 images' });
    const query = page.getByRole('searchbox', { name: 'Search conversations', exact: true });
    await galleryTile.waitFor();
    await query.fill('lighthouse');
    await query.press('Enter');
    await started.promise;

    const aborted = page.waitForEvent('requestfailed', (request) => new URL(request.url()).pathname === searchPath);
    await query.press('Escape');
    assert.equal((await aborted).failure().errorText, 'net::ERR_ABORTED');
    assert.equal(await query.inputValue(), '');
    await galleryTile.waitFor();
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
