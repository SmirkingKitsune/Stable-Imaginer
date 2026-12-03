import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'viewer-compare';
const path = `/v1/conversations/${id}`;
const now = '2026-11-27T12:00:00Z';
const image = {
  conversation_id: id, kind: 'image', width: 128, height: 128, created_at: now, metadata: {},
  content_url: 'data:image/gif;base64,R0lGODlhAQABAPAAAP///wAAACH5BAAAAAAALAAAAAABAAEAAAICRAEAOw==',
};
const artifacts = [
  { ...image, id: '01-source', label: 'img-1', source: 'upload' },
  { ...image, id: '02-choice', label: 'img-2', source: 'upload' },
  { ...image, id: '03-edit', label: 'img-3', source: 'edited' },
];
const editPath = `/v1/artifacts/${artifacts[2].id}/lineage`;
const lineage = (source) => ({ parents: [{ artifact_id: source.id, label: source.label, relation: 'edit_source' }] });

function viewerBrowser(t, loadLineage) {
  return openBrowser(t, (_request, { pathname }, respond) => {
    switch (pathname) {
      case '/v1/backends':
      case `${path}/branches`: return respond([]);
      case '/v1/agents':
      case '/v1/loras':
      case `${path}/messages`:
      case `${path}/jobs`: return respond({ items: [] });
      case path: return respond({ id, title: 'Viewer comparison', created_at: now, updated_at: now });
      case `${path}/turn`: return respond({ running: false });
      case `${path}/artifacts`: return respond({ items: artifacts });
      default: return loadLineage(pathname, respond);
    }
  });
}

test('reopening Compare retries a failed edit-source lookup and caches the result', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  let reads = 0;
  const { page, errors } = await viewerBrowser(t, (pathname, respond) => {
    if (pathname !== editPath) return respond({ detail: `Unexpected request ${pathname}` }, 404);
    if (++reads !== 1) return respond(lineage(artifacts[0]));
    started.resolve();
    return release.promise.then(() => respond({ detail: 'Lineage temporarily unavailable' }, 503));
  });
  await page.addInitScript((path) => {
    localStorage.setItem('imaginer.viewerSide', 'closed');
    const fetch = window.fetch.bind(window);
    window.lineageReads = 0;
    window.fetch = (input, options) => {
      if (new URL(input, location.href).pathname === path) window.lineageReads += 1;
      return fetch(input, options);
    };
  }, editPath);

  try {
    await page.goto(`${origin}/#/c/${id}/img-3`);
    await started.promise;
    const compare = page.getByRole('button', { name: 'Compare', exact: true });
    const before = page.locator('.stage-row .kind-chip.before');
    await page.keyboard.press('c');
    assert.equal(await page.evaluate(() => window.lineageReads), 1, 'the image details and Compare share the in-flight lookup');

    release.resolve();
    // Compare opens the reel for manual selection once the failed lookup has settled.
    await page.locator('.viewer-side:not(.collapsed)').waitFor();
    assert.equal(await before.count(), 0);
    await compare.click();
    await compare.click();
    assert.equal(await page.evaluate(() => window.lineageReads), 2, 'reopening Compare retries the failed lookup');
    await before.getByText('img-1 · before', { exact: true }).waitFor();

    await compare.click();
    await compare.click();
    await before.getByText('img-1 · before', { exact: true }).waitFor();
    assert.equal(await page.evaluate(() => window.lineageReads), 2, 'reopening Compare reuses a successful lookup');
    assert.equal(reads, 2);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('a late edit-source lookup leaves the reel’s chosen before image selected', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { page, errors } = await viewerBrowser(t, (pathname, respond) => {
    if (pathname !== editPath) return respond({ detail: `Unexpected request ${pathname}` }, 404);
    started.resolve();
    return release.promise.then(() => respond(lineage(artifacts[0])));
  });

  try {
    await page.goto(`${origin}/#/c/${id}/img-3`);
    await started.promise;
    await page.getByRole('button', { name: 'Compare', exact: true }).click();
    const chosen = page.getByRole('option', { name: 'img-2', exact: true });
    const before = page.locator('.stage-row .kind-chip.before');
    await chosen.click();
    await before.getByText('img-2 · before', { exact: true }).waitFor();

    release.resolve();
    await page.getByText('edit of img-1', { exact: true }).waitFor();
    assert.equal(await before.textContent(), 'img-2 · before');
    assert.equal(await chosen.getAttribute('title'), 'img-2 (before)');
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('Compare still opens with the edit source and supports both viewing modes', { timeout: 20_000 }, async (t) => {
  const { page, errors } = await viewerBrowser(t, (pathname, respond) => {
    if (pathname === editPath) return respond(lineage(artifacts[0]));
    return respond({ detail: `Unexpected request ${pathname}` }, 404);
  });
  await page.goto(`${origin}/#/c/${id}/img-3`);
  const compare = page.getByRole('button', { name: 'Compare', exact: true });
  const divider = page.locator('.cmp-line');
  await compare.click();
  await page.locator('.kind-chip.before').getByText('img-1 · before', { exact: true }).waitFor();
  await divider.waitFor();
  assert.equal(await divider.evaluate((line) => line.style.left), '50%');
  await compare.press('ArrowRight');
  assert.equal(await divider.evaluate((line) => line.style.left), '52%');

  const modes = page.getByRole('group', { name: 'Compare view' });
  await modes.getByRole('button', { name: 'Side by side', exact: true }).click();
  await page.locator('.stage-row.side .label-chip').getByText('img-1 · before', { exact: true }).waitFor();
  await divider.waitFor({ state: 'hidden' });
  await compare.press('Escape');
  assert.equal(await compare.getAttribute('aria-pressed'), 'false');
  assert.equal(await page.locator('.stage-row.side').count(), 0);
  assert.deepEqual(errors, []);
});
