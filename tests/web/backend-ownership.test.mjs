import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const localBackends = '/v1/backends';
const linkedBackends = '/v1/links/peer/r/v1/backends';
const linkedChat = '#/l/peer/c/remote-chat/chat';
const conversation = '/v1/links/peer/r/v1/conversations/remote-chat';
const now = '2026-11-27T12:00:00Z';
const info = { id: 'remote-chat', title: 'Linked conversation', updated_at: now, created_at: now };
const engine = (name) => [{
  name, kind: 'image', enabled: true, status: 'ok', default_for: ['t2i'], capabilities: [], available_loras: [],
}];

async function backendBrowser(t, loadBackends) {
  const requests = [];
  const { page, errors } = await openBrowser(t, (_request, { pathname }, respond, route) => {
    switch (pathname) {
      case localBackends:
      case linkedBackends:
        requests.push(pathname);
        return loadBackends(pathname, respond, route);
      case '/v1/agents':
      case '/v1/loras':
      case `${conversation}/messages`:
      case `${conversation}/artifacts`:
      case `${conversation}/jobs`: return respond({ items: [] });
      case `${conversation}/branches`: return respond([]);
      case `${conversation}/turn`: return respond({ running: false });
      case conversation: return respond(info);
      case '/v1/gallery': return respond({
        sources: [], items: [{ ...info, image_count: 0, origin: { link_id: 'peer', name: 'Peer' } }],
      });
      default: return respond({ detail: `Unexpected request ${pathname}` }, 404);
    }
  });
  return { page, errors, requests };
}

const status = (page, name) => page.getByText(`image · ${name}`, { exact: true });
const linkUnavailable = { code: 'engine_unavailable', detail: 'Peer is unreachable', link: 'peer' };

function deliverLateBackends(page, path, attempt = 1) {
  return page.addInitScript(({ path, attempt }) => {
    const fetch = window.fetch.bind(window);
    const late = { aborted: false, delivered: false };
    let matching = 0;
    window.lateBackends = late;
    window.fetch = async (input, options) => {
      if (new URL(input, location.href).pathname !== path) return fetch(input, options);
      if (++matching !== attempt) return fetch(input, options);
      options?.signal?.addEventListener('abort', () => { late.aborted = true; }, { once: true });
      // Let the late response reach the application even after it asks to cancel.
      const response = await fetch(input, { ...options, signal: undefined });
      const json = response.json.bind(response);
      response.json = async () => {
        const payload = await json();
        requestAnimationFrame(() => requestAnimationFrame(() => { late.delivered = true; }));
        return payload;
      };
      return response;
    };
  }, { path, attempt });
}

test('switching to a linked conversation cancels the local engine request and ignores its late result', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { page, errors, requests } = await backendBrowser(t, (path, respond) => {
    if (path === linkedBackends) return respond(engine('linked-engine'));
    started.resolve();
    return release.promise.then(() => respond(engine('local-engine')));
  });
  await deliverLateBackends(page, localBackends);

  try {
    await page.goto(`${origin}/#/`);
    await started.promise;
    await page.getByRole('link', { name: /Linked conversation/ }).click();
    await page.waitForURL(`${origin}/${linkedChat}`);
    await status(page, 'linked-engine').waitFor();
    const abortedOnNavigation = await page.evaluate(() => window.lateBackends.aborted);

    release.resolve();
    await page.waitForFunction(() => window.lateBackends.delivered);
    assert.equal(await status(page, 'linked-engine').isVisible(), true);
    assert.equal(await status(page, 'local-engine').count(), 0);
    assert.equal(abortedOnNavigation, true);
    assert.deepEqual(requests, [localBackends, linkedBackends]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('polling and reconnect request engines from the linked instance', { timeout: 20_000 }, async (t) => {
  let linkedReads = 0;
  const { page, errors, requests } = await backendBrowser(t, (path, respond) => {
    if (path === localBackends) return respond(engine('local-engine'));
    linkedReads += 1;
    if (linkedReads === 1) return respond(engine('linked-engine'));
    if (linkedReads === 2) return respond(linkUnavailable, 503);
    if (linkedReads === 3) return respond(engine('linked-recovered'));
    return respond(engine('linked-polled'));
  });

  await page.clock.install();
  await page.goto(`${origin}/${linkedChat}`);
  await status(page, 'linked-engine').waitFor();
  await page.clock.runFor(30_000);
  await page.locator('.conn-title').getByText(/Connection lost\. Reconnecting/).waitFor();

  await page.clock.runFor(1_000);
  await page.getByText('Back online', { exact: true }).waitFor();
  await status(page, 'linked-recovered').waitFor();
  await page.clock.runFor(30_000);
  await status(page, 'linked-polled').waitFor();
  assert.deepEqual(requests, Array(4).fill(linkedBackends));
  assert.deepEqual(errors, []);
});

test('changing instances during reconnect uses the new instance before the old probe returns', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  let linkedReads = 0;
  const { page, errors, requests } = await backendBrowser(t, (path, respond) => {
    if (path === localBackends) return respond(engine('local-returned'));
    if (++linkedReads === 1) return respond(linkUnavailable, 503);
    started.resolve();
    return release.promise.then(() => respond(engine('stale-linked-engine')));
  });
  await deliverLateBackends(page, linkedBackends, 2);

  try {
    await page.clock.install();
    await page.goto(`${origin}/${linkedChat}`);
    await page.locator('.conn-title').getByText(/Connection lost\. Reconnecting/).waitFor();
    await page.clock.runFor(1_000);
    await started.promise;

    await page.evaluate(() => { location.hash = '#/'; });
    await page.waitForURL(`${origin}/#/`);
    await page.getByText('Back online', { exact: true }).waitFor();
    await status(page, 'local-returned').waitFor();
    assert.equal(await page.evaluate(() => window.lateBackends.aborted), true);
    release.resolve();
    await page.waitForFunction(() => window.lateBackends.delivered);
    assert.equal(await status(page, 'local-returned').isVisible(), true);
    assert.equal(await status(page, 'stale-linked-engine').count(), 0);
    assert.deepEqual(requests, [linkedBackends, linkedBackends, localBackends]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
