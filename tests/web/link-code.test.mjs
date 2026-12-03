import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const path = '/v1/links/pairing-code';
const links = `${origin}/#/links`;
const firstCode = 'AAAA-BBBB';
const secondCode = 'CCCC-DDDD';

async function codeBrowser(t) {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const issued = [];
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends':
      case 'GET /v1/engines':
      case 'GET /v1/links/discovered': return respond([]);
      case 'GET /v1/agents':
      case 'GET /v1/loras': return respond({ items: [] });
      case 'GET /v1/gallery': return respond({ items: [], sources: [] });
      case 'GET /v1/links': return respond({
        enabled: true, instance_id: 'local-fixture', name: 'Local instance', advertise_url: 'http://local.test:8700',
        discovery: false, links: [], share: {}, gallery: 'read',
      });
      case `POST ${path}`: {
        const code = issued.length ? secondCode : firstCode;
        issued.push(code);
        const data = { code, expires_at: new Date(Date.now() + 600_000).toISOString() };
        if (issued.length > 1) return respond(data, 201);
        started.resolve();
        return release.promise.then(() => respond(data, 201));
      }
      default: return respond({ detail: `Unexpected request ${pathname}` }, 404);
    }
  });
  await page.addInitScript((path) => {
    const state = { posts: 0, delivered: 0, countdowns: new Set() };
    window.linkCodeState = state;
    const originalFetch = window.fetch;
    window.fetch = async (url, options) => {
      if (options?.method !== 'POST' || new URL(url, location.href).pathname !== path) return originalFetch(url, options);
      state.posts += 1;
      const response = await originalFetch(url, options);
      const json = response.json.bind(response);
      response.json = async () => {
        const value = await json();
        setTimeout(() => { state.delivered += 1; });
        return value;
      };
      return response;
    };
    const startInterval = window.setInterval;
    const stopInterval = window.clearInterval;
    window.setInterval = (callback, delay, ...args) => {
      const id = startInterval(callback, delay, ...args);
      if (delay === 1000) state.countdowns.add(id);
      return id;
    };
    window.clearInterval = (id) => {
      state.countdowns.delete(id);
      return stopInterval(id);
    };
  }, path);
  const allow = page.getByRole('button', { name: 'Allow a link', exact: true });
  const code = page.locator('.pair-code:visible');
  const timers = () => page.evaluate(() => window.linkCodeState.countdowns.size);
  return { page, errors, started, release, issued, allow, code, timers };
}

test('clicking Allow a link again while the first response is held issues one code', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, issued, allow, code, timers } = await codeBrowser(t);
  try {
    await page.goto(links);
    await allow.click();
    await started.promise;
    await allow.evaluate((button) => button.click());
    assert.equal(await page.evaluate(() => window.linkCodeState.posts), 1);
    assert.equal(await allow.isDisabled(), true);

    release.resolve();
    await code.getByText(firstCode, { exact: true }).waitFor();
    assert.deepEqual(issued, [firstCode]);
    assert.equal(await timers(), 1);
    await page.getByRole('button', { name: 'Hide the code', exact: true }).click();
    assert.equal(await code.count(), 0);
    assert.equal(await timers(), 0);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('leaving Linked instances discards its late code and stops its countdown', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, issued, allow, code, timers } = await codeBrowser(t);
  const back = page.getByRole('button', { name: 'Back', exact: true });
  try {
    await page.goto(links);
    await allow.click();
    await started.promise;
    await back.click();
    await page.locator('.screen.links').waitFor({ state: 'detached' });
    await page.goBack();
    await allow.waitFor();
    const disabledWhilePending = await allow.isDisabled();

    release.resolve();
    await page.waitForFunction(() => window.linkCodeState.delivered === 1);
    assert.equal(await timers(), 0, 'the old view must not start a countdown');
    assert.equal(await code.count(), 0);
    assert.equal(disabledWhilePending, true);

    await allow.click();
    await code.getByText(secondCode, { exact: true }).waitFor();
    assert.equal(await timers(), 1);
    await back.click();
    await page.locator('.screen.links').waitFor({ state: 'detached' });
    assert.equal(await timers(), 0);
    assert.deepEqual(issued, [firstCode, secondCode]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
