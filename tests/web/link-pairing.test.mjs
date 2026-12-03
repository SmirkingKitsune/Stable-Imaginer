import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const path = '/v1/links';
const first = { url: 'http://first.test:8700', code: 'AAAA-BBBB', name: 'First draft' };
const second = { url: 'http://second.test:8700', code: 'CCCC-DDDD', name: 'Second draft' };

async function pairingBrowser(t, handlePair) {
  const posts = [];
  const links = [];
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends':
      case 'GET /v1/engines':
      case `GET ${path}/discovered`: return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case `GET ${path}`: return respond({
        enabled: true, instance_id: 'local-fixture', name: 'Local instance', discovery: false, links, share: {}, gallery: 'read',
      });
      case `POST ${path}`: {
        const body = request.postDataJSON();
        posts.push(body);
        return handlePair(posts.length, respond, (peerName) => {
          const peer = { id: `peer-${posts.length}`, name: body.name, peer_name: peerName, status: 'ok', url: body.url, engines: [], used_by: [] };
          links.push(peer);
          return respond(peer, 201);
        });
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
  await page.addInitScript((path) => {
    const fetch = window.fetch.bind(window);
    window.pairingPosts = 0;
    window.fetch = (input, options) => {
      if (options?.method === 'POST' && new URL(input, location.href).pathname === path) window.pairingPosts += 1;
      return fetch(input, options);
    };
  }, path);
  const fields = {
    url: page.getByRole('textbox', { name: 'Address of the other instance', exact: true }),
    code: page.getByRole('textbox', { name: 'Pairing code', exact: true }),
    name: page.getByRole('textbox', { name: 'Name for the link', exact: true }),
  };
  const fill = async (draft) => {
    for (const field of ['url', 'name', 'code']) await fields[field].fill(draft[field]);
  };
  const values = async () => Object.fromEntries(await Promise.all(Object.entries(fields).map(async ([key, field]) => [key, await field.inputValue()])));
  const button = page.getByRole('button', { name: 'Link', exact: true });
  const peer = (name) => page.locator('.link-cell .engine-name').filter({ hasText: name });
  return { page, errors, posts, fields, fill, values, button, peer };
}

test('Enter cannot submit while pairing, and success leaves the newer draft focused', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { page, errors, posts, fields, fill, values, button, peer } = await pairingBrowser(t, (attempt, respond, accept) => {
    if (attempt !== 1) return respond({ detail: 'Unexpected second pairing' }, 409);
    started.resolve();
    return release.promise.then(() => accept('First peer'));
  });

  try {
    await page.goto(`${origin}/#/links`);
    await fill(first);
    await button.click();
    await started.promise;
    await fill(second);
    await fields.code.evaluate((field) => field.addEventListener('blur', () => { field.dataset.blurred = 'true'; }, { once: true }));
    await fields.code.press('Enter');
    assert.equal(await page.evaluate(() => window.pairingPosts), 1, 'Enter must share the button’s pending submission');
    assert.equal(await button.isDisabled(), true);

    release.resolve();
    await peer('First peer').waitFor();
    assert.deepEqual(await values(), second);
    assert.equal(await fields.code.evaluate((field) => field === document.activeElement), true);
    assert.equal(await fields.code.getAttribute('data-blurred'), null);
    assert.equal(await button.isEnabled(), true);
    assert.deepEqual(posts, [first]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('a refusal preserves the edited pairing draft for a retry with Enter', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { page, errors, posts, fields, fill, values, button, peer } = await pairingBrowser(t, (attempt, respond, accept) => {
    if (attempt === 2) return accept('Second peer');
    started.resolve();
    return release.promise.then(() => respond({ detail: 'The code was refused' }, 409));
  });

  try {
    await page.goto(`${origin}/#/links`);
    await fill(first);
    await fields.code.press('Enter');
    await started.promise;
    await fill(second);
    release.resolve();

    await page.getByRole('alert').getByText('The code was refused', { exact: true }).waitFor();
    assert.deepEqual(await values(), second);
    assert.equal(await fields.code.evaluate((field) => field === document.activeElement), true);
    assert.equal(await button.isEnabled(), true);

    await fields.code.press('Enter');
    await peer('Second peer').waitFor();
    assert.deepEqual(posts, [first, second]);
    assert.deepEqual(await values(), { url: second.url, code: '', name: '' });
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
