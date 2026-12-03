import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'draft-test';
const path = `/v1/conversations/${id}`;
const chat = `#/c/${id}/chat`;
const now = '2026-11-27T12:00:00Z';
const info = { id, title: 'Prompt draft', created_at: now, updated_at: now };
const pixel = Buffer.from('R0lGODlhAQABAPAAAP///wAAACH5BAAAAAAALAAAAAABAAEAAAICRAEAOw==', 'base64');

async function conversationBrowser(t, handlePost, { readBackends = (respond) => respond([]) } = {}) {
  const uploads = [];
  const browser = await openBrowser(t, (request, { pathname }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return readBackends(respond);
      case 'GET /v1/agents':
      case 'GET /v1/loras': return respond({ items: [] });
      case 'GET /v1/artifact-library':
      case 'GET /v1/gallery': return respond({ items: [], sources: [] });
      case `GET ${path}`: return respond(info);
      case `GET ${path}/messages`: return respond({ items: [], has_more: false });
      case `GET ${path}/artifacts`:
      case `GET ${path}/jobs`: return respond({ items: [] });
      case `GET ${path}/branches`: return respond([]);
      case `GET ${path}/turn`: return respond({ running: false });
      case `POST ${path}/artifacts`: {
        const label = `img-${uploads.length + 1}`;
        uploads.push(label);
        return respond({
          id: label, label, kind: 'image', source: 'upload', created_at: now,
          content_url: `data:image/gif;base64,${pixel.toString('base64')}`,
        });
      }
      case `POST ${path}/messages`: return handlePost(request.postDataJSON(), respond, route);
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
  return { ...browser, uploads };
}

function accept(route, body, sequence) {
  const message = {
    id: `message-${sequence}`, conversation_id: id, seq: sequence,
    parent_id: body.parent_id ?? null, role: 'user', status: 'complete', content_text: body.content,
    attachments: body.attachments, created_at: now,
  };
  return route.fulfill({ contentType: 'text/event-stream', body: [
    `id: 1\nevent: message\ndata: ${JSON.stringify({ message })}\n\n`,
    `id: 2\nevent: done\ndata: ${JSON.stringify({ turn_id: `turn-${sequence}`, finish_reason: 'stop' })}\n\n`,
  ].join('') });
}

const attach = (page, name) => page.locator('.pbar-wrap input[type=file]').setInputFiles({
  name: `${name}.gif`, mimeType: 'image/gif', buffer: pixel,
});

test('a backend poll leaves CFG scale focused and commits the edit once on blur', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const sent = Promise.withResolvers();
  let reads = 0;
  const engine = {
    name: 'Image engine', kind: 'image', enabled: true, default_for: ['t2i'], capabilities: [],
    status: 'ok', image_defaults: { cfg_scale: 3 },
  };
  const updated = { ...engine, status: 'degraded', detail: 'Options refreshed', image_defaults: { cfg_scale: 5 } };
  const refreshedAgain = { ...updated, detail: 'Another poll arrived', image_defaults: { cfg_scale: 6 } };
  const { page, errors } = await conversationBrowser(t, (body, _respond, route) => {
    sent.resolve(body);
    return accept(route, body, 1);
  }, {
    readBackends(respond) {
      if (++reads === 1) return respond([engine]);
      if (reads > 2) return respond([refreshedAgain]);
      started.resolve();
      return release.promise.then(() => respond([updated]));
    },
  });
  await page.addInitScript(() => {
    const setItem = Storage.prototype.setItem;
    window.cfgCommits = [];
    Storage.prototype.setItem = function (key, value) {
      if (this === localStorage && key === 'imaginer.imageOptions') window.cfgCommits.push(JSON.parse(value).cfg_scale);
      return setItem.call(this, key, value);
    };
  });
  const cfg = page.getByRole('spinbutton', { name: 'CFG scale', exact: true });
  const commits = () => page.evaluate(() => window.cfgCommits);
  try {
    await page.clock.install();
    await page.goto(`${origin}/${chat}`);
    await page.getByRole('button', { name: 'Quick options', exact: true }).click();
    await page.getByText('Image engine 3.0', { exact: true }).waitFor();
    await page.clock.runFor(30_000);
    await started.promise;

    await cfg.fill('7.5');
    await cfg.evaluate((input) => { input.dataset.testInput = 'original'; });
    release.resolve();
    await page.locator('.topbar').getByRole('button', { name: /Options refreshed/ }).waitFor();
    assert.equal(await cfg.evaluate((input) => input === document.activeElement), true);
    assert.equal(await cfg.inputValue(), '7.5');
    assert.equal(await cfg.getAttribute('data-test-input'), 'original');
    assert.deepEqual(await commits(), []);

    await cfg.blur();
    await page.getByText('Image engine 5.0', { exact: true }).waitFor();
    assert.equal(await cfg.inputValue(), '7.5');
    assert.deepEqual(await commits(), [7.5]);
    await cfg.focus();
    await page.clock.runFor(30_000);
    await page.locator('.topbar').getByRole('button', { name: /Another poll arrived/ }).waitFor();
    await cfg.blur();
    await page.getByText('Image engine 6.0', { exact: true }).waitFor();
    assert.deepEqual(await commits(), [7.5]);

    await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill('Use the CFG I set');
    await page.getByRole('button', { name: 'Send', exact: true }).click();
    assert.equal((await sent.promise).image_options.cfg_scale, 7.5);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('an accepted message leaves the follow-up prompt and image in the draft', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const sent = [];
  const { page, errors } = await conversationBrowser(t, (body, _respond, route) => {
    sent.push(body);
    const sequence = sent.length;
    if (sequence === 1) {
      started.resolve();
      return release.promise.then(() => accept(route, body, sequence));
    }
    return accept(route, body, sequence);
  });
  const first = 'The first prompt';
  const followUp = 'The follow-up prompt';
  try {
    await page.goto(`${origin}/${chat}`);
    const prompt = page.getByRole('textbox', { name: 'Prompt', exact: true });
    const send = page.getByRole('button', { name: 'Send', exact: true });
    await prompt.fill(first);
    await attach(page, 'original');
    await send.click();
    await started.promise;

    await prompt.fill(followUp);
    await attach(page, 'follow-up');
    await page.getByRole('button', { name: 'Remove follow-up', exact: true }).waitFor();
    assert.deepEqual(sent.map(({ content, attachments }) => ({ content, attachments })), [
      { content: first, attachments: ['img-1'] },
    ]);

    release.resolve();
    await page.getByText(first, { exact: true }).waitFor();
    await page.getByRole('button', { name: 'Remove original', exact: true }).waitFor({ state: 'hidden' });
    assert.equal(await prompt.textContent(), followUp);
    assert.equal(await page.getByRole('button', { name: 'Remove follow-up', exact: true }).count(), 1);

    await send.click();
    await page.getByRole('button', { name: 'Remove follow-up', exact: true }).waitFor({ state: 'hidden' });
    await page.getByText(followUp, { exact: true }).waitFor();
    assert.equal(await prompt.textContent(), '');
    assert.deepEqual(sent.map(({ content, attachments }) => ({ content, attachments })), [
      { content: first, attachments: ['img-1'] }, { content: followUp, attachments: ['img-2'] },
    ]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('a remounted composer retries a refused message with the same uploaded artifact', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const sent = [];
  const { page, errors, uploads } = await conversationBrowser(t, (body, respond, route) => {
    sent.push(body);
    if (sent.length === 1) {
      started.resolve();
      return release.promise.then(() => respond({ detail: 'The message was refused' }, 503));
    }
    return accept(route, body, sent.length);
  });
  const text = 'Keep this prompt if sending fails';
  try {
    await page.goto(`${origin}/${chat}`);
    const prompt = page.getByRole('textbox', { name: 'Prompt', exact: true });
    const send = page.getByRole('button', { name: 'Send', exact: true });
    const attachment = page.getByRole('button', { name: 'Remove retained', exact: true });
    await prompt.fill(text);
    await attach(page, 'retained');
    await send.click();
    await started.promise;

    await page.evaluate(() => { location.hash = '#/artifacts'; });
    await prompt.waitFor({ state: 'detached' });
    await page.evaluate((hash) => { location.hash = hash; }, chat);
    await prompt.waitFor();
    await attachment.waitFor();
    assert.equal(await send.isDisabled(), true);
    await prompt.press('Enter');

    release.resolve();
    await page.getByText('The message was refused', { exact: true }).waitFor();
    assert.equal(await prompt.textContent(), text);
    assert.equal(await attachment.count(), 1);
    assert.equal(sent.length, 1);
    await send.click();
    await attachment.waitFor({ state: 'hidden' });
    await page.getByText(text, { exact: true }).waitFor();
    assert.equal(await prompt.textContent(), '');
    assert.deepEqual(sent.map(({ content, attachments }) => ({ content, attachments })), [
      { content: text, attachments: ['img-1'] }, { content: text, attachments: ['img-1'] },
    ]);
    assert.deepEqual(uploads, ['img-1']);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
