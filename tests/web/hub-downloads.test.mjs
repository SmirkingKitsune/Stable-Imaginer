import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'download-model';
const key = 't5xxl';
const repo = 'test/encoder';
const variant = 'encoder.gguf';
const installedPath = `/weights/${repo}/${variant}`;
const main = { id: 'diffusion_model', flag: '--diffusion-model', what: 'Diffusion model', required: true, sources: [] };
const encoder = { id: key, flag: '--t5xxl', what: 'Text encoder', required: true, sources: [`${repo}/${variant}`] };
const family = { id: 'example', name: 'Example family', slots: [main, encoder], defaults: {}, capabilities: ['t2i'] };

// Feed real ReadableStreams to the page's fetch-based SSE client, independently per tab.
function downloadEvents(page) {
  return page.addInitScript(() => {
    const original = window.fetch.bind(window);
    const encoder = new TextEncoder();
    const streams = new Set();
    window.downloadFixture = {
      connections: 0,
      publish(job) {
        const frame = encoder.encode(`event: download\ndata: ${JSON.stringify(job)}\n\n`);
        for (const stream of streams) stream.enqueue(frame);
      },
      disconnect() {
        for (const stream of streams) stream.error(new Error('Connection lost'));
        streams.clear();
      },
    };
    window.fetch = async (input, options) => {
      if (new URL(input, location.href).pathname !== '/v1/hub/events') return original(input, options);
      window.downloadFixture.connections += 1;
      let controller;
      const stream = new ReadableStream({
        start(output) { controller = output; streams.add(output); },
        cancel() { streams.delete(controller); },
      });
      options?.signal?.addEventListener('abort', () => {
        if (streams.delete(controller)) controller.error(new DOMException('Aborted', 'AbortError'));
      }, { once: true });
      return new Response(stream, { headers: { 'Content-Type': 'text/event-stream' } });
    };
  });
}

async function fixture(t) {
  let job = null;
  let installed = false;
  const creates = [];
  const { page, newPage, errors } = await openBrowser(t, (request, { pathname }, respond) => {
    const card = {
      id, name: 'Example model', family: family.id, family_name: family.name, main_file: '/weights/main.gguf',
      components: family.slots.map(({ id: slot, ...fields }) => ({
        ...fields, slot, shared_with: [],
        path: slot === main.id ? '/weights/main.gguf' : installed ? installedPath : null,
      })),
      ready: installed, missing: installed ? [] : [key], problems: [], warnings: [], engines: [], tags: [],
      capabilities: ['t2i'], detected: [], defaults: {}, presets: {},
      launch: { model_args: {}, extra_args: [] }, recent_images: [],
    };
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/models': return respond({ items: [card], families: [family], components: [], engines: [] });
      case `GET /v1/models/families/${family.id}`: return respond(family);
      case `GET /v1/models/${id}`: return respond(card);
      case 'GET /v1/hub/repo':
        return respond({ id: repo, roles: [], variants: [{ id: variant, name: variant, size_bytes: 100 }] });
      case 'GET /v1/hub/downloads': return respond(job ? [job] : []);
      case 'POST /v1/hub/downloads':
        creates.push(request.postDataJSON());
        job = { id: 'download-1', repo, target: installedPath, label: variant, assign: [`model:${id}.${key}`],
          state: 'running', total_bytes: 100, done_bytes: 40, started_at: '2026-11-27T12:00:00Z' };
        return respond(job, 202);
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
  await downloadEvents(page);
  const otherTab = await newPage();
  await downloadEvents(otherTab);
  const url = `${origin}/#/models/${id}`;
  await page.goto(url);
  await page.locator('#mc-files .mc-fix').getByRole('button', { name: 'Download', exact: true }).waitFor();
  await otherTab.goto(url);
  await Promise.all([
    otherTab.waitForResponse((response) => response.url().endsWith('/v1/hub/downloads')
      && response.request().method() === 'POST'),
    otherTab.locator('#mc-files .mc-fix').getByRole('button', { name: 'Download', exact: true }).click(),
  ]);
  assert.deepEqual(creates, [{ repo, variant, model: id, key }]);
  const publish = () => page.evaluate((value) => window.downloadFixture.publish(value), job);
  await publish();

  return {
    page, errors,
    async finish({ publishEvent = true } = {}) {
      installed = true;
      job = { ...job, state: 'succeeded', done_bytes: job.total_bytes, finished_at: '2026-11-27T12:00:01Z' };
      if (publishEvent) await publish();
    },
  };
}

test('an open model card follows a component download started in another tab', { timeout: 20_000 }, async (t) => {
  const { page, errors, finish } = await fixture(t);
  await page.locator('#mc-files').getByText('↓ 40%', { exact: true }).waitFor({ timeout: 5_000 });
  await finish();
  await page.locator('#mc-files').getByText(variant, { exact: true }).waitFor();
  assert.equal(await page.locator('#mc-files .mc-file').filter({ hasText: variant }).count(), 1);
  assert.deepEqual(errors, []);
});

test('an open model card reconciles a download that finished while disconnected', { timeout: 20_000 }, async (t) => {
  const { page, errors, finish } = await fixture(t);
  await page.locator('#mc-files').getByText('↓ 40%', { exact: true }).waitFor();
  await page.evaluate(() => window.downloadFixture.disconnect());
  await finish({ publishEvent: false });

  await page.waitForFunction(() => window.downloadFixture.connections === 2);
  const file = page.locator('#mc-files .mc-file').filter({ hasText: variant });
  await file.getByText(variant, { exact: true }).waitFor();
  assert.equal(await page.locator('#mc-files').getByText('↓ 40%', { exact: true }).count(), 0);
  assert.deepEqual(errors, []);
});
