import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const alpha = 'engine-a';
const beta = 'engine-b';
const oldAlpha = 'Stale output from engine A';
const newAlpha = 'Current output from engine A';
const betaLog = 'Current output from engine B';
const at = '2026-11-27T12:00:00Z';
const line = (text) => ({ at, text, error: false });

async function engineLogs(t) {
  const alphaStarted = Promise.withResolvers();
  const releaseAlpha = Promise.withResolvers();
  t.after(() => releaseAlpha.resolve());
  let alphaReads = 0;
  const engines = [alpha, beta].map((name) => ({
    name, type: 'llamacpp', kind: 'llm', enabled: true, status: 'down', launchable: true,
    host: '127.0.0.1', port: 8080, capabilities: [], default_for: [], files: [],
  }));
  const { page, errors } = await openBrowser(t, (_request, { pathname }, respond) => {
    switch (pathname) {
      case '/v1/backends': return respond([]);
      case '/v1/agents': return respond({ items: [] });
      case '/v1/hub/downloads': return respond([]);
      case '/v1/engines': return respond(engines);
      case `/v1/engines/${beta}/log`: return respond([line(betaLog)]);
      case `/v1/engines/${alpha}/log`:
        if (++alphaReads !== 1) return respond([line(newAlpha)]);
        alphaStarted.resolve();
        return releaseAlpha.promise.then(() => respond([line(oldAlpha)]));
      default: return respond({ detail: `Unexpected request ${pathname}` }, 404);
    }
  });

  await page.addInitScript((firstEngine) => {
    const original = window.fetch.bind(window);
    const encoder = new TextEncoder();
    const logs = [];
    const streams = [];
    const live = new Map();
    window.engineFixture = {
      logs, streams,
      publish(engine, line) {
        const bytes = encoder.encode(`event: line\ndata: ${JSON.stringify(line)}\n\n`);
        for (const [entry, output] of live) if (entry.engine === engine) output.enqueue(bytes);
      },
    };
    window.fetch = async (input, options) => {
      const match = new URL(input, location.href).pathname.match(/^\/v1\/engines\/([^/]+)\/(log|events)$/);
      if (!match) return original(input, options);
      const [, engine, kind] = match;
      const signal = options?.signal;
      const entry = { engine, aborted: !!signal?.aborted, delivered: false };
      signal?.addEventListener('abort', () => {
        entry.aborted = true;
        const output = live.get(entry);
        if (output) {
          live.delete(entry);
          output.error(new DOMException('Aborted', 'AbortError'));
        }
      }, { once: true });
      if (kind === 'events') {
        streams.push(entry);
        if (entry.aborted) throw new DOMException('Aborted', 'AbortError');
        return new Response(new ReadableStream({
          start(output) { live.set(entry, output); },
          cancel() { live.delete(entry); },
        }), { headers: { 'Content-Type': 'text/event-stream' } });
      }
      const delayed = engine === firstEngine && !logs.some((log) => log.engine === engine);
      logs.push(entry);
      if (!delayed) return original(input, options);
      // Simulate a response already on its way back to the client. Record the abort,
      // then allow this one response to arrive anyway so the ownership check is tested.
      const response = await original(input, { ...options, signal: undefined });
      const json = response.json.bind(response);
      response.json = async () => {
        const value = await json();
        setTimeout(() => { entry.delivered = true; });
        return value;
      };
      return response;
    };
  }, alpha);

  await page.goto(`${origin}/#/engines/${alpha}`);
  await alphaStarted.promise;
  const log = page.getByRole('log', { name: 'Startup log' });
  const select = (name) => page.locator('.engines-rail .rail-item').filter({ hasText: name }).click();
  const waitForStream = (name) => page.waitForFunction((engine) =>
    window.engineFixture.streams.some((entry) => entry.engine === engine && !entry.aborted), name);
  async function deliverOldAlpha() {
    releaseAlpha.resolve();
    await page.waitForFunction(() => window.engineFixture.logs[0].delivered);
  }
  return { page, errors, log, select, waitForStream, deliverOldAlpha };
}

test('a late engine A log response cannot overwrite engine B', { timeout: 20_000 }, async (t) => {
  const { page, errors, log, select, waitForStream, deliverOldAlpha } = await engineLogs(t);
  await select(beta);
  await log.getByText(betaLog).waitFor();
  await waitForStream(beta);

  await deliverOldAlpha();
  assert.equal(await log.getByText(betaLog).count(), 1);
  assert.equal(await log.getByText(oldAlpha).count(), 0);
  assert.equal(await page.evaluate(() => window.engineFixture.logs[0].aborted), true);
  assert.deepEqual(await page.evaluate(() => window.engineFixture.streams.map((entry) => entry.engine)), [beta]);
  assert.deepEqual(errors, []);
});

test('switching A to B to A keeps only the latest selection and cancels B’s live stream', { timeout: 20_000 }, async (t) => {
  const { page, errors, log, select, waitForStream, deliverOldAlpha } = await engineLogs(t);
  await select(beta);
  await log.getByText(betaLog).waitFor();
  await waitForStream(beta);

  await select(alpha);
  await log.getByText(newAlpha).waitFor();
  await waitForStream(alpha);
  await deliverOldAlpha();
  assert.equal(await log.getByText(newAlpha).count(), 1);
  assert.equal(await log.getByText(oldAlpha).count(), 0);
  assert.equal(await log.getByText(betaLog).count(), 0);
  assert.deepEqual(await page.evaluate(() => window.engineFixture.streams.map(({ engine, aborted }) => [engine, aborted])),
    [[beta, true], [alpha, false]]);

  const liveText = 'Live output from the new engine A selection';
  await page.evaluate(({ engine, output }) => window.engineFixture.publish(engine, output), { engine: alpha, output: line(liveText) });
  await log.getByText(liveText).waitFor();
  await page.evaluate(() => { location.hash = '#/agents'; });
  await page.waitForFunction(() => window.engineFixture.streams.every((entry) => entry.aborted));
  assert.deepEqual(errors, []);
});
