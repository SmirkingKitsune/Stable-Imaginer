import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'image-retry';
const path = `/v1/conversations/${id}`;
const viewer = `${origin}/#/c/${id}`;
const chat = `${viewer}/chat`;
const now = '2026-11-28T12:00:00Z';
const finishedTitle = 'Image retry finished';
const pixel = 'data:image/gif;base64,R0lGODlhAQABAPAAAP///wAAACH5BAAAAAAALAAAAAABAAEAAAICRAEAOw==';
const [a, b, output] = [1, 2, 3].map((n) => ({
  id: `image-${n}`, label: `img-${n}`, conversation_id: id, kind: 'image', source: 'generated',
  width: 128, height: 128, created_at: now, metadata: {}, content_url: pixel,
}));

function message(messageId, seq, role, props) {
  return { id: messageId, seq, conversation_id: id, role,
    status: 'complete', content_text: '', attachments: [], created_at: now, ...props };
}

function imageBranch(name, seq, image) {
  const user = message(`prompt-${name}`, seq, 'user', { content_text: `Prompt ${name}` });
  const call = { id: `tool-${name}`, type: 'function', function: { name: 'generate_image', arguments: '{}' } };
  const assistant = message(`caller-${name}`, seq + 1, 'assistant', { parent_id: user.id, tool_calls: [call] });
  const result = message(`result-${name}`, seq + 2, 'tool', {
    parent_id: assistant.id, tool_call_id: call.id, attachments: [image.id], content_text: '{"status":"ok"}',
  });
  return [user, assistant, result];
}

const messages = [...imageBranch('A', 1, a), ...imageBranch('B', 4, b)];
const oldResult = messages.find((item) => item.id === 'result-A');
const retryPath = `${path}/messages/${oldResult.id}/retry`;
const placeholder = message('retry-result', 7, 'tool', {
  parent_id: oldResult.parent_id, tool_call_id: oldResult.tool_call_id, status: 'streaming',
});
const result = { ...placeholder, status: 'complete', attachments: [output.id], content_text: '{"status":"ok"}' };
const event = (seq, type, data) => `id: ${seq}\nevent: ${type}\ndata: ${JSON.stringify(data)}\n\n`;
const retryEvents = event(1, 'message', { message: placeholder })
  + event(2, 'artifact_created', { artifact: output })
  + event(3, 'message', { message: result })
  + event(4, 'done', { turn_id: 'retry-turn', finish_reason: 'stop' });

function branch(name, leaf_id, latest = false) {
  return { name, leaf_id, latest, kind: 'main', depth: 0, message_count: 3 };
}

async function retryBrowser(t) {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const requests = [];
  let finished = false;
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents':
      case 'GET /v1/loras':
      case `GET ${path}/jobs`: return respond({ items: [] });
      case `GET ${path}`: return respond({ id, title: finished ? finishedTitle : 'Image retry', created_at: now, updated_at: now });
      case `GET ${path}/messages`: return respond({ items: finished ? [...messages, result] : messages });
      case `GET ${path}/artifacts`: return respond({ items: finished ? [a, b, output] : [a, b] });
      case `GET ${path}/branches`: return respond([
        branch('Branch A', oldResult.id), branch('Branch B', 'result-B', !finished),
        ...(finished ? [branch('Retry of A', result.id, true)] : []),
      ]);
      case `GET ${path}/turn`: return respond({ running: false });
      case `POST ${retryPath}`:
        requests.push(pathname);
        started.resolve();
        return release.promise.then(() => {
          finished = true;
          return route.fulfill({ contentType: 'text/event-stream', body: retryEvents });
        });
      default: return respond({ detail: `Unexpected request ${pathname}` }, 404);
    }
  });
  const chooseBranch = (name) => page.locator('.rail-item').filter({ has: page.getByText(name, { exact: true }) }).click();
  const prompt = (name) => page.locator('.thread').getByText(`Prompt ${name}`, { exact: true });
  const image = (item) => page.getByRole('option', { name: item.label, exact: true });
  const figure = (item) => page.locator('.thread').getByRole('img', { name: item.label, exact: true });
  const done = page.locator('.topbar-title').getByText(finishedTitle, { exact: true });
  return { page, errors, started, release, requests, chooseBranch, prompt, image, figure, done };
}

test('a retry of image A finishes in the background after picking image B', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, requests, image, done, prompt, figure } = await retryBrowser(t);
  const stage = page.locator('.stage-row > .stage').first();
  try {
    await page.goto(`${viewer}/${a.label}`);
    await page.getByRole('button', { name: 'Retry', exact: true }).click();
    await started.promise;

    await image(b).click();
    assert.equal(page.url(), `${viewer}/${b.label}`);
    assert.equal(await image(b).getAttribute('aria-selected'), 'true');
    release.resolve();
    await done.waitFor();

    assert.equal(page.url(), `${viewer}/${b.label}`);
    assert.equal(await stage.locator('.zoom-pic:not(.under)').getAttribute('alt'), b.label);
    assert.equal(await image(b).getAttribute('aria-selected'), 'true');
    await image(output).waitFor();
    assert.equal(await image(output).getAttribute('aria-selected'), 'false');

    await image(output).click();
    await page.getByRole('button', { name: 'Conversation', exact: true }).click();
    await prompt('A').waitFor();
    await figure(output).waitFor();
    assert.deepEqual(requests, [retryPath]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('a retry on branch A finishes in the background after switching to branch B', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, requests, chooseBranch, prompt, figure, done } = await retryBrowser(t);
  try {
    await page.goto(chat);
    await chooseBranch('Branch A');
    await prompt('A').waitFor();
    await page.locator('.thread .fig-frame').hover();
    await page.getByRole('button', { name: 'Retry', exact: true }).click();
    await started.promise;

    await chooseBranch('Branch B');
    await prompt('B').waitFor();
    release.resolve();
    await done.waitFor();

    assert.equal(await prompt('B').isVisible(), true);
    assert.equal(await figure(output).count(), 0);
    await chooseBranch('Retry of A');
    await prompt('A').waitFor();
    await figure(output).waitFor();
    assert.deepEqual(requests, [retryPath]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('Retry from the viewer still opens the new attempt when the image stays selected', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, prompt, figure } = await retryBrowser(t);
  await page.addInitScript((path) => {
    const fetchOriginal = window.fetch;
    window.fetch = async (url, options) => {
      const response = await fetchOriginal(url, options);
      if (new URL(url, location.href).pathname !== path) return response;
      // Let the viewer receive the headers and navigate before delivering any turn events.
      const stream = response.body.pipeThrough(new TransformStream({
        start: () => new Promise((resolve) => window.addEventListener('hashchange', resolve, { once: true })),
      }));
      return new Response(stream, { status: response.status, headers: response.headers });
    };
  }, retryPath);
  try {
    await page.goto(`${viewer}/${a.label}`);
    await page.getByRole('button', { name: 'Retry', exact: true }).click();
    await started.promise;
    release.resolve();

    await page.waitForURL(chat);
    await prompt('A').waitFor();
    await figure(output).waitFor();
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
