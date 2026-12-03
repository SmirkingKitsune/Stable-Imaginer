import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const now = '2026-11-27T12:00:00Z';
const existing = { id: 'existing', title: 'Existing chat', image_count: 0, created_at: now, updated_at: now };
const created = { ...existing, id: 'created', title: 'New request' };
const conversations = '/v1/conversations';
const prompt = 'Start a new request';
const galleryUrl = `${origin}/#/`;
const chatUrl = `${origin}/#/c/${existing.id}/chat`;
const viewerUrl = `${origin}/#/c/${created.id}`;

async function galleryBrowser(t) {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const finished = Promise.withResolvers();
  const posts = [];
  let message = null;
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents':
      case 'GET /v1/loras': return respond({ items: [] });
      case 'GET /v1/gallery': return respond({ items: message ? [created, existing] : [existing], sources: [] });
      case `POST ${conversations}`: return respond(created, 201);
      case `GET ${conversations}/${existing.id}`: return respond(existing);
      case `GET ${conversations}/${created.id}`:
        finished.resolve(); // The store refetches the new conversation after its turn ends.
        return respond(created);
      case `GET ${conversations}/${existing.id}/messages`: return respond({ items: [], has_more: false });
      case `GET ${conversations}/${created.id}/messages`: return respond({ items: message ? [message] : [], has_more: false });
      case `GET ${conversations}/${existing.id}/artifacts`:
      case `GET ${conversations}/${existing.id}/jobs`:
      case `GET ${conversations}/${created.id}/artifacts`:
      case `GET ${conversations}/${created.id}/jobs`: return respond({ items: [] });
      case `GET ${conversations}/${existing.id}/branches`:
      case `GET ${conversations}/${created.id}/branches`: return respond([]);
      case `GET ${conversations}/${existing.id}/turn`:
      case `GET ${conversations}/${created.id}/turn`: return respond({ running: false });
      case `POST ${conversations}/${created.id}/messages`: {
        const body = request.postDataJSON();
        posts.push(body.content);
        started.resolve();
        return release.promise.then(() => {
          message = {
            id: 'sent-message', conversation_id: created.id, seq: 1, role: 'user', status: 'complete',
            content_text: body.content, attachments: [], created_at: now,
          };
          return route.fulfill({ contentType: 'text/event-stream', body: [
            `id: 1\nevent: message\ndata: ${JSON.stringify({ message })}\n\n`,
            'id: 2\nevent: done\ndata: {"turn_id":"new-turn","finish_reason":"stop"}\n\n',
          ].join('') });
        });
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });

  const tile = (info) => page.getByRole('link', { name: `${info.title}, 0 images`, exact: true });
  const title = (info) => page.locator('.topbar-title').getByText(info.title, { exact: true });
  async function send() {
    await page.goto(galleryUrl);
    await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill(prompt);
    await page.getByRole('button', { name: 'Send', exact: true }).click();
    await started.promise;
  }
  return { page, errors, release, finished, posts, tile, title, send };
}

test('a gallery send finishes in the background after opening an existing chat', { timeout: 20_000 }, async (t) => {
  const { page, errors, release, finished, posts, tile, title, send } = await galleryBrowser(t);
  try {
    await send();
    await tile(existing).click();
    await title(existing).waitFor();
    assert.equal(page.url(), chatUrl);

    release.resolve();
    await finished.promise;
    assert.equal(await page.evaluate(() => location.href), chatUrl, 'the new turn must leave the chosen chat open');
    assert.equal(await title(existing).isVisible(), true);

    await page.getByRole('button', { name: 'Back', exact: true }).click();
    await tile(created).click();
    await page.locator('.thread').getByText(prompt, { exact: true }).waitFor();
    assert.deepEqual(posts, [prompt]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('a gallery send opens the new viewer while the original gallery stays open', { timeout: 20_000 }, async (t) => {
  const { page, errors, release, posts, title, send } = await galleryBrowser(t);
  try {
    await send();
    assert.equal(page.url(), galleryUrl);
    release.resolve();
    await page.waitForURL(viewerUrl);
    await title(created).waitFor();
    assert.deepEqual(posts, [prompt]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('returning to the gallery leaves a previous visit’s send in the background', { timeout: 20_000 }, async (t) => {
  const { page, errors, release, finished, posts, tile, title, send } = await galleryBrowser(t);
  try {
    await send();
    await tile(existing).click();
    await title(existing).waitFor();
    await page.getByRole('button', { name: 'Back', exact: true }).click();
    await tile(existing).waitFor();
    assert.equal(page.url(), galleryUrl);

    release.resolve();
    await finished.promise;
    assert.equal(await page.evaluate(() => location.href), galleryUrl);
    await tile(created).waitFor();
    assert.deepEqual(posts, [prompt]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
