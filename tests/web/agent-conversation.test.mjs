import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const agent = {
  id: 'ready-agent', name: 'Ready agent', own_files: false, ready: true, missing: [], problems: [], tags: [],
  portrait: { monogram: 'R', images: [] }, files: [], tool_list: [], sampling: {}, engine_sampling: {},
  system_prompt: '', default_system_prompt: '', notes: '',
  use: { engine: 'chat-engine', runs_it: true, running: true, status: 'ok', launchable: true },
};
const now = '2026-11-28T12:00:00Z';
const existing = { id: 'existing', title: 'Existing chat', image_count: 0, created_at: now, updated_at: now };
const conversationPath = '/v1/conversations';
const title = 'Untitled';
const agentUrl = `${origin}/#/agents/${agent.id}`;
const chatUrl = (id) => `${origin}/#/c/${id}/chat`;
const expectedRequest = { title: null, metadata: { agent: agent.id } };

async function agentBrowser(t, { holdGallery = false } = {}) {
  const creationStarted = Promise.withResolvers();
  const releaseCreation = Promise.withResolvers();
  const galleryStarted = Promise.withResolvers();
  const releaseGallery = Promise.withResolvers();
  const chats = new Map([[existing.id, existing]]);
  const posts = [];
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond) => {
    const method = request.method();
    switch (`${method} ${pathname}`) {
      case 'GET /v1/backends':
      case 'GET /v1/hub/downloads': return respond([]);
      case 'GET /v1/loras': return respond({ items: [] });
      case 'GET /v1/agents': return respond({ items: [agent], engines: [] });
      case `GET /v1/agents/${agent.id}`: return respond(agent);
      case 'GET /v1/gallery': {
        const snapshot = { items: [...chats.values()], sources: [] };
        if (!holdGallery || chats.size === 1) return respond(snapshot);
        galleryStarted.resolve();
        return releaseGallery.promise.then(() => respond(snapshot));
      }
      case `POST ${conversationPath}`: {
        const fields = request.postDataJSON();
        const index = posts.push(fields);
        creationStarted.resolve();
        return releaseCreation.promise.then(() => {
          const chat = { ...existing, id: `new-${index}`, title: fields.title, metadata: fields.metadata };
          chats.set(chat.id, chat);
          return respond(chat, 201);
        });
      }
    }
    const [, id, section] = pathname.match(/^\/v1\/conversations\/([^/]+)(?:\/(\w+))?$/) ?? [];
    if (method === 'GET' && chats.has(id)) {
      if (!section) return respond(chats.get(id));
      if (section === 'branches') return respond([]);
      if (section === 'turn') return respond({ running: false });
      if (['messages', 'jobs', 'artifacts'].includes(section)) return respond({ items: [] });
    }
    return respond({ detail: `Unexpected request ${method} ${pathname}` }, 404);
  });
  await page.addInitScript((path) => {
    const fetchOriginal = window.fetch;
    const creation = { sent: 0, rendered: 0 };
    window.chatCreation = creation;
    window.fetch = async (url, options) => {
      if (options?.method !== 'POST' || new URL(url, location.href).pathname !== path) return fetchOriginal(url, options);
      creation.sent += 1;
      const response = await fetchOriginal(url, options);
      const json = response.json.bind(response);
      response.json = async () => {
        const value = await json();
        setTimeout(() => { creation.rendered += 1; });
        return value;
      };
      return response;
    };
  }, conversationPath);
  const button = page.getByRole('button', { name: 'New conversation', exact: true });
  const prompt = page.locator('.screen.conversation').getByRole('textbox', { name: 'Prompt', exact: true });
  const tile = (name) => page.getByRole('link', { name: `${name}, 0 images`, exact: true });
  return { page, errors, posts, button, prompt, tile, creationStarted, releaseCreation, galleryStarted, releaseGallery };
}

test('a double-click creates one agent chat without taking focus from the chat opened next', { timeout: 20_000 }, async (t) => {
  const browser = await agentBrowser(t, { holdGallery: true });
  const { page, errors, posts, button, prompt, tile, creationStarted, releaseCreation, galleryStarted, releaseGallery } = browser;
  const draft = 'Keep typing in the existing chat';
  try {
    await page.goto(`${origin}/#/`);
    await tile(existing.title).waitFor();
    await page.goto(agentUrl);
    await button.dblclick();
    await creationStarted.promise;

    await page.goBack();
    await tile(existing.title).click();
    await page.locator('.topbar-title').getByText(existing.title, { exact: true }).waitFor();
    await prompt.fill(draft);
    assert.equal(await prompt.evaluate((el) => document.activeElement === el), true);
    releaseCreation.resolve();
    await page.waitForFunction(() => window.chatCreation.sent > 0 && window.chatCreation.rendered === window.chatCreation.sent);

    assert.equal(page.url(), chatUrl(existing.id), 'the completed creation must leave the existing chat open');
    assert.equal(await prompt.evaluate((el) => document.activeElement === el), true);
    assert.equal(await prompt.innerText(), draft);
    assert.deepEqual(posts, [expectedRequest]);

    await page.getByRole('button', { name: 'Back', exact: true }).click();
    await galleryStarted.promise;
    await tile(title).waitFor();
    assert.equal(await tile(title).count(), 1);
    assert.equal(await tile(title).getAttribute('href'), '#/c/new-1/chat');
    assert.deepEqual(errors, []);
  } finally {
    releaseCreation.resolve();
    releaseGallery.resolve();
  }
});

test('staying on the agent card opens the new conversation with its prompt focused', { timeout: 20_000 }, async (t) => {
  const { page, errors, posts, button, prompt, creationStarted, releaseCreation } = await agentBrowser(t);
  try {
    await page.goto(agentUrl);
    await button.click();
    await creationStarted.promise;
    releaseCreation.resolve();

    await page.waitForURL(chatUrl('new-1'));
    await prompt.waitFor();
    await page.waitForFunction(() => document.activeElement?.getAttribute('aria-label') === 'Prompt');
    assert.deepEqual(posts, [expectedRequest]);
    assert.deepEqual(errors, []);
  } finally {
    releaseCreation.resolve();
  }
});
