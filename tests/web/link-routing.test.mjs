import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const a = { peer: 'peer-a', engine: 'Image A', kind: 'image', tasks: ['t2i', 'edit'] };
const b = { peer: 'peer-b', engine: 'Image B', kind: 'image', tasks: ['t2i', 'edit'] };
const chat = { peer: 'peer-chat', engine: 'Remote chat', kind: 'llm', tasks: ['chat'] };
const remote = [a, b, chat];
const usePath = (route) => `/v1/links/${route.peer}/use`;
const body = ({ engine, tasks }) => ({ engine, tasks });

test('the newer linked image choice owns generation and editing after reload', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const writes = [];
  const savedRoutes = { t2i: 'Local image', edit: 'Local image', chat: 'Local chat' };
  const configured = new Map([['Local image', 'image'], ['Local chat', 'llm']]);
  const engines = () => [...configured].map(([name, kind]) => ({
    name, kind, type: name.startsWith('Local') ? 'diffusers' : 'linked', enabled: true, status: 'ok',
    launchable: false, capabilities: [], files: [],
    default_for: Object.keys(savedRoutes).filter((task) => savedRoutes[task] === name),
  }));
  const overview = {
    enabled: true, instance_id: 'local-fixture', name: 'Local instance', discovery: false, share: {}, gallery: 'read',
    links: remote.map(({ peer, engine, kind }) => ({
      id: peer, name: peer, peer_name: peer, status: 'ok', url: `http://${peer}.test:8700`, used_by: [],
      engines: [{ name: engine, kind, availability: { state: 'ready' } }],
    })),
  };
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/links/discovered':
      case 'GET /v1/hub/downloads': return respond([]);
      case 'GET /v1/agents':
      case 'GET /v1/loras': return respond({ items: [] });
      case 'GET /v1/backends':
      case 'GET /v1/engines': return respond(engines());
      case 'GET /v1/links': return respond(overview);
    }
    const route = remote.find((item) => usePath(item) === pathname);
    if (route && request.method() === 'POST') {
      const { engine, tasks } = request.postDataJSON();
      writes.push({ engine, tasks });
      const save = () => {
        configured.set(engine, route.kind);
        for (const task of tasks) savedRoutes[task] = engine;
        return respond(overview);
      };
      if (route !== a) return save();
      started.resolve();
      // The first peer check is still in flight, so A has yet to persist its routes.
      return release.promise.then(save);
    }
    return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
  });
  const choose = (route) => page.locator('.shared-row').filter({ hasText: route.engine }).getByRole('button', {
    name: route.kind === 'llm' ? 'Use for chat' : 'Use for images', exact: true,
  }).click();
  const status = (label) => page.locator('.topbar .status-btn').getByText(label, { exact: true });
  const routing = (task) => page.locator('.routing-row').filter({ has: page.getByText(task, { exact: true }) }).locator('span').last();

  try {
    await page.goto(`${origin}/#/links`);
    const saved = [a, b].map((route) => page.waitForResponse((response) =>
      response.url() === `${origin}${usePath(route)}` && response.request().method() === 'POST'));
    await choose(a);
    await started.promise;
    await choose(b);
    await choose(chat);
    await status(`chat · ${chat.engine}`).waitFor();
    const whileAHeld = writes.slice();

    release.resolve();
    await Promise.all(saved);
    await page.goto(`${origin}/#/engines`);
    await page.reload();
    assert.equal(await routing('t2i').textContent(), b.engine);
    assert.equal(await routing('edit').textContent(), b.engine);
    assert.equal(await routing('chat').textContent(), chat.engine);
    assert.deepEqual(whileAHeld, [body(a), body(chat)]);
    assert.deepEqual(writes, [body(a), body(chat), body(b)]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
