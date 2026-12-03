import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const name = 'local-chat';
const path = `/v1/engines/${name}`;
const otherName = 'other-chat';
const otherPath = `/v1/engines/${otherName}`;
const hostPatch = { host: 'localhost' };
const portPatch = { port: 8081 };

test('Its model card survives a delayed edit card assignment and reload', { timeout: 20_000 }, async (t) => {
  const main = { id: 'main-card', name: 'Main model', family: 'base', ready: true, engines: [] };
  const edit = { ...main, id: 'edit-card', name: 'Dedicated edit model', family: 'edit' };
  let engine = {
    name: 'local-image', type: 'sdcpp', enabled: true, status: 'down', launchable: true,
    model_card: main.id, edit_card: null, host: '127.0.0.1', port: 8080, capabilities: [], default_for: [], files: [],
  };
  const enginePath = `/v1/engines/${engine.name}`;
  const usePath = `/v1/models/${edit.id}/use`;
  const assigning = Promise.withResolvers();
  const releaseAssignment = Promise.withResolvers();
  const clearing = Promise.withResolvers();
  const releaseClear = Promise.withResolvers();
  const writes = [];
  let assignmentReleased = false;
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends':
      case 'GET /v1/hub/downloads':
      case `GET ${enginePath}/log`: return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/models': return respond({ items: [main, edit], families: [{ id: 'base' }, { id: 'edit', edit: true }] });
      case 'GET /v1/engines': return respond([engine]);
      case `GET ${enginePath}`: return respond(engine);
      case 'GET /v1/hub/events':
      case `GET ${enginePath}/events`: return route.fulfill({ contentType: 'text/event-stream', body: '' });
      case `POST ${usePath}`:
        writes.push(request.postDataJSON());
        engine = { ...engine, edit_card: edit.id };
        assigning.resolve();
        return releaseAssignment.promise.then(() => {
          assignmentReleased = true;
          return respond(edit);
        });
      case `PATCH ${enginePath}`: {
        const fields = request.postDataJSON();
        writes.push(fields);
        clearing.resolve(assignmentReleased);
        return releaseClear.promise.then(() => {
          engine = { ...engine, edit_card: fields.edit_card || null };
          return respond(engine);
        });
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
  const selector = page.getByRole('combobox', { name: 'Edit card', exact: true });
  try {
    await page.goto(`${origin}/#/engines/${engine.name}`);
    await selector.selectOption(edit.id);
    await assigning.promise;
    await selector.selectOption({ label: 'Its model card' });
    assert.equal(await selector.inputValue(), '');

    releaseAssignment.resolve();
    await page.locator('.edit-card').getByText(/^An edit restarts/).waitFor();
    assert.equal(await selector.inputValue(), '', 'the first response must leave Its model card selected');
    assert.equal(await clearing.promise, true, 'clearing waits for the assignment response');
    releaseClear.resolve();
    await page.locator('.toast').getByText(`${engine.name} edits with its model card`, { exact: true }).waitFor();
    assert.equal(await selector.inputValue(), '');

    await page.reload();
    await selector.getByRole('option', { name: edit.name, exact: true }).waitFor({ state: 'attached' });
    assert.equal(await selector.inputValue(), '');
    assert.deepEqual(writes, [{ engine: engine.name, role: 'edit' }, { edit_card: '' }]);
    assert.deepEqual(errors, []);
  } finally {
    releaseAssignment.resolve();
    releaseClear.resolve();
  }
});

async function engineSettings(t, patchEngine, readEngines = (engines, respond) => respond(engines)) {
  const engine = {
    name, type: 'llamacpp', kind: 'llm', enabled: true, status: 'down', launchable: true,
    host: '127.0.0.1', port: 8080, capabilities: [], default_for: [], files: [],
  };
  const engines = new Map([[name, engine], [otherName, { ...engine, name: otherName, port: 9090 }]]);
  const patches = [];
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends':
      case 'GET /v1/hub/downloads':
      case `GET ${otherPath}/log`:
      case `GET ${path}/log`: return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/engines': return readEngines([...engines.values()], respond);
      case 'GET /v1/hub/events':
      case `GET ${otherPath}/events`:
      case `GET ${path}/events`: return route.fulfill({ contentType: 'text/event-stream', body: '' });
      case `PATCH ${otherPath}`:
      case `PATCH ${path}`: {
        const engineName = pathname.split('/').at(-1);
        const patch = request.postDataJSON();
        patches.push({ name: engineName, patch });
        return patchEngine(patch, respond, (fields) => {
          const updated = { ...engines.get(engineName), ...fields };
          engines.set(engineName, updated);
          return respond(updated);
        }, engineName);
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
  await page.goto(`${origin}/#/engines/${name}`);
  return {
    page, errors, patches,
    host: page.getByRole('textbox', { name: 'Host', exact: true }),
    port: page.getByRole('spinbutton', { name: 'Port', exact: true }),
    select: (engineName) => page.locator('.engines-rail .rail-item').filter({ hasText: engineName }).click(),
  };
}

function waitForSave(page, enginePath, field) {
  return page.waitForResponse((response) => response.url() === `${origin}${enginePath}`
    && response.request().method() === 'PATCH' && field in response.request().postDataJSON());
}

test('Port stays focused during a Host save and saves exactly once on blur', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const settingsFile = 'config/autosave.local.yaml';
  const { page, errors, patches, host, port } = await engineSettings(t, (patch, _respond, save) => {
    if ('host' in patch) {
      started.resolve();
      return release.promise.then(() => save({ ...patch, settings_file: settingsFile }));
    }
    return save(patch);
  });

  try {
    await host.fill(hostPatch.host);
    await port.focus();
    await started.promise;
    await port.fill(String(portPatch.port));

    release.resolve();
    await page.getByText('Saved to config/autosave.local.yaml', { exact: true }).first().waitFor();
    assert.equal(await port.inputValue(), String(portPatch.port));
    assert.equal(await port.evaluate((field) => field === document.activeElement), true, 'finishing the Host save must leave Port focused');
    assert.deepEqual(patches, [{ name, patch: hostPatch }], 'Port is still being edited');

    await Promise.all([waitForSave(page, path, 'port'), port.blur()]);
    await port.focus();
    await port.blur();
    await page.reload();
    assert.equal(await host.inputValue(), hostPatch.host);
    assert.equal(await port.inputValue(), String(portPatch.port));
    assert.deepEqual(patches, [{ name, patch: hostPatch }, { name, patch: portPatch }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('each engine queues its own saves and keeps a rejected draft for retry', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const otherPortPatch = { port: 9091 };
  let portAttempts = 0;
  const { page, errors, patches, host, port, select } = await engineSettings(t, (patch, respond, save, engineName) => {
    if (engineName === name && 'host' in patch) {
      started.resolve();
      return release.promise.then(() => save(patch));
    }
    if (engineName === name && 'port' in patch && ++portAttempts === 1) {
      return respond({ detail: 'Could not save Port' }, 503);
    }
    return save(patch);
  });
  try {
    await host.fill(hostPatch.host);
    await port.fill(String(portPatch.port));
    await port.blur();
    await started.promise;
    await select(otherName);
    assert.equal(await port.inputValue(), '9090');
    await port.fill(String(otherPortPatch.port));
    await Promise.all([waitForSave(page, otherPath, 'port'), port.blur()]);
    const expected = [{ name, patch: hostPatch }, { name: otherName, patch: otherPortPatch }];
    assert.deepEqual(patches, expected, 'the first engine queues Port and the other engine can save');

    await select(name);
    assert.equal(await port.inputValue(), String(portPatch.port));
    release.resolve();
    const alert = page.getByRole('alert').filter({ hasText: 'Could not save Port' });
    await alert.waitFor();
    assert.equal(await port.inputValue(), String(portPatch.port));
    await Promise.all([waitForSave(page, path, 'port'), alert.getByRole('button', { name: 'Retry', exact: true }).click()]);

    await page.reload();
    assert.equal(await host.inputValue(), hostPatch.host);
    assert.equal(await port.inputValue(), String(portPatch.port));
    assert.deepEqual(patches, [...expected, { name, patch: portPatch }, { name, patch: portPatch }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('an engine list started before a save cannot restore the old settings', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  let reads = 0;
  const { page, errors, patches, port } = await engineSettings(t, (patch, _respond, save) => save(patch), (engines, respond) => {
    if (++reads !== 2) return respond(engines);
    started.resolve();
    return release.promise.then(() => respond(engines.map((engine) => ({ ...engine, heldSnapshot: true }))));
  });

  try {
    await port.waitFor();
    await page.evaluate(() => {
      const fetch = window.fetch.bind(window);
      window.fetch = async (input, options) => {
        const response = await fetch(input, options);
        if (new URL(input, location.href).pathname === '/v1/engines') {
          const json = response.json.bind(response);
          response.json = async () => {
            const engines = await json();
            if (engines.some((engine) => engine.heldSnapshot)) setTimeout(() => { window.heldSnapshotDelivered = true; });
            return engines;
          };
        }
        return response;
      };
    });
    await page.getByRole('button', { name: 'Check all', exact: true }).click();
    await started.promise;
    await port.fill(String(portPatch.port));
    await Promise.all([waitForSave(page, path, 'port'), port.blur()]);
    await page.locator('.toast').getByText('Applied until the server restarts', { exact: true }).waitFor();

    release.resolve();
    await page.waitForFunction(() => window.heldSnapshotDelivered);
    assert.equal(await port.inputValue(), String(portPatch.port));
    assert.deepEqual(patches, [{ name, patch: portPatch }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
