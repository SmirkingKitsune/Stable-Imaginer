import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const engine = {
  name: 'local-chat', type: 'llamacpp', kind: 'llm', enabled: true, status: 'down', launchable: true,
  host: '127.0.0.1', port: 8080, capabilities: [], default_for: [], files: [],
  runtime: { installed: false, directory: '/engines/llama-server' },
};
const enginePath = `/v1/engines/${engine.name}`;
const planPath = `${enginePath}/install/plan`;
const installPath = `${enginePath}/install`;

function preview(method, label = `${method} plan example`) {
  return {
    hardware: { accelerator: 'cpu', accelerators: ['cpu', 'vulkan'] },
    directory: engine.runtime.directory,
    attempts: [{ method, steps: [label] }],
  };
}

async function installerBrowser(t, { plan, install } = {}) {
  return openBrowser(t, (request, { pathname }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends':
      case 'GET /v1/hub/downloads':
      case `GET ${enginePath}/log`: return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/engines': return respond([engine]);
      case 'GET /v1/hub/events':
      case `GET ${enginePath}/events`: return route.fulfill({ contentType: 'text/event-stream', body: '' });
      case `POST ${planPath}`: return plan(request.postDataJSON(), respond);
      case `POST ${installPath}`: return install(request.postDataJSON(), respond);
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
}

function deliverLatePlan(page, fields) {
  return page.addInitScript(({ path, fields }) => {
    const fetch = window.fetch.bind(window);
    const late = { aborted: false, delivered: false };
    window.latePlan = late;
    window.fetch = async (input, options) => {
      if (new URL(input, location.href).pathname !== path) return fetch(input, options);
      const body = JSON.parse(options.body);
      if (!Object.entries(fields).every(([key, value]) => body[key] === value)) return fetch(input, options);
      options.signal?.addEventListener('abort', () => { late.aborted = true; }, { once: true });
      // Deliver the obsolete response even after the app cancels it.
      const response = await fetch(input, { ...options, signal: undefined });
      const json = response.json.bind(response);
      response.json = async () => {
        const payload = await json();
        setTimeout(() => { late.delivered = true; });
        return payload;
      };
      return response;
    };
  }, { path: planPath, fields });
}

async function openInstaller(page) {
  await page.goto(`${origin}/#/engines/${engine.name}`);
  await page.getByRole('button', { name: 'Install…', exact: true }).click();
  const dialog = page.getByRole('dialog', { name: 'Install llama-server', exact: true });
  await dialog.getByText('auto plan example', { exact: true }).waitFor();
  return dialog;
}

test('a late Release plan cannot replace Source or change what Install submits', { timeout: 20_000 }, async (t) => {
  const releaseStarted = Promise.withResolvers();
  const release = Promise.withResolvers();
  const installStarted = Promise.withResolvers();
  const plans = [];
  const { page, errors } = await installerBrowser(t, {
    plan(options, respond) {
      plans.push(options);
      if (options.method === 'release') {
        releaseStarted.resolve();
        return release.promise.then(() => respond(preview('release')));
      }
      return respond(preview(options.method));
    },
    install(options, respond) {
      installStarted.resolve(options);
      return respond({ ...engine, install: { state: 'running', step: 1, total: 1, label: 'Building', fraction: -1 } });
    },
  });
  await deliverLatePlan(page, { method: 'release' });

  try {
    const dialog = await openInstaller(page);
    const installButton = dialog.getByRole('button', { name: 'Install', exact: true });
    const sourceButton = dialog.getByRole('button', { name: 'Source', exact: true });
    await dialog.getByRole('button', { name: 'Release', exact: true }).click();
    await releaseStarted.promise;
    const disabledWhilePlanning = await installButton.isDisabled();
    await sourceButton.click();
    const sourcePlan = dialog.getByText('source plan example', { exact: true });
    await sourcePlan.waitFor();

    release.resolve();
    await page.waitForFunction(() => window.latePlan.delivered);
    assert.equal(await sourcePlan.isVisible(), true, 'late Release must leave the Source preview visible');
    assert.equal(await sourceButton.getAttribute('aria-pressed'), 'true');
    assert.equal(await dialog.getByText('release plan example', { exact: true }).count(), 0);
    assert.equal(await page.evaluate(() => window.latePlan.aborted), true);
    assert.equal(disabledWhilePlanning, true, 'the Auto preview cannot authorize installing Release');
    assert.deepEqual(plans.map(({ method }) => method), ['auto', 'release', 'source']);

    await installButton.click();
    assert.deepEqual(await installStarted.promise, plans.at(-1));
    await dialog.getByRole('button', { name: 'Run in background', exact: true }).waitFor();
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('an edited tag needs a matching plan before Install can submit', { timeout: 20_000 }, async (t) => {
  const tagStarted = Promise.withResolvers();
  const releaseTagPlan = Promise.withResolvers();
  const releaseInstall = Promise.withResolvers();
  const installedOptions = Promise.withResolvers();
  const { page, errors } = await installerBrowser(t, {
    plan(options, respond) {
      if (options.version === 'v1.2') {
        tagStarted.resolve(options);
        return releaseTagPlan.promise.then(() => respond(preview('auto', 'v1.2 plan example')));
      }
      return respond(preview('auto', options.accelerator === 'vulkan' ? 'Vulkan plan example' : undefined));
    },
    install(options, respond) {
      installedOptions.resolve(options);
      return releaseInstall.promise.then(() => respond({ detail: 'Engine is busy' }, 409));
    },
  });

  try {
    const dialog = await openInstaller(page);
    const installButton = dialog.getByRole('button', { name: 'Install', exact: true });
    await dialog.getByRole('button', { name: 'Vulkan', exact: true }).click();
    await dialog.getByText('Vulkan plan example', { exact: true }).waitFor();

    const tag = dialog.getByRole('textbox', { name: 'Release tag or git ref', exact: true });
    await tag.fill('v1');
    await tag.press('End');
    await tag.pressSequentially('.2');
    assert.equal(await installButton.isDisabled(), true, 'typing invalidates the previous plan before blur');
    assert.deepEqual(await tagStarted.promise, { method: 'auto', accelerator: 'vulkan', version: 'v1.2', force: false });
    assert.equal(await tag.evaluate((input) => input === document.activeElement), true);
    assert.equal(await dialog.getByText('Vulkan plan example', { exact: true }).count(), 0);

    releaseTagPlan.resolve();
    await dialog.getByText('v1.2 plan example', { exact: true }).waitFor();
    await installButton.click();
    assert.deepEqual(await installedOptions.promise, await tagStarted.promise);
    assert.equal(await installButton.isDisabled(), true, 'Install is disabled while the POST is pending');
    releaseInstall.resolve();
    await page.locator('.toast').getByText('Engine is busy', { exact: true }).waitFor();
    assert.equal(await installButton.isEnabled(), true, 'retry uses the same valid plan');
    assert.deepEqual(errors, []);
  } finally {
    releaseTagPlan.resolve();
    releaseInstall.resolve();
  }
});

test('dismissing the installer cancels its pending preview', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { page, errors } = await installerBrowser(t, {
    plan(options, respond) {
      if (options.method === 'release') {
        started.resolve();
        return release.promise.then(() => respond({ detail: 'Release is unavailable' }, 400));
      }
      return respond(preview(options.method));
    },
  });
  await deliverLatePlan(page, { method: 'release' });

  try {
    const dialog = await openInstaller(page);
    await dialog.getByRole('button', { name: 'Release', exact: true }).click();
    await started.promise;
    await page.keyboard.press('Escape');
    await dialog.waitFor({ state: 'hidden' });
    assert.equal(await page.evaluate(() => window.latePlan.aborted), true);

    release.resolve();
    await page.waitForFunction(() => window.latePlan.delivered);
    assert.equal(await page.getByText('Release is unavailable', { exact: true }).count(), 0);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
