import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const alpha = 'lab/alpha';
const beta = 'lab/beta';
const repoPath = '/v1/hub/repo';

function repo(ref) {
  const name = `${ref.split('/').at(-1)}.gguf`;
  return {
    id: ref, url: origin, kind: 'gguf', notes: [], base_models: [],
    variants: [{ id: name, name, component: 'diffusion_model', files: [{ path: name }] }],
  };
}

async function importerBrowser(t, { loadRepo, settings = null }) {
  const detections = [];
  const searches = [];
  const { page, errors } = await openBrowser(t, (request, { pathname, searchParams }, respond) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends':
      case 'GET /v1/models/families': return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/models': return respond({ items: [], families: [], components: [], engines: [] });
      case 'GET /v1/hub': return respond(settings);
      case 'PATCH /v1/hub': return respond({ ...settings, ...request.postDataJSON() });
      case 'GET /v1/hub/search':
        searches.push(searchParams.get('q'));
        return respond([alpha, beta].map((id) => ({ id, formats: ['gguf'] })));
      case `GET ${repoPath}`: return loadRepo(searchParams.get('ref'), respond);
      case 'POST /v1/models/detect':
        detections.push(request.postDataJSON());
        return respond({ name: 'Hub model', guesses: [] });
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
  return { page, errors, detections, searches };
}

function deliverLateRepo(page, ref, attempt = 1) {
  return page.addInitScript(({ path, ref, attempt }) => {
    const fetch = window.fetch.bind(window);
    const late = { aborted: false, delivered: false };
    let matching = 0;
    window.lateRepo = late;
    window.fetch = async (input, options) => {
      const url = new URL(input, location.href);
      if (url.pathname !== path || url.searchParams.get('ref') !== ref) return fetch(input, options);
      if (++matching !== attempt) return fetch(input, options);
      options?.signal?.addEventListener('abort', () => { late.aborted = true; }, { once: true });
      // Exercise a result that can still arrive after the dialog has asked to cancel it.
      const response = await fetch(input, { ...options, signal: undefined });
      const json = response.json.bind(response);
      response.json = async () => {
        const payload = await json();
        setTimeout(() => { late.delivered = true; });
        return payload;
      };
      return response;
    };
  }, { path: repoPath, ref, attempt });
}

async function openPicker(page) {
  await page.goto(`${origin}/#/models`);
  await page.getByRole('button', { name: 'Import a model', exact: true }).first().click();
  await page.getByRole('button', { name: 'Search Hugging Face', exact: true }).click();
  return page.getByRole('dialog', { name: 'Hugging Face models for New model', exact: true });
}

test('leaving a pending repo cancels it and Pick returns the next repo’s file', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const requests = [];
  const { page, errors, detections } = await importerBrowser(t, {
    loadRepo(ref, respond) {
      requests.push(ref);
      if (ref === alpha) {
        started.resolve();
        return release.promise.then(() => respond(repo(alpha)));
      }
      return respond(repo(ref));
    },
  });
  await deliverLateRepo(page, alpha);

  try {
    const picker = await openPicker(page);
    await picker.getByRole('button', { name: /lab\/alpha/ }).click();
    await started.promise;
    await picker.getByRole('button', { name: 'Search', exact: true }).click();
    const abortedOnBack = await page.evaluate(() => window.lateRepo.aborted);
    await picker.getByRole('button', { name: /lab\/beta/ }).click();
    await picker.getByText('beta.gguf', { exact: true }).waitFor();

    release.resolve();
    await page.waitForFunction(() => window.lateRepo.delivered);
    const title = await picker.locator('.dialog-title').textContent();
    assert.equal(title, beta, 'late repo A must leave repo B visible');
    assert.equal(await picker.getByText('alpha.gguf', { exact: true }).count(), 0);
    assert.equal(abortedOnBack, true, 'returning to search cancels A before B opens');
    assert.deepEqual(requests, [alpha, beta]);

    await picker.getByRole('button', { name: 'Pick', exact: true }).click();
    const importer = page.getByRole('dialog', { name: 'Import a model', exact: true });
    await importer.getByRole('button', { name: 'Next: files', exact: true }).waitFor();
    assert.deepEqual(detections, [{ ref: 'hf://lab/beta/beta.gguf' }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('only a failed lookup that is still current falls back to Hub search', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const missing = 'lab/missing';
  const { page, errors, searches } = await importerBrowser(t, {
    loadRepo(ref, respond) {
      if (ref === alpha) {
        started.resolve();
        return release.promise.then(() => respond({ detail: 'Alpha is unavailable' }, 401));
      }
      if (ref === missing) return respond({ detail: 'Repo not found' }, 404);
      return respond(repo(ref));
    },
  });
  await deliverLateRepo(page, alpha);

  try {
    const picker = await openPicker(page);
    const betaResult = picker.getByRole('button', { name: /lab\/beta/ });
    const search = picker.getByRole('button', { name: 'Search', exact: true });
    const input = picker.getByRole('searchbox', { name: 'Search the Hub, or paste a repo', exact: true });
    await betaResult.waitFor();
    await input.fill(alpha);
    await input.press('Enter');
    await started.promise;
    await search.click();
    await betaResult.click();
    await picker.getByText('beta.gguf', { exact: true }).waitFor();

    release.resolve();
    await page.waitForFunction(() => window.lateRepo.delivered);
    assert.equal(await picker.locator('.dialog-title').textContent(), beta);
    assert.equal(await page.getByRole('dialog', { name: 'Access token', exact: true }).count(), 0);
    assert.deepEqual(searches, ['']);

    await search.click();
    await input.fill(missing);
    await input.press('Enter');
    await betaResult.waitFor();
    assert.deepEqual(searches, ['', missing]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('leaving a repo also cancels its background refresh', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  let alphaReads = 0;
  const { page, errors } = await importerBrowser(t, {
    settings: { models_dir: '/weights' },
    loadRepo(ref, respond) {
      if (ref === alpha && ++alphaReads === 2) {
        started.resolve();
        return release.promise.then(() => respond(repo(ref)));
      }
      return respond(repo(ref));
    },
  });
  await deliverLateRepo(page, alpha, 2);

  try {
    const picker = await openPicker(page);
    await picker.getByRole('button', { name: /lab\/alpha/ }).click();
    await picker.getByText('alpha.gguf', { exact: true }).waitFor();
    await picker.getByRole('button', { name: 'Change folder', exact: true }).click();
    await picker.getByRole('textbox', { name: 'Models folder', exact: true }).fill('/new-weights');
    await picker.getByRole('button', { name: 'Save', exact: true }).click();
    await started.promise;

    await picker.getByRole('button', { name: 'Search', exact: true }).click();
    assert.equal(await page.evaluate(() => window.lateRepo.aborted), true);
    await picker.getByRole('button', { name: /lab\/beta/ }).click();
    await picker.getByText('beta.gguf', { exact: true }).waitFor();
    release.resolve();
    await page.waitForFunction(() => window.lateRepo.delivered);
    assert.equal(await picker.locator('.dialog-title').textContent(), beta);
    assert.equal(await picker.getByText('alpha.gguf', { exact: true }).count(), 0);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
