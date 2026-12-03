import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const engineA = 'engine-a';
const engineB = 'engine-b';
const settingsPath = '/v1/links/settings';
const shared = { remote_start: false };

async function linksBrowser(t, { holdSave, readOverview, failSave } = {}) {
  const saves = [];
  let reads = 0;
  let settings = { share: { [engineA]: shared }, gallery: 'read' };
  const overview = () => ({
    enabled: true, instance_id: 'test-instance', name: 'Local instance', discovery: false, links: [], ...settings,
  });
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends':
      case 'GET /v1/links/discovered': return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/engines': return respond([engineA, engineB].map((name) => ({
        name, kind: 'image', type: 'sdcpp', launchable: true,
      })));
      case 'GET /v1/links': return readOverview ? readOverview(++reads, overview(), respond) : respond(overview());
      case `PATCH ${settingsPath}`: {
        const patch = request.postDataJSON();
        saves.push(patch);
        const attempt = saves.length;
        const error = failSave?.(attempt);
        // The server replaces the entire share map when one is supplied.
        if (!error) settings = { ...settings, ...patch };
        const saved = overview();
        return Promise.resolve(holdSave?.(attempt)).then(() => (error ? respond({ detail: error }, 503) : respond(saved)));
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
  return { page, errors, saves };
}

const shareToggle = (page, name) => page.locator('.share-row').filter({ hasText: name }).getByRole('checkbox').first();
const isSave = (response) => new URL(response.url()).pathname === settingsPath && response.request().method() === 'PATCH';

test('sharing B while A is being unshared leaves only B shared after reload', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const { page, errors, saves } = await linksBrowser(t, {
    holdSave(attempt) {
      if (attempt !== 1) return;
      started.resolve();
      return release.promise;
    },
  });

  try {
    await page.goto(`${origin}/#/links`);
    const a = shareToggle(page, engineA);
    const b = shareToggle(page, engineB);
    await a.uncheck();
    await started.promise;
    const savedB = page.waitForResponse((response) => isSave(response) && response.request().postDataJSON().share?.[engineB]);
    await b.check();
    release.resolve();
    await savedB;
    await page.reload();
    await b.waitFor();
    assert.equal(await a.isChecked(), false, 'saving B must not share A again');
    assert.equal(await b.isChecked(), true);
    assert.deepEqual(saves, [{ share: {} }, { share: { [engineB]: shared } }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('polls preserve queued sharing edits and cannot undo completed saves', { timeout: 20_000 }, async (t) => {
  const saveStarted = Promise.withResolvers();
  const releaseSave = Promise.withResolvers();
  const pollStarted = Promise.withResolvers();
  const releasePoll = Promise.withResolvers();
  const { page, errors, saves } = await linksBrowser(t, {
    holdSave(attempt) {
      if (attempt !== 1) return;
      saveStarted.resolve();
      return releaseSave.promise;
    },
    readOverview(read, snapshot, respond) {
      const stale = { ...snapshot, share: { [engineA]: shared } };
      if (read === 2) return respond({ ...stale, name: 'First poll arrived' });
      if (read === 3) {
        pollStarted.resolve();
        return releasePoll.promise.then(() => respond({ ...stale, name: 'Delayed poll arrived' }));
      }
      return respond(snapshot);
    },
  });

  try {
    await page.clock.install();
    await page.goto(`${origin}/#/links`);
    const a = shareToggle(page, engineA);
    const b = shareToggle(page, engineB);
    await a.uncheck();
    await saveStarted.promise;
    await b.check();
    await page.clock.runFor(5000);
    await page.getByRole('heading', { name: 'First poll arrived', exact: true }).waitFor();
    assert.equal(await a.isChecked(), false);
    assert.equal(await b.isChecked(), true);
    assert.deepEqual(saves, [{ share: {} }], 'B waits for A’s save to finish');

    await page.clock.runFor(5000);
    await pollStarted.promise;
    releaseSave.resolve();
    await page.getByText('Saving…', { exact: true }).waitFor({ state: 'hidden' });
    assert.deepEqual(saves, [{ share: {} }, { share: { [engineB]: shared } }]);

    releasePoll.resolve();
    await page.getByRole('heading', { name: 'Delayed poll arrived', exact: true }).waitFor();
    assert.equal(await a.isChecked(), false);
    assert.equal(await b.isChecked(), true);
    assert.deepEqual(errors, []);
  } finally {
    releaseSave.resolve();
    releasePoll.resolve();
  }
});

test('a refused save refreshes the server snapshot before sending the next edit', { timeout: 20_000 }, async (t) => {
  const saveStarted = Promise.withResolvers();
  const releaseSave = Promise.withResolvers();
  const recoveryStarted = Promise.withResolvers();
  const releaseRecovery = Promise.withResolvers();
  const { page, errors, saves } = await linksBrowser(t, {
    failSave: (attempt) => (attempt === 1 ? 'Could not update sharing' : null),
    holdSave(attempt) {
      if (attempt !== 1) return;
      saveStarted.resolve();
      return releaseSave.promise;
    },
    readOverview(read, snapshot, respond) {
      if (read !== 2) return respond(snapshot);
      recoveryStarted.resolve();
      return releaseRecovery.promise.then(() => respond(snapshot));
    },
  });

  try {
    await page.goto(`${origin}/#/links`);
    const a = shareToggle(page, engineA);
    const b = shareToggle(page, engineB);
    await a.uncheck();
    await saveStarted.promise;
    await b.check();
    releaseSave.resolve();
    await recoveryStarted.promise;
    await page.getByRole('alert').getByText('Could not update sharing', { exact: true }).waitFor();
    assert.deepEqual(saves, [{ share: {} }]);
    assert.equal(await b.isChecked(), true);

    releaseRecovery.resolve();
    await page.getByText('Saving…', { exact: true }).or(page.getByText('Waiting to save…', { exact: true })).waitFor({ state: 'hidden' });
    assert.deepEqual(saves, [{ share: {} }, { share: { [engineA]: shared, [engineB]: shared } }]);
    assert.equal(await a.isChecked(), true);
    assert.equal(await b.isChecked(), true);
    assert.deepEqual(errors, []);
  } finally {
    releaseSave.resolve();
    releaseRecovery.resolve();
  }
});
