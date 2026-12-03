import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'viewer-follow';
const path = `/v1/conversations/${id}`;
const viewer = `#/c/${id}`;
const imageUrl = (label) => `${origin}/${viewer}/${label}`;
const now = '2026-11-27T12:00:00Z';
const artifacts = [1, 2, 3].map((n) => ({
  id: `image-${n}`, label: `img-${n}`, conversation_id: id, kind: 'image', width: 128, height: 128,
  source: n === 3 ? 'generated' : 'upload', created_at: now, metadata: {},
  content_url: 'data:image/gif;base64,R0lGODlhAQABAPAAAP///wAAACH5BAAAAAAALAAAAAABAAEAAAICRAEAOw==',
}));
const runningJob = {
  id: 'job', status: 'running', task: 'generate', backend: 'image-engine',
  progress: { step: 2, total_steps: 8, image: 1, images: 2 },
};
const result = `id: 1\nevent: artifact_created\ndata: ${JSON.stringify({ artifact: artifacts[2] })}\n\n`;
const done = 'id: 2\nevent: done\ndata: {"turn_id":"image-turn","finish_reason":"stop"}\n\n';

async function viewerBrowser(t, { painting = false, live = true, beforeArtifacts } = {}) {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const finish = Promise.withResolvers();
  let streams = 0;
  const { page, errors } = await openBrowser(t, (_request, { pathname }, respond, route) => {
    switch (pathname) {
      case '/v1/backends':
      case `${path}/branches`: return respond([]);
      case '/v1/agents':
      case '/v1/loras':
      case `${path}/messages`: return respond({ items: [] });
      case `${path}/jobs`: return respond({ items: painting ? [runningJob] : [] });
      case path: return respond({ id, title: 'Viewer follow', created_at: now, updated_at: now });
      case `${path}/turn`: return respond({ running: live, turn_id: 'image-turn' });
      case `${path}/artifacts`: {
        const data = { items: artifacts.slice(0, 2) };
        return beforeArtifacts ? beforeArtifacts().then(() => respond(data)) : respond(data);
      }
      case `${path}/turn/events`:
        if (++streams > 1) return finish.promise.then(() => route.fulfill({ contentType: 'text/event-stream', body: done }));
        started.resolve();
        return release.promise.then(() => route.fulfill({ contentType: 'text/event-stream', body: painting ? result : result + done }));
      default: return respond({ detail: `Unexpected request ${pathname}` }, 404);
    }
  });
  const image = (name) => page.getByRole('option', { name, exact: true });
  const stage = page.locator('.stage-row > .stage').first();
  return { page, errors, started, release, finish, image, stage, stageLabel: stage.locator('.label-chip') };
}

function observeImageNavigations(page) {
  return page.addInitScript(() => {
    window.imageNavigations = 0;
    window.addEventListener('hashchange', () => requestAnimationFrame(() => { window.imageNavigations += 1; }));
  });
}

test('image URLs, Back, and Forward select the matching image in the mounted viewer', { timeout: 20_000 }, async (t) => {
  const { page, errors, image, stage, stageLabel } = await viewerBrowser(t, { live: false });
  await observeImageNavigations(page);

  async function assertImage(label, navigation) {
    if (navigation) await page.waitForFunction((count) => window.imageNavigations >= count, navigation);
    assert.equal(page.url(), imageUrl(label));
    assert.equal(await stageLabel.textContent(), label);
    assert.equal(await stage.locator('.zoom-pic:not(.under)').getAttribute('alt'), label);
    assert.equal(await image(label).getAttribute('aria-selected'), 'true');
    assert.equal(await image(label === 'img-1' ? 'img-2' : 'img-1').getAttribute('aria-selected'), 'false');
    assert.equal(await stage.getAttribute('data-probe'), 'same stage');
  }

  await page.goto(imageUrl('img-1'));
  await stageLabel.getByText('img-1', { exact: true }).waitFor();
  await stage.evaluate((node) => { node.dataset.probe = 'same stage'; });
  await assertImage('img-1', 0);
  await page.goto(imageUrl('img-2'));
  await assertImage('img-2', 1);
  await page.goBack();
  await assertImage('img-1', 2);
  await page.goForward();
  await assertImage('img-2', 3);
  assert.deepEqual(errors, []);
});

test('a new image link wins while the viewer is still loading', { timeout: 20_000 }, async (t) => {
  const requested = Promise.withResolvers();
  const ready = Promise.withResolvers();
  const { page, errors, image, stageLabel } = await viewerBrowser(t, {
    live: false,
    beforeArtifacts() {
      requested.resolve();
      return ready.promise;
    },
  });
  await observeImageNavigations(page);

  try {
    await page.goto(imageUrl('img-2'));
    await requested.promise;
    await page.goto(imageUrl('img-1'));
    await page.waitForFunction(() => window.imageNavigations === 1);
    ready.resolve();

    await stageLabel.getByText('img-1', { exact: true }).waitFor();
    assert.equal(page.url(), imageUrl('img-1'));
    assert.equal(await image('img-1').getAttribute('aria-selected'), 'true');
    assert.deepEqual(errors, []);
  } finally {
    ready.resolve();
  }
});

test('an image link in the mounted viewer takes precedence over arriving results', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, image, stageLabel } = await viewerBrowser(t);
  try {
    await page.goto(imageUrl('img-1'));
    await started.promise;
    await stageLabel.getByText('img-1', { exact: true }).waitFor();
    await page.goto(imageUrl('img-2'));
    await stageLabel.getByText('img-2', { exact: true }).waitFor();

    release.resolve();
    await image('img-3').waitFor();
    assert.equal(page.url(), imageUrl('img-2'));
    assert.equal(await stageLabel.textContent(), 'img-2');
    assert.equal(await image('img-2').getAttribute('aria-selected'), 'true');
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('a new result joins the reel without replacing a manually chosen older image', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, image, stageLabel } = await viewerBrowser(t);
  try {
    await page.goto(`${origin}/${viewer}/img-2`);
    await started.promise;
    const older = image('img-1');
    await older.click();
    await stageLabel.getByText('img-1', { exact: true }).waitFor();
    const chosenUrl = page.url();
    assert.equal(chosenUrl, `${origin}/${viewer}/img-1`);

    release.resolve();
    const latest = image('img-3');
    await latest.waitFor();
    assert.equal(await stageLabel.textContent(), 'img-1');
    assert.equal(page.url(), chosenUrl);
    assert.equal(await older.getAttribute('aria-selected'), 'true');
    assert.equal(await latest.getAttribute('aria-selected'), 'false');
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('a viewer following the latest image advances to the next result', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, image, stageLabel } = await viewerBrowser(t);
  try {
    await page.goto(`${origin}/${viewer}`);
    await started.promise;
    await stageLabel.getByText('img-2', { exact: true }).waitFor();

    release.resolve();
    await stageLabel.getByText('img-3', { exact: true }).waitFor();
    assert.equal(page.url(), `${origin}/${viewer}/img-3`);
    assert.equal(await image('img-3').getAttribute('aria-selected'), 'true');
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('stepping to an older image shows it while the active job keeps painting', { timeout: 20_000 }, async (t) => {
  const { page, errors, started, release, finish, image, stage, stageLabel } = await viewerBrowser(t, { painting: true });
  const stageImage = stage.locator('.zoom-pic:not(.under)');
  const cancel = page.getByRole('button', { name: 'Cancel job', exact: true });
  try {
    await page.goto(`${origin}/${viewer}`);
    await started.promise;
    await stage.locator('.stage-steps').waitFor();
    assert.equal(await stageImage.isVisible(), false);

    await page.keyboard.press('ArrowLeft');
    await stageLabel.getByText('img-1', { exact: true }).waitFor();
    assert.equal(await stageImage.isVisible(), true);
    assert.equal(await cancel.isVisible(), true);

    release.resolve();
    await image('img-3').waitFor();
    assert.equal(await stageLabel.textContent(), 'img-1');
    assert.equal(await stageImage.isVisible(), true);
    assert.equal(page.url(), `${origin}/${viewer}/img-1`);
    assert.equal(await cancel.isVisible(), true);

    finish.resolve();
    await cancel.waitFor({ state: 'hidden' });
    assert.equal(await stageLabel.textContent(), 'img-1');
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
    finish.resolve();
  }
});
