import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const now = '2026-11-28T12:00:00Z';
const chat = { id: 'existing', title: 'Existing chat', image_count: 0, created_at: now, updated_at: now };
const chatPath = `/v1/conversations/${chat.id}`;
const oldEngine = 'Late engine';
const newEngine = 'Current engine';
const engine = (name) => ({ name, enabled: true, status: 'ok', type: 'llamacpp', default_for: ['chat'] });

async function popoverBrowser(t) {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  let requests = 0;
  const { page, errors } = await openBrowser(t, (_request, { pathname }, respond) => {
    switch (pathname) {
      case '/v1/backends':
      case `${chatPath}/branches`: return respond([]);
      case '/v1/agents':
      case '/v1/loras':
      case `${chatPath}/messages`:
      case `${chatPath}/artifacts`:
      case `${chatPath}/jobs`: return respond({ items: [] });
      case '/v1/gallery': return respond({ items: [chat], sources: [] });
      case chatPath: return respond(chat);
      case `${chatPath}/turn`: return respond({ running: false });
      case '/v1/engines':
        if (++requests > 1) return respond([engine(newEngine)]);
        started.resolve();
        return release.promise.then(() => respond([engine(oldEngine)]));
      default: return respond({ detail: `Unexpected request ${pathname}` }, 404);
    }
  });
  await page.addInitScript(() => {
    const fetchOriginal = window.fetch;
    const first = { started: false, aborted: false, delivered: false };
    window.firstEngineRead = first;
    window.fetch = async (url, options) => {
      if (new URL(url, location.href).pathname !== '/v1/engines' || first.started) return fetchOriginal(url, options);
      first.started = true;
      first.aborted = !!options?.signal?.aborted;
      options?.signal?.addEventListener('abort', () => { first.aborted = true; }, { once: true });
      // Allow the old response to arrive anyway so the test checks both cancellation and ownership.
      const response = await fetchOriginal(url, { ...options, signal: undefined });
      const json = response.json.bind(response);
      response.json = async () => {
        const result = await json();
        setTimeout(() => { first.delivered = true; });
        return result;
      };
      return response;
    };
  });
  const toggle = page.locator('.topbar').getByRole('button', { name: /^Engines:/ });
  const dialog = page.getByRole('dialog', { name: 'Engines', exact: true });
  const tile = page.getByRole('link', { name: `${chat.title}, 0 images`, exact: true });
  async function openFromGallery() {
    await page.goto(`${origin}/#/`);
    await tile.waitFor();
    await toggle.click();
    await started.promise;
  }
  async function openChat() {
    await tile.press('Enter');
    await page.locator('.topbar-title').getByText(chat.title, { exact: true }).waitFor();
  }
  async function deliverOldResponse() {
    release.resolve();
    await page.waitForFunction(() => window.firstEngineRead.delivered);
  }
  const aborted = () => page.evaluate(() => window.firstEngineRead.aborted);
  return { page, errors, toggle, dialog, openFromGallery, openChat, deliverOldResponse, release, aborted };
}

test('a gallery Engines response cannot open over a chat or take focus from its prompt', { timeout: 20_000 }, async (t) => {
  const { page, errors, dialog, openFromGallery, openChat, deliverOldResponse, release, aborted } = await popoverBrowser(t);
  const prompt = page.getByRole('textbox', { name: 'Prompt', exact: true });
  try {
    await openFromGallery();
    await openChat();
    await prompt.fill('Keep typing in chat');
    assert.equal(await aborted(), true, 'leaving the gallery cancels its pending request');
    await deliverOldResponse();

    assert.equal(await prompt.evaluate((el) => document.activeElement === el), true);
    assert.equal(await prompt.innerText(), 'Keep typing in chat');
    assert.equal(await dialog.count(), 0);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('only the new Engines popover opens after moving from the gallery to chat', { timeout: 20_000 }, async (t) => {
  const { page, errors, toggle, dialog, openFromGallery, openChat, deliverOldResponse, release, aborted } = await popoverBrowser(t);
  try {
    await openFromGallery();
    await openChat();
    await toggle.click();
    await dialog.getByText(newEngine).waitFor();
    await deliverOldResponse();

    assert.equal(await dialog.count(), 1);
    assert.equal(await dialog.getByText(oldEngine).count(), 0);
    assert.equal(await dialog.getByText(newEngine).isVisible(), true);
    assert.equal(await aborted(), true);

    await page.keyboard.press('Escape');
    assert.equal(await dialog.count(), 0);
    assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
    assert.equal(await toggle.evaluate((el) => document.activeElement === el), true);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

for (const [method, dismiss] of [
  ['Escape', ({ page }) => page.keyboard.press('Escape')],
  ['an outside click', ({ page }) => page.getByRole('searchbox', { name: 'Search conversations', exact: true }).click()],
  ['another click on Engines', ({ toggle }) => toggle.click()],
]) {
  test(`dismissal with ${method} cancels a pending Engines popover`, { timeout: 20_000 }, async (t) => {
    const browser = await popoverBrowser(t);
    const { errors, toggle, dialog, openFromGallery, deliverOldResponse, release, aborted } = browser;
    try {
      await openFromGallery();
      await dismiss(browser);
      assert.equal(await aborted(), true, 'dismissal cancels the pending request');
      await deliverOldResponse();

      assert.equal(await dialog.count(), 0);
      assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
      assert.deepEqual(errors, []);
    } finally {
      release.resolve();
    }
  });
}
