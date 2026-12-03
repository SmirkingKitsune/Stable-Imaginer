import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'branch-edit';
const path = `/v1/conversations/${id}`;
const chat = `#/c/${id}/chat`;
const now = '2026-11-27T12:00:00Z';
const original = {
  id: 'original', conversation_id: id, seq: 1, parent_id: null, role: 'user', status: 'complete',
  content_text: 'Original message', attachments: [], created_at: now,
  metadata: { mode: 'raw', qa: false, image_options: { width: 1024, height: 768 } },
};

function conversationBrowser(t, handlePost, messages = [original]) {
  return openBrowser(t, (request, { pathname }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends':
      case `GET ${path}/branches`: return respond([]);
      case 'GET /v1/agents':
      case 'GET /v1/loras':
      case `GET ${path}/artifacts`:
      case `GET ${path}/jobs`: return respond({ items: [] });
      case `GET ${path}`: return respond({ id, title: 'Edit and branch', created_at: now, updated_at: now });
      case `GET ${path}/messages`: return respond({ items: messages, has_more: false });
      case `GET ${path}/turn`: return respond({ running: false });
      case `POST ${path}/messages`: return handlePost(request.postDataJSON(), respond, route);
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
}

function accept(route, body, { source = original, seq = 2 } = {}) {
  const message = { ...source, id: 'fork', seq, content_text: body.content, attachments: body.attachments };
  return route.fulfill({ contentType: 'text/event-stream', body: [
    `id: 1\nevent: message\ndata: ${JSON.stringify({ message })}\n\n`,
    'id: 2\nevent: done\ndata: {"turn_id":"fork","finish_reason":"stop"}\n\n',
  ].join('') });
}

test('Enter cannot send a pending branch twice and a refusal leaves the latest draft for retry', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const sent = [];
  let refused = false;
  const { page, errors } = await conversationBrowser(t, (body, respond, route) => {
    sent.push(body);
    if (sent.length === 1) {
      started.resolve();
      return release.promise.then(() => {
        refused = true;
        return respond({ detail: 'Could not start the branch' }, 503);
      });
    }
    if (!refused) return respond({ detail: 'Duplicate branch request', turn_id: 'active' }, 409);
    return accept(route, body);
  });
  await page.addInitScript((messagesPath) => {
    const fetch = window.fetch.bind(window);
    window.branchPosts = 0;
    window.fetch = (input, options) => {
      if (options?.method === 'POST' && new URL(input, location.href).pathname === messagesPath) window.branchPosts += 1;
      return fetch(input, options);
    };
  }, `${path}/messages`);

  const first = 'First branch draft';
  const revised = 'Revised branch draft';
  try {
    await page.goto(`${origin}/${chat}`);
    await page.getByRole('button', { name: 'Edit & branch', exact: true }).click();
    const editor = page.getByRole('textbox', { name: 'Edit your message', exact: true });
    const branch = page.getByRole('button', { name: 'Branch from here', exact: true });
    await editor.fill(first);
    await branch.click();
    await started.promise;

    await editor.fill(revised);
    await editor.press('Enter');
    assert.equal(await page.evaluate(() => window.branchPosts), 1, 'Enter must not send while the button’s request is pending');
    assert.equal(await branch.isDisabled(), true);
    release.resolve();
    await page.getByRole('alert').getByText('Could not start the branch', { exact: true }).waitFor();
    assert.equal(await editor.textContent(), revised);
    assert.equal(await editor.evaluate((node) => node === document.activeElement), true);

    await editor.press('Enter');
    await page.locator('.msg-text').getByText(revised, { exact: true }).waitFor();
    await editor.waitFor({ state: 'detached' });
    assert.deepEqual(sent, [first, revised].map((content) => ({
      content, edit_of: original.id, attachments: [], ...original.metadata,
    })));
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('a late accepted branch leaves a newer editor open', { timeout: 20_000 }, async (t) => {
  const later = { ...original, id: 'later', seq: 2, parent_id: original.id, content_text: 'Later message' };
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const sent = [];
  const { page, errors } = await conversationBrowser(t, (body, _respond, route) => {
    sent.push(body);
    started.resolve();
    return release.promise.then(() => accept(route, body, { source: later, seq: 3 }));
  }, [original, later]);

  try {
    await page.goto(`${origin}/${chat}`);
    const edit = (message) => page.locator('.msg.user').filter({ hasText: message.content_text })
      .getByRole('button', { name: 'Edit & branch', exact: true });
    const editor = page.getByRole('textbox', { name: 'Edit your message', exact: true });
    const branch = page.getByRole('button', { name: 'Branch from here', exact: true });
    await edit(later).click();
    await editor.fill('Accepted fork');
    await editor.press('Enter');
    await started.promise;

    await edit(original).click();
    await editor.fill('Keep editing the original');
    assert.equal(await branch.isDisabled(), true);
    release.resolve();
    await page.locator('.msg-text').getByText('Accepted fork', { exact: true }).waitFor();
    await branch.click({ trial: true });
    assert.equal(await editor.textContent(), 'Keep editing the original');
    assert.deepEqual(sent.map(({ content, edit_of }) => ({ content, edit_of })), [{ content: 'Accepted fork', edit_of: later.id }]);
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});
