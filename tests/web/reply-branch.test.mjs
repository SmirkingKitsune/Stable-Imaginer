import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'reply-branch';
const path = `/v1/conversations/${id}`;
const now = '2026-11-27T12:00:00Z';
const info = { id, title: 'Reply branch', created_at: now, updated_at: now };
const receivedTitle = 'Reply received';
const pixel = Buffer.from('R0lGODlhAQABAPAAAP///wAAACH5BAAAAAAALAAAAAABAAEAAAICRAEAOw==', 'base64');
const root = {
  id: 'root', conversation_id: id, seq: 1, role: 'user', status: 'complete',
  content_text: 'Common prompt', attachments: [], created_at: now,
};
const a = { ...root, id: 'leaf-a', seq: 2, parent_id: root.id, content_text: 'On branch A' };
const b = { ...root, id: 'leaf-b', seq: 3, parent_id: root.id, content_text: 'On branch B' };
const branches = [a, b].map((message, i) => ({
  leaf_id: message.id, name: `Branch ${i ? 'B' : 'A'}`, kind: i ? 'edit' : 'main', depth: i, message_count: 2, latest: !!i,
}));

async function replyBrowser(t, hold) {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  const posted = Promise.withResolvers();
  const messages = [root, a, b];
  let reply = null;
  const artifact = {
    id: 'img-1', label: 'img-1', kind: 'image', source: 'upload', created_at: now,
    content_url: `data:image/gif;base64,${pixel.toString('base64')}`,
  };
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents':
      case 'GET /v1/loras':
      case `GET ${path}/artifacts`:
      case `GET ${path}/jobs`: return respond({ items: [] });
      case `GET ${path}`: return respond(reply ? { ...info, title: receivedTitle } : info);
      case `GET ${path}/messages`: return respond({ items: messages, has_more: false });
      case `GET ${path}/branches`: return respond(branches.map((branch) => reply?.parent_id === branch.leaf_id
        ? { ...branch, leaf_id: reply.id, message_count: 3 } : branch));
      case `GET ${path}/turn`: return respond({ running: false });
      case `POST ${path}/artifacts`:
        if (hold !== 'upload') return respond(artifact);
        started.resolve();
        return release.promise.then(() => respond(artifact));
      case `POST ${path}/messages`: {
        const body = request.postDataJSON();
        posted.resolve(body);
        const accept = () => {
          reply = { ...root, id: 'reply', seq: 4, parent_id: body.parent_id, content_text: body.content, attachments: body.attachments };
          messages.push(reply);
          return route.fulfill({ contentType: 'text/event-stream', body: [
            `id: 1\nevent: message\ndata: ${JSON.stringify({ message: reply })}\n\n`,
            'id: 2\nevent: done\ndata: {"turn_id":"reply-turn","finish_reason":"stop"}\n\n',
          ].join('') });
        };
        if (hold !== 'message POST') return accept();
        started.resolve();
        return release.promise.then(accept);
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
  return { page, errors, started, release, posted };
}

for (const hold of ['upload', 'message POST']) {
  test(`switching branches during the ${hold} leaves the reply on A and B visible`, { timeout: 20_000 }, async (t) => {
    const { page, errors, started, release, posted } = await replyBrowser(t, hold);
    const reply = 'Reply started on A';
    const branch = (name) => page.locator('.rail-item').filter({ has: page.getByText(name, { exact: true }) });
    const thread = page.locator('.thread');
    const prompt = page.getByRole('textbox', { name: 'Prompt', exact: true });

    try {
      await page.goto(`${origin}/#/c/${id}/chat`);
      await branch('Branch A').click();
      await thread.getByText(a.content_text, { exact: true }).waitFor();
      await prompt.fill(reply);
      await page.locator('.pbar-wrap input[type=file]').setInputFiles({ name: 'reference.gif', mimeType: 'image/gif', buffer: pixel });
      await page.getByRole('button', { name: 'Send', exact: true }).click();
      await started.promise;

      await branch('Branch B').click();
      const branchBMessage = thread.getByText(b.content_text, { exact: true });
      await branchBMessage.waitFor();
      release.resolve();

      const { parent_id, content, attachments } = await posted.promise;
      assert.deepEqual({ parent_id, content, attachments }, { parent_id: a.id, content: reply, attachments: ['img-1'] });
      // Wait for the render after the stream's terminal event.
      await page.locator('.topbar-title').getByText(receivedTitle, { exact: true }).waitFor();
      assert.equal(await branchBMessage.isVisible(), true, 'the accepted turn must leave B visible');
      assert.equal(await thread.getByText(reply, { exact: true }).count(), 0);

      await branch('Branch A').click();
      await thread.getByText(reply, { exact: true }).waitFor();
      assert.equal(await thread.getByText(a.content_text, { exact: true }).isVisible(), true);
      assert.deepEqual(errors, []);
    } finally {
      release.resolve();
    }
  });
}
