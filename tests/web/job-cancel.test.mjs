import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

test('a late Cancel response cannot reopen the image progress panel', { timeout: 20_000 }, async (t) => {
  const id = 'job-cancel';
  const path = `/v1/conversations/${id}`;
  const at = '2026-11-28T12:00:00Z';
  const job = {
    id: 'painting', conversation_id: id, status: 'running', task: 'generate', backend: 'image-engine',
    outputs: [], progress: { step: 2, total_steps: 8, image: 1, images: 1 },
  };
  const cancelPath = `/v1/jobs/${job.id}/cancel`;
  const cancelStarted = Promise.withResolvers();
  const cancelReply = Promise.withResolvers();
  const streamStarted = Promise.withResolvers();
  const cancellation = Promise.withResolvers();
  const finish = Promise.withResolvers();
  let streams = 0;
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond, route) => {
    switch (pathname) {
      case '/v1/backends':
      case `${path}/branches`: return respond([]);
      case '/v1/agents':
      case '/v1/loras':
      case `${path}/messages`:
      case `${path}/artifacts`: return respond({ items: [] });
      case `${path}/jobs`: return respond({ items: [job] });
      case path: return respond({ id, title: 'Cancel image job', created_at: at, updated_at: at });
      case `${path}/turn`: return respond({ running: true, turn_id: 'image-turn' });
      case `${path}/turn/events`: {
        if (++streams > 1) {
          return finish.promise.then(() => route.fulfill({ contentType: 'text/event-stream', body: '' }));
        }
        streamStarted.resolve();
        const cancelled = { ...job, status: 'cancelled', finished_at: at };
        const body = `id: 1\nevent: job_update\ndata: ${JSON.stringify({ job: cancelled })}\n\n`;
        return cancellation.promise.then(() => route.fulfill({ contentType: 'text/event-stream', body }));
      }
      case cancelPath:
        assert.equal(request.method(), 'POST');
        cancelStarted.resolve();
        return cancelReply.promise.then(() => respond(job));
      default: return respond({ detail: `Unexpected request ${pathname}` }, 404);
    }
  });
  await page.addInitScript((path) => {
    const fetchOriginal = window.fetch;
    window.cancelRequests = 0;
    window.cancelRepliesRendered = 0;
    window.fetch = async (resource, options) => {
      if (new URL(resource, location.href).pathname !== path) return fetchOriginal(resource, options);
      window.cancelRequests += 1;
      const response = await fetchOriginal(resource, options);
      const json = response.json.bind(response);
      response.json = async () => {
        const body = await json();
        requestAnimationFrame(() => requestAnimationFrame(() => { window.cancelRepliesRendered += 1; }));
        return body;
      };
      return response;
    };
  }, cancelPath);

  const panel = page.locator('.step-plate');
  const cancel = page.getByRole('button', { name: 'Cancel job', exact: true });
  try {
    await page.goto(`${origin}/#/c/${id}`);
    await streamStarted.promise;
    await panel.waitFor();
    await cancel.evaluate((button) => {
      button.click();
      button.click();
    });
    await cancelStarted.promise;
    await page.getByRole('button', { name: 'Cancel job', exact: true, disabled: true }).waitFor();

    cancellation.resolve();
    await panel.waitFor({ state: 'hidden' });
    cancelReply.resolve();
    await page.waitForFunction(() => window.cancelRepliesRendered === window.cancelRequests);

    assert.equal(await panel.isVisible(), false, 'the late response must not restore the progress panel');
    assert.equal(await cancel.isVisible(), false);
    assert.equal(await page.evaluate(() => window.cancelRequests), 1);
    assert.deepEqual(errors, []);
  } finally {
    cancellation.resolve();
    cancelReply.resolve();
    finish.resolve();
  }
});
