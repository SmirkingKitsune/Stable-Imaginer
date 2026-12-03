import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const conversationId = 'recovery';
const path = `/v1/conversations/${conversationId}`;
const now = '2026-11-25T12:00:00Z';
const info = { id: conversationId, title: 'Stream recovery', created_at: now, updated_at: now };
const user = {
  id: 'question', conversation_id: conversationId, seq: 1, parent_id: null, role: 'user',
  status: 'complete', content_text: 'A question on this branch', attachments: [], created_at: now,
};
const earlier = {
  ...user, id: 'earlier', seq: 2, parent_id: user.id, role: 'assistant', content_text: 'An earlier branch reply',
};
const reply = { ...earlier, id: 'reply', seq: 3, status: 'streaming', content_text: null };
const turn = { turn_id: 'same-turn', conversation_id: conversationId, running: true, started_at: now, last_event_id: 2 };
const finalText = 'The reply after recovery.';

const message = (id, value) => [id, 'message', { message: value }];
const delta = (id, content) => [id, 'delta', { message_id: reply.id, content }];
const complete = (id) => message(id, { ...reply, status: 'complete', content_text: finalText });
const done = (id) => [id, 'done', { turn_id: turn.turn_id, finish_reason: 'stop', message_ids: [reply.id] }];
const initial = [message(1, reply), delta(2, 'The reply')];

function stream(route, events) {
  const body = events.map(([id, name, data]) => `id: ${id}\nevent: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join('');
  return route.fulfill({ contentType: 'text/event-stream', body });
}

function gate() {
  let release;
  const promise = new Promise((resolve) => { release = resolve; });
  return { promise, release };
}

function conversationBrowser(t, overrides) {
  return openBrowser(t, (request, { pathname }, respond, route) => {
    const custom = overrides(pathname, request, respond, route);
    if (custom) return custom;
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/gallery': return respond({ items: [], sources: [] });
      case `GET ${path}`: return respond(info);
      case `GET ${path}/messages`: return respond({ items: [user, earlier], has_more: false });
      case `GET ${path}/artifacts`:
      case `GET ${path}/jobs`: return respond({ items: [] });
      case `GET ${path}/branches`: return respond([]);
      case `GET ${path}/turn`: return respond(turn);
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });
}

test('a delayed status response from the old stream cannot replace the reconnected stream', { timeout: 20_000 }, async (t) => {
  const oldProbe = gate();
  const releaseOldProbe = gate();
  const replacement = gate();
  const releaseReplacement = gate();
  let probes = 0;
  let streams = 0;
  const { page, errors } = await conversationBrowser(t, (pathname, _request, _respond, route) => {
    if (pathname === `${path}/turn` && ++probes === 2) {
      oldProbe.release();
      return releaseOldProbe.promise.then(() => route.fulfill({ json: turn, headers: { 'X-Fixture-Probe': 'old' } }));
    }
    if (pathname !== `${path}/turn/events`) return null;
    streams += 1;
    if (streams === 1) return stream(route, initial); // EOF before the turn's terminal event
    if (streams === 2) {
      replacement.release();
      return releaseReplacement.promise.then(() => stream(route, [...initial, delta(3, ' after recovery.'), complete(4), done(5)]));
    }
    return stream(route, [[1, 'error', { title: 'Unexpected third stream', turn_id: turn.turn_id }]]);
  });
  // Observe the old result after JSON parsing and its promise continuations have run.
  // Counting fetch calls here also catches attempts abandoned before reaching the route.
  await page.addInitScript(() => {
    const fetch = window.fetch.bind(window);
    window.turnFixture = { streams: 0, oldProbeRead: false };
    window.fetch = async (url, options) => {
      if (new URL(url, location.href).pathname.endsWith('/turn/events')) window.turnFixture.streams += 1;
      const response = await fetch(url, options);
      if (response.headers.get('X-Fixture-Probe') === 'old') {
        const json = response.json.bind(response);
        response.json = async () => {
          const value = await json();
          setTimeout(() => { window.turnFixture.oldProbeRead = true; });
          return value;
        };
      }
      return response;
    };
  });
  try {
    await page.goto(`${origin}/#/c/${conversationId}/chat`);
    await page.getByText('The reply', { exact: true }).waitFor();
    await oldProbe.promise;

    // Use the same reload action as the conversation's reconnect banner.
    await page.evaluate(async (id) => {
      const { reloadConversation } = await import('/ui/js/store.js');
      await reloadConversation(id);
    }, conversationId);
    await replacement.promise;
    releaseOldProbe.release();
    await page.waitForFunction(() => window.turnFixture.oldProbeRead);
    assert.equal(await page.evaluate(() => window.turnFixture.streams), 2, 'the old probe must not open a third stream');

    releaseReplacement.release();
    await page.getByText(finalText, { exact: true }).waitFor();
    assert.equal(await page.getByText(finalText, { exact: true }).count(), 1);
    assert.equal(await page.getByText(earlier.content_text, { exact: true }).count(), 0);
    await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden' });
    assert.deepEqual(errors, []);
  } finally {
    releaseOldProbe.release();
    releaseReplacement.release();
  }
});

test('reconnect retries an unreachable turn and resumes from the last applied event', { timeout: 20_000 }, async (t) => {
  let probes = 0;
  const cursors = [];
  const { page, errors } = await conversationBrowser(t, (pathname, request, _respond, route) => {
    if (pathname === `${path}/turn` && [2, 3].includes(++probes)) return route.abort('failed');
    if (pathname !== `${path}/turn/events`) return null;
    cursors.push(request.headers()['last-event-id']);
    return stream(route, cursors.length === 1 ? initial : [delta(3, ' after recovery.'), complete(4), done(5)]);
  });
  await page.goto(`${origin}/#/c/${conversationId}/chat`);
  await page.getByText(finalText, { exact: true }).waitFor();
  await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden' });
  assert.equal(probes, 4);
  assert.deepEqual(cursors, ['0', '2']);
  assert.equal(await page.getByText(finalText, { exact: true }).count(), 1);
  assert.deepEqual(errors, []);
});
