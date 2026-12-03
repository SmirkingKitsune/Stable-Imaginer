import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'mask-upload';
const path = `/v1/conversations/${id}`;
const editor = `#/c/${id}/mask/img-1`;
const chat = `#/c/${id}/chat`;
const now = '2026-11-27T12:00:00Z';
const image = {
  id: 'image', label: 'img-1', kind: 'image', source: 'upload', conversation_id: id,
  width: 128, height: 128, created_at: now,
  content_url: 'data:image/gif;base64,R0lGODlhAQABAPAAAP///wAAACH5BAAAAAAALAAAAAABAAEAAAICRAEAOw==',
};

async function maskBrowser(t, { holdUpload, postMessage } = {}) {
  const uploads = [];
  const { page, errors } = await openBrowser(t, async (request, { pathname, searchParams }, respond, route) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends':
      case `GET ${path}/branches`: return respond([]);
      case 'GET /v1/agents':
      case 'GET /v1/loras':
      case `GET ${path}/messages`:
      case `GET ${path}/jobs`: return respond({ items: [] });
      case `GET ${path}`: return respond({ id, title: 'Mask upload', created_at: now, updated_at: now });
      case `GET ${path}/turn`: return respond({ running: false });
      case `GET ${path}/artifacts`: return respond({ items: [image] });
      case `POST ${path}/artifacts`: {
        const form = await new Response(request.postDataBuffer(), {
          headers: { 'content-type': request.headers()['content-type'] },
        }).formData();
        const file = form.get('file');
        uploads.push({
          bytes: new Uint8Array(await file.arrayBuffer()), type: file.type,
          kind: searchParams.get('kind'), maskFor: searchParams.get('mask_for'),
        });
        const label = `mask-${uploads.length}`;
        await holdUpload?.(uploads.length);
        return respond({ ...image, id: label, label, kind: 'mask', metadata: { mask_for: image.label } });
      }
      case `POST ${path}/messages`:
        if (postMessage) return postMessage(request.postDataJSON(), route);
        break;
    }
    return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
  });
  await page.goto(`${origin}/${editor}`);
  await page.getByText('0% of image · 128×128', { exact: true }).waitFor();
  const { x, y, width, height } = await page.locator('.mask-surface').boundingBox();
  async function stroke(fraction) {
    await page.mouse.move(x + width * 0.25, y + height * fraction);
    await page.mouse.down();
    await page.mouse.move(x + width * 0.75, y + height * fraction, { steps: 4 });
    await page.mouse.up();
  }
  return { page, errors, uploads, stroke };
}

async function pixels(page, { bytes, type, kind, maskFor }) {
  assert.deepEqual({ type, kind, maskFor }, { type: 'image/png', kind: 'mask', maskFor: image.label });
  return page.evaluate(async (bytes) => {
    const bitmap = await createImageBitmap(new Blob([Uint8Array.from(bytes)], { type: 'image/png' }));
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const context = canvas.getContext('2d');
    context.drawImage(bitmap, 0, 0);
    const samples = [0.25, 0.5, 0.75].map((y) => context.getImageData(64, 128 * y, 1, 1).data[0]);
    return { width: bitmap.width, height: bitmap.height, samples };
  }, [...bytes]);
}

function acceptMessage(route, body, sequence) {
  const message = {
    id: `message-${sequence}`, conversation_id: id, seq: sequence, parent_id: body.parent_id ?? null,
    role: 'user', status: 'complete', content_text: body.content, attachments: body.attachments, created_at: now,
  };
  return route.fulfill({ contentType: 'text/event-stream', body: [
    `id: 1\nevent: message\ndata: ${JSON.stringify({ message })}\n\n`,
    `id: 2\nevent: done\ndata: ${JSON.stringify({ turn_id: `turn-${sequence}`, finish_reason: 'stop' })}\n\n`,
  ].join('') });
}

test('attaching a stale upload keeps the editor open and the next attach uploads both strokes', { timeout: 20_000 }, async (t) => {
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  try {
    const { page, errors, uploads, stroke } = await maskBrowser(t, {
      holdUpload: (attempt) => {
        if (attempt !== 1) return;
        started.resolve();
        return release.promise;
      },
    });
    const attach = page.getByRole('button', { name: 'Attach mask', exact: true });
    const removeMask = (label) => page.getByRole('button', { name: `Remove ${label}`, exact: true });
    await stroke(0.25);
    await attach.click();
    await started.promise;
    await stroke(0.75);
    assert.equal(await attach.isDisabled(), true);
    assert.equal(await page.getByRole('button', { name: 'Send', exact: true }).isDisabled(), true);
    release.resolve();

    await page.getByText(/The mask changed during upload/).or(removeMask('mask-1')).waitFor();
    assert.equal(new URL(page.url()).hash, editor, 'the first upload must leave the mask editor open');
    assert.equal(await removeMask('mask-1').count(), 0);
    await attach.click();

    await page.waitForURL(`${origin}/${chat}`);
    await removeMask('mask-2').waitFor();
    assert.equal(uploads.length, 2);
    assert.deepEqual(await pixels(page, uploads[0]), { width: 128, height: 128, samples: [255, 0, 0] });
    assert.deepEqual(await pixels(page, uploads[1]), { width: 128, height: 128, samples: [255, 0, 255] });
    assert.deepEqual(errors, []);
  } finally {
    release.resolve();
  }
});

test('sending skips a stale upload and keeps strokes painted while the message is pending', { timeout: 20_000 }, async (t) => {
  const uploadStarted = Promise.withResolvers();
  const releaseUpload = Promise.withResolvers();
  const messageStarted = Promise.withResolvers();
  const releaseMessage = Promise.withResolvers();
  const sent = [];
  try {
    const { page, errors, uploads, stroke } = await maskBrowser(t, {
      holdUpload: (attempt) => {
        if (attempt !== 1) return;
        uploadStarted.resolve();
        return releaseUpload.promise;
      },
      postMessage: (body, route) => {
        sent.push(body);
        if (sent.length === 1) {
          messageStarted.resolve();
          return releaseMessage.promise.then(() => acceptMessage(route, body, 1));
        }
        return acceptMessage(route, body, sent.length);
      },
    });
    const prompt = page.getByRole('textbox', { name: 'Prompt', exact: true });
    const send = page.getByRole('button', { name: 'Send', exact: true });
    const attach = page.getByRole('button', { name: 'Attach mask', exact: true });
    const text = 'Edit the two outer strokes';
    const followUp = 'Edit the middle stroke too';

    await stroke(0.25);
    await prompt.fill(text);
    await send.click();
    await uploadStarted.promise;
    await stroke(0.75);
    assert.equal(await attach.isDisabled(), true);
    releaseUpload.resolve();
    await page.getByText('The mask changed during upload. Try again to use the latest strokes.', { exact: true }).waitFor();
    assert.equal(sent.length, 0);
    assert.equal(await prompt.textContent(), text);

    await send.click();
    await messageStarted.promise;
    await stroke(0.5);
    await prompt.fill(followUp);
    releaseMessage.resolve();
    await page.locator('.toast').getByText('Sent the earlier mask. Your newer strokes are still here.', { exact: true }).waitFor();
    assert.equal(new URL(page.url()).hash, editor);
    assert.equal(await prompt.textContent(), followUp);
    await page.getByRole('button', { name: 'Remove img-1', exact: true }).waitFor({ state: 'detached' });

    await send.click();
    await page.waitForURL(`${origin}/${chat}`);
    assert.deepEqual(sent.map(({ content, attachments, image_options }) => ({ content, attachments, mask: image_options.mask })), [
      { content: text, attachments: ['image', 'mask-2'], mask: 'mask-2' },
      { content: followUp, attachments: ['image', 'mask-3'], mask: 'mask-3' },
    ]);
    assert.equal(uploads.length, 3);
    assert.deepEqual(await pixels(page, uploads[1]), { width: 128, height: 128, samples: [255, 0, 255] });
    assert.deepEqual(await pixels(page, uploads[2]), { width: 128, height: 128, samples: [255, 255, 255] });
    assert.deepEqual(errors, []);
  } finally {
    releaseUpload.resolve();
    releaseMessage.resolve();
  }
});

test('Attach reuses the current mask uploaded by Send after a message refusal', { timeout: 20_000 }, async (t) => {
  const { page, errors, uploads, stroke } = await maskBrowser(t, {
    postMessage: (_body, route) => route.fulfill({ status: 503, json: { detail: 'Message refused' } }),
  });
  await stroke(0.25);
  await page.getByRole('button', { name: 'Send', exact: true }).click();
  await page.getByText('Message refused', { exact: true }).waitFor();

  await page.getByRole('button', { name: 'Attach mask', exact: true }).click();
  await page.waitForURL(`${origin}/${chat}`);
  await page.getByRole('button', { name: 'Remove mask-1', exact: true }).waitFor();
  assert.equal(uploads.length, 1);
  assert.deepEqual(errors, []);
});
