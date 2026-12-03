import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createServer, request } from 'node:http';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { pipeline } from 'node:stream';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const root = fileURLToPath(new URL('../..', import.meta.url));
const python = join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');

async function startServer(t, scenario) {
  // Keep local Imaginer settings, including the database URL, out of the fixture.
  const env = Object.fromEntries(Object.entries(process.env)
    .filter(([name]) => !name.toUpperCase().startsWith('IMAGINER_')));
  const child = spawn(python, ['-m', 'tests.web.live_chat', scenario], {
    cwd: root, env, stdio: ['pipe', 'pipe', 'inherit'],
  });
  const closed = new Promise((resolve) => child.once('close', resolve));
  const lines = createInterface({ input: child.stdout });
  t.after(async () => {
    child.stdin.end();
    const terminate = setTimeout(() => child.kill(), 5_000);
    try {
      await closed;
    } finally {
      clearTimeout(terminate);
    }
  });
  const [ready] = await Promise.race([
    once(lines, 'line', { signal: AbortSignal.timeout(35_000) }),
    once(child, 'close').then(([code, signal]) => {
      throw new Error(`Live API server exited before startup (${code ?? signal})`);
    }),
  ]);
  return { ...JSON.parse(ready), releaseEngine: () => child.stdin.write('\n') };
}

async function fillGalleryPrompt(page, url, text) {
  await page.goto(url);
  // The initial gallery response moves the prompt into the empty state.
  await page.locator('.gallery.is-empty .empty').getByRole('textbox', { name: 'Prompt', exact: true }).fill(text);
}

async function startDisconnectProxy(t, origin) {
  let messageStream;
  const proxy = createServer((incoming, outgoing) => {
    if (incoming.method === 'POST' && incoming.url.endsWith('/messages')) messageStream = outgoing;
    const upstream = request(new URL(incoming.url, origin), {
      method: incoming.method, headers: incoming.headers,
    }, (response) => {
      outgoing.writeHead(response.statusCode, response.headers);
      outgoing.flushHeaders();
      pipeline(response, outgoing, () => {});
    });
    upstream.on('error', () => outgoing.destroy());
    outgoing.on('close', () => upstream.destroy());
    incoming.pipe(upstream);
  });
  proxy.listen(0, '127.0.0.1');
  await once(proxy, 'listening');
  t.after(async () => {
    const closed = once(proxy, 'close');
    proxy.close();
    proxy.closeAllConnections();
    await closed;
  });
  return {
    url: `http://127.0.0.1:${proxy.address().port}`,
    disconnect() {
      assert.ok(messageStream && !messageStream.destroyed, 'the original reply stream is open');
      messageStream.destroy();
    },
  };
}

test('a prompt streams through FastAPI and the reply survives reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'chat');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const prompt = 'What is the status of the lighthouse?';
    const firstChunk = 'The lighthouse is lit.';
    const reply = `${firstChunk} The harbor is clear.`;

    await fillGalleryPrompt(page, server.url, prompt);
    const [response] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname.endsWith('/messages')),
      page.getByRole('button', { name: 'Send', exact: true }).click(),
    ]);
    assert.equal(response.status(), 200);
    assert.match(response.headers()['content-type'], /^text\/event-stream\b/);
    assert.equal(response.request().postDataJSON().content, prompt);
    await page.getByRole('button', { name: 'Conversation', exact: true }).click();

    const assistant = page.locator('.msg.assistant');
    const stop = page.getByRole('button', { name: 'Stop', exact: true });
    const finalReply = assistant.getByText(reply, { exact: true });
    await assistant.getByText(firstChunk, { exact: true }).waitFor();
    await stop.waitFor();
    assert.equal(await finalReply.count(), 0);

    server.releaseEngine();
    await finalReply.waitFor();
    await stop.waitFor({ state: 'hidden' });
    const chatUrl = page.url();
    await page.reload();
    await finalReply.waitFor();
    await page.locator('.msg.user').getByText(prompt, { exact: true }).waitFor();
    assert.equal(await finalReply.count(), 1);
    assert.equal(page.url(), chatUrl);
  } finally {
    await browser.close();
  }
});

test('a reply resumes after a dropped FastAPI stream without duplicate text and survives reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'recovery');
  const proxy = await startDisconnectProxy(t, server.url);
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const prompt = 'What is the status of the lighthouse?';
    const firstChunk = 'The lighthouse is lit.';
    const reply = `${firstChunk} The harbor is clear.`;

    await fillGalleryPrompt(page, proxy.url, prompt);
    const [initial] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname.endsWith('/messages')),
      page.getByRole('button', { name: 'Send', exact: true }).click(),
    ]);
    assert.equal(initial.status(), 200);
    const turnId = initial.headers()['x-turn-id'];
    assert.ok(turnId);
    await page.getByRole('button', { name: 'Conversation', exact: true }).click();

    const assistant = page.locator('.msg.assistant');
    const stop = page.getByRole('button', { name: 'Stop', exact: true });
    const finalReply = assistant.getByText(reply, { exact: true });
    await assistant.getByText(firstChunk, { exact: true }).waitFor();
    await stop.waitFor();

    const turnPath = new URL(initial.url()).pathname.replace(/\/messages$/, '/turn');
    const eventsPath = `${turnPath}/events`;
    await page.route((url) => url.pathname === eventsPath, async (route) => {
      const cursor = Number(route.request().headers()['last-event-id']);
      // Let the next delta reach FastAPI while Chromium is still disconnected.
      server.releaseEngine();
      await page.waitForFunction(async ({ turnPath, cursor }) => {
        const status = await fetch(turnPath);
        return status.ok && (await status.json()).last_event_id > cursor;
      }, { turnPath, cursor }, { polling: 50 });
      await route.continue();
    }, { times: 1 });
    const get = (path) => page.waitForResponse((res) => res.request().method() === 'GET'
      && new URL(res.url()).pathname === path);
    const probe = get(turnPath);
    const reconnect = get(eventsPath);
    proxy.disconnect();
    const [status, resumed] = await Promise.all([probe, reconnect]);
    assert.equal(status.status(), 200);
    const active = await status.json();
    assert.equal(active.running, true);
    assert.equal(active.turn_id, turnId);
    assert.ok(active.last_event_id > 0);
    assert.equal(resumed.status(), 200);
    assert.equal(resumed.headers()['x-turn-id'], turnId);
    assert.equal(resumed.request().headers()['last-event-id'], String(active.last_event_id));

    // The fake holds completion so a final message snapshot cannot hide duplicated deltas.
    await finalReply.waitFor();
    assert.equal(await stop.isVisible(), true);
    assert.deepEqual(await assistant.locator('.msg-text').allTextContents(), [reply]);
    server.releaseEngine();
    await stop.waitFor({ state: 'hidden' });

    const chatUrl = page.url();
    await page.reload();
    await finalReply.waitFor();
    await page.locator('.msg.user').getByText(prompt, { exact: true }).waitFor();
    assert.deepEqual(await assistant.locator('.msg-text').allTextContents(), [reply]);
    assert.equal(page.url(), chatUrl);
  } finally {
    await browser.close();
  }
});

const mainPrompts = ['What is the status of the lighthouse?', 'What about the harbor?'];
const editedPrompt = 'What is the status of the ferry?';

function branchInRail(page, name) {
  return page.locator('.rail-item').filter({ has: page.getByText(name, { exact: true }) });
}

async function assertEchoedThread(page, expectedPrompts) {
  const thread = page.locator('.thread');
  const prompts = thread.locator('.msg.user .msg-text');
  const replies = thread.locator('.msg.assistant .msg-text');
  const expectedReplies = expectedPrompts.map((prompt) => `You said: ${prompt}`);
  await replies.getByText(expectedReplies.at(-1), { exact: true }).waitFor();
  await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden' });
  assert.deepEqual(await prompts.allTextContents(), expectedPrompts);
  assert.deepEqual(await replies.allTextContents(), expectedReplies);
}

async function startBranchedChat(page, url) {
  const [original, followUp] = mainPrompts;
  const send = page.getByRole('button', { name: 'Send', exact: true });
  await fillGalleryPrompt(page, url, original);
  await send.click();
  await page.getByRole('button', { name: 'Conversation', exact: true }).click();
  await assertEchoedThread(page, [original]);
  await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill(followUp);
  await send.click();
  await assertEchoedThread(page, mainPrompts);

  const originalMessage = page.locator('.thread .msg.user').filter({ has: page.getByText(original, { exact: true }) });
  await originalMessage.getByRole('button', { name: 'Edit & branch', exact: true }).click();
  await page.getByRole('textbox', { name: 'Edit your message', exact: true }).fill(editedPrompt);
  const [fork] = await Promise.all([
    page.waitForResponse((res) => res.request().method() === 'POST'
      && new URL(res.url()).pathname.endsWith('/messages')),
    page.getByRole('button', { name: 'Branch from here', exact: true }).click(),
  ]);
  assert.equal(fork.status(), 200);
  const { content, edit_of } = fork.request().postDataJSON();
  assert.equal(content, editedPrompt);
  assert.ok(edit_of);
  await assertEchoedThread(page, [editedPrompt]);
  return new URL(fork.url()).pathname;
}

test('Edit & branch keeps both sets of prompts and replies selectable after reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'echo');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    await startBranchedChat(page, server.url);
    const chatUrl = page.url();
    await page.reload();
    const main = branchInRail(page, 'main');
    const edited = branchInRail(page, 'message 1, edited');
    await main.click();
    await assertEchoedThread(page, mainPrompts);
    assert.equal(await main.getAttribute('aria-current'), 'true');
    await edited.click();
    await assertEchoedThread(page, [editedPrompt]);
    assert.equal(await edited.getAttribute('aria-current'), 'true');
    assert.equal(page.url(), chatUrl);
  } finally {
    await browser.close();
  }
});

test('a follow-up on an older branch stays there with its reply after reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'echo');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const messagesPath = await startBranchedChat(page, server.url);
    const branchesUrl = new URL(messagesPath.replace(/\/messages$/, '/branches'), server.url);
    const snapshot = await page.request.get(branchesUrl.href);
    assert.equal(snapshot.status(), 200);
    const originalBranch = (await snapshot.json()).find((branch) => branch.name === 'main');
    assert.ok(originalBranch?.leaf_id);
    assert.equal(originalBranch.latest, false);

    const main = branchInRail(page, 'main');
    const edited = branchInRail(page, 'message 1, edited');
    await main.click();
    await assertEchoedThread(page, mainPrompts);
    assert.equal(await main.getAttribute('aria-current'), 'true');

    const followUp = 'Is the dock open tonight?';
    await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill(followUp);
    const [response] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname === messagesPath),
      page.getByRole('button', { name: 'Send', exact: true }).click(),
    ]);
    assert.equal(response.status(), 200);
    const { content, parent_id } = response.request().postDataJSON();
    assert.equal(content, followUp);
    assert.equal(parent_id, originalBranch.leaf_id);
    const continuedPrompts = [...mainPrompts, followUp];
    await assertEchoedThread(page, continuedPrompts);

    await page.reload();
    await edited.click();
    await assertEchoedThread(page, [editedPrompt]);
    await main.click();
    await assertEchoedThread(page, continuedPrompts);
    assert.equal(await main.getAttribute('aria-current'), 'true');
  } finally {
    await browser.close();
  }
});

async function newLivePage(browser) {
  const page = await browser.newPage();
  page.setDefaultTimeout(10_000);
  await page.route('https://fonts.googleapis.com/**', (route) => route.abort());
  // Artifact responses are immutable. Force reload to fetch the stored bytes from FastAPI.
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Network.setCacheDisabled', { cacheDisabled: true });
  return page;
}

async function readImage(image) {
  await image.waitFor();
  return image.evaluate(async (img) => {
    await img.decode();
    return { src: img.currentSrc, width: img.naturalWidth, height: img.naturalHeight };
  });
}

async function assertImageSurvivesReload(page, image, expected) {
  const imageUrl = page.url();
  const [reloaded] = await Promise.all([
    page.waitForResponse((res) => res.url() === expected.src && res.request().resourceType() === 'image'),
    page.reload(),
  ]);
  assert.equal(reloaded.status(), 200);
  assert.equal(reloaded.headers()['content-type'], 'image/png');
  assert.deepEqual(await readImage(image), expected);
  assert.equal(page.url(), imageUrl);
  return reloaded;
}

// An 8 × 6 PNG split between teal and gold.
const attachmentPng = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAgAAAAGCAIAAABxZ0isAAAAGklEQVR4nGMUzKtjgIFbbvvgbCY4Cw3QQwIAlAwC55UMe7EAAAAASUVORK5CYII=',
  'base64',
);

async function attachHarborImage(page, additionalFiles = []) {
  await page.getByRole('button', { name: 'Attach images', exact: true }).click();
  const [chooser] = await Promise.all([
    page.waitForEvent('filechooser'),
    page.getByRole('menuitem', { name: /^Upload from this device/ }).click(),
  ]);
  await chooser.setFiles([{ name: 'harbor.png', mimeType: 'image/png', buffer: attachmentPng }, ...additionalFiles]);
  await page.getByRole('button', { name: 'Remove harbor', exact: true }).waitFor();
}

async function createLiveConversation(page, url, title) {
  const created = await page.request.post(`${url}/v1/conversations`, { data: { title } });
  assert.equal(created.status(), 201);
  return created.json();
}

async function assertAttachmentReplySurvivesReload(page, prompt, attachment) {
  const assistant = page.locator('.thread .msg.assistant .msg-text');
  const reply = assistant.getByText(/\(saw 1 image\)$/);
  await reply.waitFor();
  await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden' });
  const replyText = await reply.textContent();
  assert.ok(replyText.startsWith(`You said: ${prompt}`));
  const user = page.locator('.thread .msg.user').filter({ has: page.getByText(prompt, { exact: true }) });
  const thumbnail = user.getByRole('link', { name: attachment.label, exact: true }).locator('img');
  const image = await readImage(thumbnail);
  assert.deepEqual(image, { src: new URL(attachment.content_url, page.url()).href, width: 8, height: 6 });

  const reloaded = await assertImageSurvivesReload(page, thumbnail, image);
  assert.deepEqual(await reloaded.body(), attachmentPng);
  await assistant.getByText(replyText, { exact: true }).waitFor();
  assert.deepEqual(await reply.allTextContents(), [replyText]);
  assert.equal(await user.count(), 1);
}

test('the fake engine sees an uploaded image and the attachment and reply survive reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'echo');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const prompt = 'What do you see in this image?';
    await fillGalleryPrompt(page, server.url, prompt);
    await attachHarborImage(page);

    const [upload, message] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname.endsWith('/artifacts')),
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname.endsWith('/messages')),
      page.getByRole('button', { name: 'Send', exact: true }).click(),
    ]);
    assert.equal(upload.status(), 201);
    const attachment = await upload.json();
    assert.equal(message.status(), 200);
    const { content, attachments } = message.request().postDataJSON();
    assert.equal(content, prompt);
    assert.deepEqual(attachments, [attachment.id]);

    await page.getByRole('button', { name: 'Conversation', exact: true }).click();
    await assertAttachmentReplySurvivesReload(page, prompt, attachment);
  } finally {
    await browser.close();
  }
});

test('a refused Send reuses the uploaded attachment on retry and survives reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'chat');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const { id } = await createLiveConversation(page, server.url, 'Attachment retry');
    const messagesPath = `/v1/conversations/${id}/messages`;
    const artifactsPath = `/v1/conversations/${id}/artifacts`;
    const isPost = (request, path) => request.method() === 'POST' && new URL(request.url()).pathname === path;
    let uploadCount = 0;
    page.on('request', (request) => {
      if (isPost(request, artifactsPath)) uploadCount += 1;
    });

    await page.goto(`${server.url}/#/c/${id}/chat`);
    await page.locator('.thread-empty').waitFor();
    const prompt = 'What do you see in this image?';
    const editor = page.getByRole('textbox', { name: 'Prompt', exact: true });
    const send = page.getByRole('button', { name: 'Send', exact: true });
    await editor.fill(prompt);
    await attachHarborImage(page);

    // Another client occupies this conversation after the composer has loaded.
    const background = await fetch(`${server.url}${messagesPath}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content: 'What is the status of the lighthouse?' }),
      signal: AbortSignal.timeout(30_000),
    });
    assert.equal(background.status, 200);
    const [upload, refused] = await Promise.all([
      page.waitForResponse((res) => isPost(res.request(), artifactsPath)),
      page.waitForResponse((res) => isPost(res.request(), messagesPath)),
      send.click(),
    ]);
    assert.equal(upload.status(), 201);
    const attachment = await upload.json();
    assert.equal(refused.status(), 409);
    const conflict = await refused.json();
    assert.equal(conflict.code, 'conflict');
    assert.equal(conflict.turn_id, background.headers.get('x-turn-id'));
    const firstAttempt = refused.request().postDataJSON();
    assert.equal(firstAttempt.content, prompt);
    assert.deepEqual(firstAttempt.attachments, [attachment.id]);
    await page.getByText('A turn is already running here. Stop it or wait for it to finish.', { exact: true }).waitFor();
    assert.equal(await editor.textContent(), prompt);
    await page.getByRole('button', { name: 'Remove harbor', exact: true }).waitFor();

    server.releaseEngine();
    assert.match(await background.text(), /^event: done\r?$/m);
    const [retry] = await Promise.all([
      page.waitForResponse((res) => isPost(res.request(), messagesPath)),
      send.click(),
    ]);
    assert.equal(retry.status(), 200);
    const repeated = retry.request().postDataJSON();
    assert.equal(repeated.content, prompt);
    assert.deepEqual(repeated.attachments, firstAttempt.attachments);
    await assertAttachmentReplySurvivesReload(page, prompt, attachment);
    assert.equal(uploadCount, 1);
  } finally {
    await browser.close();
  }
});

test('an attachment picked from the artifact library reaches the fake engine and survives reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'echo');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const source = await createLiveConversation(page, server.url, 'Library source');
    const upload = await page.request.post(`${server.url}/v1/conversations/${source.id}/artifacts`, {
      multipart: { file: { name: 'harbor.png', mimeType: 'image/png', buffer: attachmentPng } },
    });
    assert.equal(upload.status(), 201);
    const original = await upload.json();
    const target = await createLiveConversation(page, server.url, 'Library attachment');

    await page.goto(`${server.url}/#/c/${target.id}/chat`);
    await page.locator('.thread-empty').waitFor();
    const prompt = 'What do you see in this library image?';
    await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill(prompt);
    await page.getByRole('button', { name: 'Attach images', exact: true }).click();
    await page.getByRole('menuitem', { name: /^From the artifact library/ }).click();
    const picker = page.getByRole('dialog', { name: 'From the artifact library' });
    await picker.getByRole('img', { name: source.title, exact: true }).click();
    await picker.getByRole('button', { name: 'Add 1 image', exact: true }).click();
    await page.getByRole('button', { name: `Remove lib-${original.label}`, exact: true }).waitFor();

    const [imported, message] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname === '/v1/artifact-library/import'),
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname === `/v1/conversations/${target.id}/messages`),
      page.getByRole('button', { name: 'Send', exact: true }).click(),
    ]);
    assert.equal(imported.status(), 201);
    const { conversation_id, ref } = imported.request().postDataJSON();
    assert.equal(conversation_id, target.id);
    assert.equal(ref.artifact_id, original.id);
    const attachment = await imported.json();
    assert.equal(attachment.conversation_id, target.id);
    assert.notEqual(attachment.id, original.id);
    assert.equal(attachment.sha256, original.sha256);
    assert.equal(message.status(), 200);
    const { content, attachments } = message.request().postDataJSON();
    assert.equal(content, prompt);
    assert.deepEqual(attachments, [attachment.id]);

    await assertAttachmentReplySurvivesReload(page, prompt, attachment);
  } finally {
    await browser.close();
  }
});

test('an image mention sent through FastAPI opens the intended attachment after reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'echo');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const prefix = 'What do you see in';
    const otherImage = Buffer.from( // A distinct 6 × 8 PNG.
      'iVBORw0KGgoAAAANSUhEUgAAAAYAAAAICAIAAABVpBlvAAAAFElEQVR4nGOsM1NhQAVMaPwBEQIAhEIA6HaXGzMAAAAASUVORK5CYII=',
      'base64',
    );
    await fillGalleryPrompt(page, server.url, prefix);
    await attachHarborImage(page, [{ name: 'lighthouse.png', mimeType: 'image/png', buffer: otherImage }]);

    const editor = page.getByRole('textbox', { name: 'Prompt', exact: true });
    await editor.press('End');
    await page.keyboard.insertText(' @har');
    const picker = page.getByRole('listbox', { name: 'Images and LoRAs', exact: true });
    await picker.getByRole('option', { name: /^harbor/ }).click();
    await editor.locator('.mention[data-ref="harbor"]').waitFor();

    const uploads = [];
    page.on('response', (res) => {
      if (res.request().method() === 'POST' && new URL(res.url()).pathname.endsWith('/artifacts')) uploads.push(res);
    });
    const [message] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname.endsWith('/messages')),
      page.getByRole('button', { name: 'Send', exact: true }).click(),
    ]);
    assert.equal(message.status(), 200);
    assert.deepEqual(uploads.map((res) => res.status()), [201, 201]);
    const [harbor, lighthouse] = await Promise.all(uploads.map((res) => res.json()));
    assert.deepEqual([harbor.metadata.original_filename, lighthouse.metadata.original_filename], ['harbor.png', 'lighthouse.png']);
    const { content, attachments } = message.request().postDataJSON();
    assert.equal(content, `${prefix} @${harbor.label}`);
    assert.deepEqual(attachments, [harbor.id, lighthouse.id]);

    await page.getByRole('button', { name: 'Conversation', exact: true }).click();
    const reply = page.locator('.thread .msg.assistant .msg-text').getByText(/\(saw 2 images\)$/);
    await reply.waitFor();
    await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden' });
    assert.ok((await reply.textContent()).includes(content));

    await page.reload();
    const mention = page.locator('.thread .msg.user .msg-text')
      .getByRole('link', { name: `Open ${harbor.label}`, exact: true });
    const imageHash = `#/c/${harbor.conversation_id}/${harbor.label}`;
    assert.equal(await mention.getAttribute('href'), imageHash);
    await mention.click();
    await page.waitForURL((url) => url.hash === imageHash);

    const stage = page.locator('.viewer .stage-row > .stage').first();
    const shown = await readImage(stage.getByRole('img', { name: harbor.label, exact: true }));
    assert.deepEqual(shown, { src: new URL(harbor.content_url, server.url).href, width: 8, height: 6 });
    const other = page.getByRole('option', { name: lighthouse.label, exact: true });
    await other.waitFor();
    assert.equal(await other.getAttribute('aria-selected'), 'false');
  } finally {
    await browser.close();
  }
});

test('a weighted LoRA mention reaches the image engine through FastAPI and survives reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'lora');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const prompt = 'Draw a harbor at dusk';
    const weight = 0.6;
    await fillGalleryPrompt(page, server.url, prompt);
    const options = page.getByRole('button', { name: 'Quick options', exact: true });
    await options.click();
    await page.locator('.lora-picks').getByRole('button', { name: /^ink\b/ }).waitFor();
    await options.click();

    const editor = page.getByRole('textbox', { name: 'Prompt', exact: true });
    await editor.press('End');
    await page.keyboard.insertText(' @lora:ink');
    const picker = page.getByRole('listbox', { name: 'Images and LoRAs', exact: true });
    await picker.getByRole('option', { name: /^ink\b/ }).click();
    const chip = editor.locator('.lora-mention[data-lora="ink"]');
    await chip.click();
    const weightInput = page.getByRole('spinbutton', { name: 'ink weight', exact: true });
    await weightInput.fill(String(weight));
    await weightInput.press('Enter');
    await chip.getByText(`×${weight}`, { exact: true }).waitFor();

    const [message] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname.endsWith('/messages')),
      page.getByRole('button', { name: 'Send', exact: true }).click(),
    ]);
    assert.equal(message.status(), 200);
    assert.equal(message.request().postDataJSON().content, `${prompt} @lora:ink:${weight}`);

    const stage = page.locator('.viewer .stage-row > .stage').first();
    await stage.locator('.stage-steps').waitFor();
    const requests = await page.request.get(`${server.imageEngineUrl}/_test/generation-requests`);
    assert.equal(requests.status(), 200);
    assert.deepEqual((await requests.json()).map((request) => request.lora), [
      [{ path: 'style/ink.safetensors', multiplier: weight }],
    ]);
    server.releaseEngine();
    await stage.locator('.label-chip').getByText('img-1', { exact: true }).waitFor();
    const generated = await readImage(stage.locator('img.zoom-pic:not(.under)'));
    assert.deepEqual([generated.width, generated.height], [256, 256]);

    await page.getByRole('button', { name: 'Conversation', exact: true }).click();
    const saved = page.locator('.thread .msg.user .msg-text .lora-mention[data-lora="ink"]');
    await saved.getByText(`×${weight}`, { exact: true }).waitFor();
    await page.getByRole('button', { name: 'Stop', exact: true }).waitFor({ state: 'hidden' });
    await page.reload();
    await saved.getByText('ink', { exact: true }).waitFor();
    await saved.getByText(`×${weight}`, { exact: true }).waitFor();
    assert.equal(await saved.count(), 1);
  } finally {
    await browser.close();
  }
});

test('an image generated through FastAPI appears in the viewer and survives reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'echo');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const subject = 'a lighthouse at dusk';
    await fillGalleryPrompt(page, server.url, `Draw ${subject}`);
    await page.getByRole('button', { name: 'Send', exact: true }).click();

    const stage = page.locator('.viewer .stage-row > .stage').first();
    const image = stage.getByRole('img', { name: subject, exact: true });
    await stage.locator('.stage-steps').waitFor();
    assert.equal(await image.count(), 0);
    server.releaseEngine();

    const generated = await readImage(image);
    assert.equal(new URL(generated.src).origin, server.url);
    assert.match(new URL(generated.src).pathname, /^\/v1\/artifacts\/[^/]+\/content$/);
    assert.deepEqual([generated.width, generated.height], [256, 256]);
    assert.match(new URL(page.url()).hash, /^#\/c\/[^/]+\/img-1$/);
    await assertImageSurvivesReload(page, image, generated);
  } finally {
    await browser.close();
  }
});

async function generateSourceImage(page, server) {
  const subject = 'a lighthouse at dusk';
  await fillGalleryPrompt(page, server.url, `Draw ${subject}`);
  await page.getByRole('button', { name: 'Send', exact: true }).click();
  const stage = page.locator('.viewer .stage-row > .stage').first();
  await stage.locator('.stage-steps').waitFor();
  server.releaseEngine();
  const original = await readImage(stage.getByRole('img', { name: subject, exact: true }));
  const originalHash = new URL(page.url()).hash;
  assert.match(originalHash, /^#\/c\/[^/]+\/img-1$/);
  return { original, originalHash, subject };
}

async function assertEditInViewer(page, change, original, originalHash, source) {
  const result = page.getByRole('img', { name: change, exact: true });
  const frame = page.locator('.thread .fig-frame').filter({ has: result });
  const label = await frame.locator('.label-chip').textContent();
  assert.match(label, /^img-\d+$/);
  await frame.click();
  const stage = page.locator('.viewer .stage-row > .stage').first();
  const image = stage.getByRole('img', { name: change, exact: true });
  const edited = await readImage(image);
  assert.notEqual(edited.src, original.src);
  assert.equal(new URL(page.url()).hash, originalHash.replace(/img-1$/, label));
  const lineage = page.locator('.viewer .side-meta').getByText(source, { exact: true });
  await lineage.waitFor();

  await assertImageSurvivesReload(page, image, edited);
  await lineage.waitFor();
}

test('an image edited through FastAPI appears in the viewer and survives reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'echo');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const { original, originalHash } = await generateSourceImage(page, server);
    const change = 'make the sky violet';
    await page.getByRole('button', { name: 'Conversation', exact: true }).click();
    await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill(`Edit img-1: ${change}`);
    await page.getByRole('button', { name: 'Send', exact: true }).click();
    await assertEditInViewer(page, change, original, originalHash, 'edit of img-1');
  } finally {
    await browser.close();
  }
});

test('a painted mask is used for an edit through FastAPI and the edited image survives reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'echo');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const { original, originalHash } = await generateSourceImage(page, server);
    const sourceId = new URL(original.src).pathname.split('/').at(-2);
    await page.getByRole('button', { name: 'Mask', exact: true }).click();
    const quickOptions = page.getByRole('button', { name: 'Quick options', exact: true });
    await quickOptions.click();
    await page.getByRole('button', { name: 'Raw', exact: true }).click();
    await quickOptions.click();

    const size = `${original.width}×${original.height}`;
    await page.getByText(`0% of image · ${size}`, { exact: true }).waitFor();
    const { x, y, width, height } = await page.locator('.mask-surface').boundingBox();
    const strokeY = y + height * 0.25;
    await page.mouse.move(x + width * 0.25, strokeY);
    await page.mouse.down();
    await page.mouse.move(x + width * 0.75, strokeY, { steps: 4 });
    await page.mouse.up();
    await page.getByText(/^[1-9]\d*% of image · /).waitFor();

    const change = 'replace the painted sky with violet clouds';
    await page.getByRole('textbox', { name: 'Prompt', exact: true }).fill(change);
    const [upload, message] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).searchParams.get('kind') === 'mask'),
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname.endsWith('/messages')),
      page.getByRole('button', { name: 'Send', exact: true }).click(),
    ]);
    assert.equal(upload.status(), 201);
    const mask = await upload.json();
    assert.deepEqual([mask.kind, mask.metadata.mask_for], ['mask', 'img-1']);
    assert.match(mask.label, /^mask-\d+$/);
    assert.deepEqual([mask.width, mask.height], [original.width, original.height]);
    assert.equal(message.status(), 200);
    const sent = message.request().postDataJSON();
    assert.equal(sent.content, change);
    assert.equal(sent.mode, 'raw');
    assert.equal(sent.image_options.mask, mask.label);
    assert.deepEqual(sent.attachments, [sourceId, mask.id]);
    await assertEditInViewer(page, change, original, originalHash, `edit of img-1 + mask ${mask.label}`);
  } finally {
    await browser.close();
  }
});

test('retrying an image through FastAPI creates a separate branch that survives reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'echo');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    const { original, originalHash, subject } = await generateSourceImage(page, server);
    const [response] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname.endsWith('/retry')),
      page.getByRole('button', { name: 'Retry', exact: true }).click(),
    ]);
    assert.equal(response.status(), 200);
    assert.match(response.headers()['content-type'], /^text\/event-stream\b/);
    await page.waitForURL(`${server.url}/${originalHash.replace(/img-1$/, 'chat')}`);

    const retryName = 'retry of img-1';
    const figure = (label) => page.locator('.thread .fig-frame').filter({ has: page.getByText(label, { exact: true }) });
    const main = branchInRail(page, 'main');
    const retry = branchInRail(page, retryName);
    const originalFigure = figure('img-1');
    const retryFigure = figure('img-2');
    await retryFigure.waitFor();
    await retry.and(page.locator('[aria-current="true"]')).waitFor();
    assert.equal(await originalFigure.count(), 0);

    await main.click();
    await originalFigure.waitFor();
    assert.equal(await retryFigure.count(), 0);
    const source = await originalFigure.getByRole('img', { name: subject, exact: true }).getAttribute('src');
    assert.equal(new URL(source, page.url()).href, original.src);

    await retry.click();
    await retryFigure.click();
    const stage = page.locator('.viewer .stage-row > .stage').first();
    const image = stage.getByRole('img', { name: subject, exact: true });
    const retried = await readImage(image);
    assert.notEqual(retried.src, original.src);
    assert.equal(new URL(page.url()).hash, originalHash.replace(/img-1$/, 'img-2'));
    const branchLabel = page.locator('.viewer .side-meta').getByText(`branch · ${retryName}`, { exact: true });
    await branchLabel.waitFor();
    await assertImageSurvivesReload(page, image, retried);
    await branchLabel.waitFor();
  } finally {
    await browser.close();
  }
});

test('cancelling a running image job through FastAPI leaves the viewer empty after reload', { timeout: 75_000 }, async (t) => {
  const server = await startServer(t, 'echo');
  const browser = await chromium.launch();
  try {
    const page = await newLivePage(browser);
    await fillGalleryPrompt(page, server.url, 'Draw a lighthouse at dusk');
    const [generation] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && new URL(res.url()).pathname.endsWith('/messages')),
      page.getByRole('button', { name: 'Send', exact: true }).click(),
    ]);
    assert.equal(generation.status(), 200);
    const conversationPath = new URL(generation.url()).pathname.replace(/\/messages$/, '');
    const stage = page.locator('.viewer .stage-row > .stage').first();
    await stage.getByText('img-1 · STEP 1', { exact: true }).waitFor();
    const viewerUrl = page.url();

    const cancel = page.getByRole('button', { name: 'Cancel job', exact: true });
    const [response] = await Promise.all([
      page.waitForResponse((res) => res.request().method() === 'POST'
        && /^\/v1\/jobs\/[^/]+\/cancel$/.test(new URL(res.url()).pathname)),
      cancel.click(),
    ]);
    assert.equal(response.status(), 200);
    const job = await response.json();
    assert.equal(job.status, 'cancelled');
    assert.deepEqual(job.outputs, []);

    // The fake engine is still at step one. Check that the adapter forwarded Cancel before releasing it.
    const engineResponse = await page.request.get(`${server.imageEngineUrl}/sdcpp/v1/jobs/${job.engine_job_id}`);
    assert.equal(engineResponse.status(), 200);
    const engineJob = await engineResponse.json();
    assert.equal(engineJob.status, 'generating');
    assert.equal(engineJob.cancel_requested, true);
    server.releaseEngine();

    await cancel.waitFor({ state: 'hidden' });
    await page.locator('.viewer .pbar-busy').waitFor({ state: 'hidden' });

    const load = (resource) => page.waitForResponse((res) => res.request().method() === 'GET'
      && new URL(res.url()).pathname === `${conversationPath}/${resource}`);
    const [artifacts, jobs] = await Promise.all([load('artifacts'), load('jobs'), page.reload()]);
    assert.equal(artifacts.status(), 200);
    assert.deepEqual((await artifacts.json()).items, []);
    assert.equal(jobs.status(), 200);
    const [savedJob] = (await jobs.json()).items;
    assert.deepEqual([savedJob.id, savedJob.status, savedJob.outputs], [job.id, 'cancelled', []]);

    await page.locator('.viewer .topbar-meta').getByText(/no images yet/).waitFor();
    assert.equal(await stage.locator('img.zoom-pic[src]').count(), 0);
    assert.equal(await cancel.isVisible(), false);
    assert.equal(page.url(), viewerUrl);
  } finally {
    await browser.close();
  }
});
