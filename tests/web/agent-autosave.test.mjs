import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

const id = 'autosave-agent';
const path = `/v1/agents/${id}`;
const originalName = 'Example agent';
const newName = 'Renamed agent';
const defaultPrompt = 'Describe images clearly.';
const draft = 'Keep descriptions short. Ask before editing an image.';

async function agentCard(t, patchAgent) {
  let agent = {
    id, name: originalName, own_files: false, ready: false, missing: [], problems: [], tags: [],
    portrait: { monogram: 'E', images: [] }, files: [], tool_list: [],
    sampling: {}, engine_sampling: {}, system_prompt: defaultPrompt, default_system_prompt: defaultPrompt,
    system_prompt_custom: false, notes: '',
  };
  const patches = [];
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents': return respond({ items: [agent], engines: [] });
      case 'GET /v1/hub/downloads': return respond([]);
      case `GET ${path}`: return respond(agent);
      case `PATCH ${path}`: {
        const patch = request.postDataJSON();
        patches.push(patch);
        return patchAgent(patch, respond, (fields) => {
          agent = { ...agent, ...fields };
          if ('system_prompt' in fields) {
            agent.system_prompt_custom = !!fields.system_prompt;
            agent.system_prompt = fields.system_prompt || defaultPrompt;
          }
          return respond(agent);
        });
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });

  await page.goto(`${origin}/#/agents/${id}`);
  const prompt = page.getByRole('textbox', { name: 'System prompt', exact: true });
  await prompt.waitFor();
  return { page, errors, patches, prompt };
}

test('the system prompt survives a delayed rename and saves exactly once on blur', { timeout: 20_000 }, async (t) => {
  const renameStarted = Promise.withResolvers();
  const releaseRename = Promise.withResolvers();
  const { page, errors, patches, prompt } = await agentCard(t, (patch, _respond, save) => {
    if (patch.name) {
      renameStarted.resolve();
      return releaseRename.promise.then(() => save(patch));
    }
    return save(patch);
  });
  try {
    await page.getByRole('textbox', { name: 'Name', exact: true }).first().fill(newName);
    await prompt.focus();
    await renameStarted.promise;
    await prompt.fill(draft);
    assert.deepEqual(patches, [{ name: newName }]);

    releaseRename.resolve();
    await page.waitForFunction((name) => document.title.startsWith(name + ' ·'), newName);
    assert.equal(await prompt.inputValue(), draft);
    assert.equal(await prompt.evaluate((el) => el === document.activeElement), true);
    assert.deepEqual(patches, [{ name: newName }]);

    await prompt.blur();
    await page.getByTitle('Back to the built-in prompt', { exact: true }).waitFor();
    await prompt.focus();
    await prompt.blur();
    assert.equal(await prompt.inputValue(), draft);
    assert.deepEqual(patches, [{ name: newName }, { system_prompt: draft }]);
    assert.deepEqual(errors, []);
  } finally {
    releaseRename.resolve();
  }
});

test('a rejected system prompt save keeps the draft available for retry', { timeout: 20_000 }, async (t) => {
  let attempts = 0;
  const { page, errors, patches, prompt } = await agentCard(t, (patch, respond, save) => {
    if (++attempts === 1) return respond({ detail: 'Could not save the system prompt' }, 503);
    return save(patch);
  });
  await prompt.fill(draft);
  await prompt.blur();
  const alert = page.getByRole('alert').filter({ hasText: 'Could not save the system prompt' });
  await alert.waitFor();
  assert.equal(await prompt.inputValue(), draft);
  assert.deepEqual(patches, [{ system_prompt: draft }]);

  await alert.getByRole('button', { name: 'Retry', exact: true }).click();
  const reset = page.getByTitle('Back to the built-in prompt', { exact: true });
  await reset.waitFor();
  assert.equal(await prompt.inputValue(), draft);
  assert.deepEqual(patches, [{ system_prompt: draft }, { system_prompt: draft }]);

  await reset.click();
  await reset.waitFor({ state: 'hidden' });
  assert.equal(await prompt.inputValue(), defaultPrompt);
  assert.deepEqual(patches, [{ system_prompt: draft }, { system_prompt: draft }, { system_prompt: '' }]);
  assert.deepEqual(errors, []);
});
