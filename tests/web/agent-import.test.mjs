import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

async function startImport(t, { rejectProjector = false } = {}) {
  const model = { id: 'model-Q4_K_M.gguf', name: 'Model Q4_K_M', quant: 'Q4_K_M', size_bytes: 4e9 };
  const projector = { id: 'mmproj-F16.gguf', name: 'Vision F16', quant: 'F16', size_bytes: 3e8 };
  const repo = 'test/vision-agent';
  const sha = 'agent-revision';
  const engine = { name: 'llama', kind: 'local', launchable: true, default: true };
  const agent = {
    id: 'imported-agent', name: 'Example agent', engine: engine.name, engine_set: engine.name,
    own_files: true, ready: false, missing: ['model', 'mmproj'], problems: [], tags: [],
    portrait: { monogram: 'E', images: [] }, source: { repo }, quant: model.quant,
    files: [
      { key: 'model', what: 'Model', flag: '-m', required: true },
      { key: 'mmproj', what: 'Vision projector', flag: '--mmproj', required: true },
    ],
    tool_list: [], sampling: {}, engine_sampling: {}, system_prompt: '',
  };
  const detection = {
    kind: 'ref', repo, sha, name: agent.name, models: [model], projectors: [projector],
    fit: { vision: true, tools: true, allowed: true, problems: [], notes: [] },
  };
  const creates = [];
  const downloads = [];
  const jobs = [];
  const { page, errors } = await openBrowser(t, (request, { pathname }, respond) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents': return respond({ items: creates.length ? [agent] : [], engines: [engine] });
      case 'POST /v1/agents/detect': return respond(detection);
      case `GET /v1/agents/${agent.id}`: return respond(agent);
      case 'POST /v1/agents':
        creates.push(request.postDataJSON());
        return respond(agent, 201);
      case 'GET /v1/hub/repo':
        return respond({ id: repo, sha, variants: [
          { ...model, component: 'model', format: 'gguf' },
          { ...projector, component: 'mmproj', format: 'gguf' },
        ] });
      case 'GET /v1/hub/downloads': return respond([...jobs].reverse());
      case 'POST /v1/hub/downloads': {
        const body = request.postDataJSON();
        downloads.push(body);
        if (rejectProjector && body.key === 'mmproj' && downloads.filter(({ key }) => key === 'mmproj').length === 1) {
          return respond({ detail: 'Could not queue the vision projector' }, 503);
        }
        const job = {
          id: `job-${jobs.length}`, state: 'queued', assign: [`agent:${body.agent}.${body.key}`],
          done_bytes: 0, total_bytes: body.key === 'mmproj' ? projector.size_bytes : model.size_bytes,
        };
        jobs.push(job);
        return respond(job, 202);
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });

  await page.goto(`${origin}/#/agents`);
  await page.getByText('No agents yet', { exact: true }).waitFor();
  await page.getByRole('button', { name: 'Add an agent', exact: true }).first().click();
  const wizard = page.getByRole('dialog', { name: 'Add an agent' });
  await wizard.getByRole('textbox', { name: 'A model file on this machine' }).fill(repo);
  await wizard.getByRole('button', { name: 'Next: check it' }).click();
  await wizard.getByRole('button', { name: 'Next: persona' }).click();
  await Promise.all([
    page.waitForResponse((response) => response.url() === `${origin}/v1/hub/downloads`
      && response.request().method() === 'POST' && response.request().postDataJSON().key === 'mmproj'),
    wizard.getByRole('button', { name: /^Make it/ }).click(),
  ]);
  return { page, wizard, agent, repo, model, creates, downloads, jobs, errors };
}

test('retrying a failed agent import download request reuses the saved agent', { timeout: 30_000 }, async (t) => {
  const { page, wizard, agent, repo, model, creates, downloads, errors } = await startImport(t, { rejectProjector: true });
  const { id } = agent;
  const initialRequests = [[id, 'model'], [id, 'mmproj']];
  assert.equal(creates.length, 1);
  assert.deepEqual(downloads.map(({ agent, key }) => [agent, key]), initialRequests);
  await wizard.getByRole('alert').getByText('Could not queue the vision projector', { exact: false }).waitFor({ timeout: 5_000 });

  await wizard.getByRole('button', { name: 'Retry failed downloads' }).click();
  await page.waitForURL(`**/#/agents/${id}`);
  const name = page.getByRole('textbox', { name: 'Name', exact: true }).first();
  assert.equal(await name.inputValue(), agent.name);
  assert.deepEqual(creates, [{ name: agent.name, engine: agent.engine, system_prompt: null, ref: `${repo}:${model.quant}` }]);
  assert.deepEqual(downloads.map(({ agent, key }) => [agent, key]), [...initialRequests, initialRequests[1]]);
  assert.deepEqual(downloads[2], downloads[1]);
  assert.deepEqual(errors, []);
});

test('a background download that fails can be retried from the saved agent', { timeout: 30_000 }, async (t) => {
  const { page, agent, creates, downloads, jobs, errors } = await startImport(t);
  await page.waitForURL(`**/#/agents/${agent.id}`);
  const row = page.locator('#ag-files .mc-file').filter({ hasText: 'Vision projector' });
  await row.getByText('↓ 0%', { exact: true }).waitFor();
  const job = jobs.find(({ assign }) => assign.includes(`agent:${agent.id}.mmproj`));
  job.state = 'failed';
  job.error = 'The connection closed';
  await row.getByText('Download failed. The connection closed', { exact: false }).waitFor({ timeout: 5_000 });

  await row.getByRole('button', { name: 'Set', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Hugging Face…' }).click();
  const hub = page.getByRole('dialog', { name: 'Vision projector from Hugging Face' });
  await Promise.all([
    page.waitForResponse((response) => response.url() === `${origin}/v1/hub/downloads` && response.request().method() === 'POST'),
    hub.getByRole('button', { name: 'Get it' }).click(),
  ]);
  assert.equal(creates.length, 1);
  assert.equal(downloads.length, 3);
  assert.equal(downloads[2].agent, agent.id);
  assert.deepEqual(downloads[2], downloads[1]);
  assert.deepEqual(errors, []);
});
