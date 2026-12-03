import assert from 'node:assert/strict';
import test from 'node:test';
import { openBrowser, origin } from './browser-fixture.mjs';

async function startImport(t, { rejectEncoder = false } = {}) {
  const id = 'imported-model';
  const path = '/weights/example.gguf';
  const main = { id: 'diffusion_model', flag: '--diffusion-model', what: 'Diffusion model', required: true, sources: [] };
  const encoder = { id: 't5xxl', flag: '--t5xxl', what: 'Text encoder', required: true, sources: ['test/encoder/encoder.gguf'] };
  const decoder = { id: 'vae', flag: '--vae', what: 'Decoder', required: true, sources: ['test/decoder/decoder.safetensors'] };
  const family = { id: 'example', name: 'Example family', slots: [main, encoder, decoder], defaults: {}, capabilities: ['t2i'] };
  const guesses = [{ family: family.id, name: family.name, score: 1, reasons: ['Matched the checkpoint'] }];
  const card = {
    id, name: 'Example model', family: family.id, family_name: family.name, main_file: path,
    components: family.slots.map(({ id: slot, ...fields }) => ({
      ...fields, slot, path: slot === main.id ? path : null, shared_with: [],
    })),
    missing: [encoder.id, decoder.id], problems: [], warnings: [], engines: [], tags: [],
    capabilities: ['t2i'], detected: guesses, defaults: {}, presets: {},
    launch: { model_args: {}, extra_args: [] }, recent_images: [],
  };
  const creates = [];
  const downloads = [];
  const jobs = [];

  const { page, errors } = await openBrowser(t, (request, { pathname, searchParams }, respond) => {
    switch (`${request.method()} ${pathname}`) {
      case 'GET /v1/backends': return respond([]);
      case 'GET /v1/agents': return respond({ items: [] });
      case 'GET /v1/models': return respond({ items: creates.length ? [card] : [], families: [family], components: [], engines: [] });
      case 'GET /v1/models/families': return respond([family]);
      case `GET /v1/models/families/${family.id}`: return respond(family);
      case `GET /v1/models/${id}`: return respond(card);
      case 'POST /v1/models/detect': return respond({ name: card.name, guesses });
      case 'POST /v1/models':
        creates.push(request.postDataJSON());
        return respond(card, 201);
      case 'GET /v1/hub/repo': {
        const ref = searchParams.get('ref');
        const [owner, repo, file] = ref.split('/');
        return respond({ id: `${owner}/${repo}`, sha: 'revision', roles: [], variants: [{ id: file, name: file }] });
      }
      case 'GET /v1/hub/downloads': return respond(jobs);
      case 'POST /v1/hub/downloads': {
        const body = request.postDataJSON();
        downloads.push(body);
        if (rejectEncoder && body.key === encoder.id && downloads.filter(({ key }) => key === encoder.id).length === 1) {
          return respond({ detail: 'Could not queue the encoder download' }, 503);
        }
        const job = { id: `job-${jobs.length}`, state: 'queued', assign: [`model:${body.model}.${body.key}`] };
        jobs.push(job);
        return respond(job, 202);
      }
      default: return respond({ detail: `Unexpected request ${request.method()} ${pathname}` }, 404);
    }
  });

  await page.goto(`${origin}/#/models`);
  await page.getByRole('button', { name: 'Import a model', exact: true }).first().click();
  const wizard = page.getByRole('dialog', { name: 'Import a model' });
  await wizard.getByRole('textbox', { name: 'A model file on this machine' }).fill(path);
  await wizard.getByRole('button', { name: 'Next: family' }).click();
  await wizard.getByRole('button', { name: 'Next: files' }).click();
  await Promise.all([
    page.waitForResponse((response) => response.url() === `${origin}/v1/hub/downloads`
      && response.request().method() === 'POST' && response.request().postDataJSON().key === decoder.id),
    wizard.getByRole('button', { name: /^Make it/ }).click(),
  ]);
  return { page, wizard, card, family, mainPath: path, encoder, decoder, creates, downloads, jobs, errors };
}

test('retrying a failed model import download request reuses the saved card', { timeout: 30_000 }, async (t) => {
  const { page, wizard, card, family, mainPath, encoder, decoder, creates, downloads, errors } =
    await startImport(t, { rejectEncoder: true });
  const { id } = card;
  assert.equal(creates.length, 1);
  const initialRequests = [[id, encoder.id], [id, decoder.id]];
  assert.deepEqual(downloads.map(({ model, key }) => [model, key]), initialRequests);
  await wizard.getByRole('alert').getByText('Could not queue the encoder download', { exact: false }).waitFor({ timeout: 5_000 });

  await wizard.getByRole('button', { name: 'Retry failed downloads' }).click();
  await page.waitForURL(`**/#/models/${id}`, { timeout: 5_000 });
  assert.equal(await page.getByRole('textbox', { name: 'Name', exact: true }).inputValue(), card.name);
  assert.deepEqual(creates, [{ family: family.id, name: card.name, path: mainPath, components: {} }]);
  assert.deepEqual(downloads.map(({ model, key }) => [model, key]), [...initialRequests, initialRequests[0]]);
  assert.deepEqual(downloads[2], downloads[0]);
  assert.deepEqual(errors, []);
});

test('a background download that fails can be retried from the imported card', { timeout: 30_000 }, async (t) => {
  const { page, card, encoder, creates, downloads, jobs, errors } = await startImport(t);
  await page.waitForURL(`**/#/models/${card.id}`);
  const encoderRow = page.locator('.mc-fix').filter({ hasText: encoder.what });
  await encoderRow.getByText('queued', { exact: true }).waitFor();
  const job = jobs.find(({ assign }) => assign.includes(`model:${card.id}.${encoder.id}`));
  job.state = 'failed';
  job.error = 'The connection closed';
  await Promise.all([
    page.waitForResponse((response) => response.url() === `${origin}/v1/hub/downloads`
      && response.request().method() === 'POST'),
    encoderRow.getByRole('button', { name: 'Download', exact: true }).click(),
  ]);
  assert.equal(creates.length, 1);
  assert.equal(downloads.length, 3);
  assert.equal(downloads[2].model, card.id);
  assert.deepEqual(downloads[2], downloads[0]);
  assert.deepEqual(errors, []);
});
