import { api } from './api.js';
import { startHubDownload } from './hub-downloads.js';
import { fileName, looksLikeRef } from './model-files.js';

const isRef = (value) => looksLikeRef(value) || /^[\w.-]+\/[\w.-]+$/.test(value);

/** Attach a cached file or queue the Hub variant. Returns true when a download was queued. */
export async function installAgentFile(agent, { key, repo, revision, variant, localPath }) {
  if (localPath) {
    await api.updateAgent(agent, { files: { [key]: localPath } });
    return false;
  }
  await startHubDownload({ repo, revision, variant, agent, key });
  return true;
}

/** Owns the source, compatibility checks, persona and import requests. */
export function createAgentImport(engines, { onChange, onError, onSaved }) {
  const defaultEngine = engines.find((engine) => engine.default) ?? engines[0];
  const state = {
    phase: 'editing',
    step: 1,
    sourceText: '',
    source: null,
    sourceNote: null,
    pathMatches: [],
    detection: null,
    modelId: null,
    projectorId: null,
    template: '',
    expandedChoices: new Set(),
    name: '',
    nameEdited: false,
    engine: defaultEngine?.name ?? '',
    prompt: '',
    agent: null,
    failedDownloads: [],
    queuedCount: 0,
  };
  let disposed = false;
  const editing = () => !disposed && state.phase === 'editing';
  const notify = () => { if (!disposed) onChange(); };
  const setPhase = (phase) => { state.phase = phase; notify(); };
  const find = (options, id) => options?.find((option) => option.id === id) ?? null;
  const pickedModel = () => find(state.detection?.models, state.modelId);
  const pickedProjector = () => find(state.detection?.projectors, state.projectorId);
  const canMake = () => !!state.detection?.fit.allowed
    && (state.detection.kind === 'engine' || (!!pickedModel() && !!pickedProjector()));

  function edit(patch, { repaint = true } = {}) {
    if (!editing()) return;
    Object.assign(state, patch);
    if (repaint) notify();
  }

  async function locate(file) {
    if (!editing()) return false;
    if (!/\.gguf$/i.test(file.name)) {
      edit({ sourceNote: { warn: true, text: `${file.name} isn't a GGUF: llama-server loads .gguf models.` } });
      return false;
    }
    state.pathMatches = [];
    state.sourceNote = { text: `Looking for ${file.name} on this machine…` };
    setPhase('locating');
    let paths = [];
    try {
      const result = await api.locateAgentModel({ name: file.name, size_bytes: file.size });
      paths = result.paths;
      state.pathMatches = paths;
      if (paths.length) state.sourceText = paths[0];
      if (paths.length === 1) {
        state.sourceNote = null;
      } else if (paths.length) {
        state.sourceNote = { text: `${paths.length} files here are called ${file.name}. Pick one, then Next.` };
      } else {
        state.sourceNote = {
          warn: true,
          text: `${file.name} isn't in the model folders here. Paste its full path below.`,
          title: `Looked in:\n${result.searched.join('\n')}`,
        };
      }
    } catch (error) {
      state.sourceNote = { warn: true, text: error.message };
    }
    setPhase('editing');
    if (paths.length === 1) await detect();
    return paths.length === 0;
  }

  function detect() {
    const text = state.sourceText.trim();
    if (!text || !editing()) return;
    const ref = isRef(text);
    const source = { kind: ref ? 'ref' : 'path', text, name: ref ? text.replace(/^hf:\/\//, '') : fileName(text) };
    return check(ref ? { ref: text } : { path: text }, { source, fresh: true, template: '' });
  }

  function pickHub(pick) {
    if (!editing() || state.step !== 1) return;
    state.sourceText = pick.ref;
    return detect();
  }

  function useEngine(engine) {
    if (!editing()) return;
    const source = { kind: 'engine', text: engine, name: `What ${engine} runs` };
    return check({ engine }, { source, engine, template: '', fresh: true });
  }

  async function check(body, {
    fresh = false, source = state.source, engine = state.engine, template = state.template,
    modelId = state.modelId, projectorId = state.projectorId,
  } = {}) {
    setPhase('checking');
    try {
      const detection = await api.detectAgent(body);
      const previous = state.detection;
      // Rechecking a path keeps the list of models originally found beside it.
      if (!fresh && previous?.kind === 'path' && detection.kind === 'path' && previous.models.length > detection.models.length) {
        detection.models = previous.models;
      }
      const selected = (options, id) => (fresh ? null : find(options, id))?.id ?? options[0]?.id ?? null;
      state.modelId = selected(detection.models, modelId);
      state.projectorId = selected(detection.projectors, projectorId);
      state.detection = detection;
      state.source = source;
      state.template = template;
      state.engine = engine;
      // A dropped projector is named after the model we found beside it.
      if (fresh && detection.kind === 'path' && detection.models[0]) state.source.name = detection.models[0].name;
      if (fresh) state.expandedChoices.clear();
      if (!state.nameEdited) state.name = detection.name;
      state.step = 2;
    } catch (error) {
      if (!disposed) onError(error);
    } finally {
      setPhase('editing');
    }
  }

  function selectFile(field, id) {
    if (state.detection?.kind === 'path') return recheck({ [field]: id });
    edit({ [field]: id });
  }

  function recheck({ modelId = state.modelId, projectorId = state.projectorId, template = state.template }) {
    if (!editing() || state.step !== 2) return;
    if (state.detection.kind === 'path') {
      return check({ path: modelId ?? state.source.text, mmproj: projectorId, chat_template: template || null },
        { modelId, projectorId, template });
    }
    if (state.detection.kind === 'ref') {
      return check({ ref: state.source.text, chat_template: template || null }, { template });
    }
  }

  function toggleChoices(key) {
    if (!editing()) return;
    if (state.expandedChoices.has(key)) state.expandedChoices.delete(key);
    else state.expandedChoices.add(key);
    notify();
  }

  async function save() {
    if (!editing() || state.step !== 3 || !canMake()) return;
    const detection = state.detection;
    const model = pickedModel();
    const projector = pickedProjector();
    const body = { name: state.name.trim() || null, engine: state.engine || null, system_prompt: state.prompt.trim() || null };
    if (state.template) body.chat_template = state.template;
    if (detection.kind === 'path') Object.assign(body, { path: model.id, mmproj: projector.id });
    const files = [];
    if (detection.kind === 'ref') {
      const { repo, sha } = detection;
      body.ref = model.quant ? `${repo}:${model.quant}` : `hf://${repo}/${model.id}`;
      for (const [key, option] of [['model', model], ['mmproj', projector]]) {
        files.push({ key, name: option.name, repo, revision: sha ?? undefined, variant: option.id, localPath: option.local });
      }
    }

    setPhase('saving');
    try {
      state.agent = await api.createAgent(body);
    } catch (error) {
      if (!disposed) onError(error);
      setPhase('editing');
      return;
    }
    onSaved();
    await queueDownloads(files);
  }

  async function queueDownloads(files) {
    // Creation is complete. Keep the exact selections and the saved agent ID for retry.
    setPhase('queuing');
    const id = state.agent.id;
    const failed = [];
    for (const file of files) {
      try {
        if (await installAgentFile(id, file)) state.queuedCount += 1;
      } catch (error) {
        failed.push({ file, name: file.name, message: error.message });
      }
    }
    state.failedDownloads = failed;
    setPhase(failed.length ? 'retry' : 'done');
  }

  function retry() {
    if (disposed || state.phase !== 'retry') return;
    return queueDownloads(state.failedDownloads.map(({ file }) => file));
  }

  return {
    state, locate, detect, pickHub, useEngine, pickedModel, pickedProjector, canMake, toggleChoices, save, retry,
    back: (step) => edit({ step }),
    setSourceText: (text) => edit({ sourceText: text, pathMatches: [] }, { repaint: false }),
    pickPath: (text) => edit({ sourceText: text }),
    selectModel: (id) => selectFile('modelId', id),
    selectProjector: (id) => selectFile('projectorId', id),
    setTemplate: (template) => recheck({ template }),
    nextToPersona: () => { if (canMake()) edit({ step: 3 }); },
    setName: (name) => edit({ name, nameEdited: true }, { repaint: false }),
    setEngine: (engine) => edit({ engine }),
    setPrompt: (prompt) => edit({ prompt }, { repaint: false }),
    dispose: () => { disposed = true; },
  };
}
