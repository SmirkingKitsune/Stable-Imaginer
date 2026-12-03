import { api } from './api.js';
import { startHubDownload } from './hub-downloads.js';
import { fileName, hubPick, isDecoder, looksLikeRef, MAIN_SLOTS, needUnits, onDisk, sourceLabel } from './model-files.js';

const MODEL_FILE = /\.(gguf|safetensors|sft|ckpt|pt|pth|bin)$/i;

export const unitKey = (unit) => unit[0].slot;
export const unitOrder = (unit) => {
  const slot = unitKey(unit);
  return MAIN_SLOTS.includes(slot) ? 1 : isDecoder(slot) ? 2 : 0;
};

const isRef = (value) => looksLikeRef(value)
  || (/^[\w.-]+\/[\w.-]+(\/.*)?$/.test(value) && !/^[A-Za-z]:/.test(value) && !value.startsWith('/'));

/** Owns import state and server requests. The view reads state and calls the actions below. */
export function createModelImport(library, { loadLibrary, onChange, onError, onSaved }) {
  const state = {
    phase: 'editing',
    step: 1,
    sourceText: '',
    source: null,
    sourceNote: null,
    pathMatches: [],
    detection: null,
    families: [],
    family: '',
    showAllFamilies: false,
    familyDetails: null,
    mainSlot: null,
    units: [],
    choices: {},
    selectedUnit: null,
    name: '',
    nameEdited: false,
    hubPicks: new Map(),
    card: null,
    failedDownloads: [],
    queuedCount: 0,
  };
  let disposed = false;
  const notify = () => { if (!disposed) onChange(); };
  const editing = () => !disposed && state.phase === 'editing';
  const setPhase = (phase) => { state.phase = phase; notify(); };
  const ready = Promise.all([api.modelFamilies(), library ?? loadLibrary()]).then(([families, loaded]) => {
    state.families = families;
    library = loaded;
    return true;
  }, (error) => {
    if (!disposed) onError(error, { fatal: true });
    return false;
  });

  function edit(patch) {
    if (!editing()) return;
    Object.assign(state, patch);
    notify();
  }

  function setSourceText(text) {
    if (!editing()) return;
    state.sourceText = text;
    state.pathMatches = [];
  }

  function setName(name) {
    if (!editing()) return;
    state.name = name;
    state.nameEdited = true;
  }

  function setFamily(family) {
    if (!editing()) return;
    state.family = family;
    if (!state.nameEdited) state.name = state.detection?.name ?? '';
    notify();
  }

  async function read(phase, action) {
    setPhase(phase);
    try {
      return await action();
    } catch (error) {
      if (!disposed) onError(error);
    } finally {
      setPhase('editing');
    }
  }

  async function locate(file) {
    if (!editing()) return false;
    if (!MODEL_FILE.test(file.name)) {
      edit({ sourceNote: { warn: true, text: `${file.name} isn't a model file: drop a .gguf or .safetensors.` } });
      return false;
    }
    state.pathMatches = [];
    state.sourceNote = { text: `Looking for ${file.name} on this machine…` };
    const paths = await read('locating', async () => {
      try {
        // The browser supplies the file name and size. The server can find its path.
        const result = await api.locateModel({ name: file.name, size_bytes: file.size });
        state.pathMatches = result.paths;
        if (result.paths.length) state.sourceText = result.paths[0];
        if (result.paths.length === 1) {
          state.sourceNote = null;
          state.source = { kind: 'path', path: state.sourceText, text: state.sourceText, name: file.name, size_bytes: file.size };
        } else if (result.paths.length) {
          state.sourceNote = { text: `${result.paths.length} files here are called ${file.name}. Pick one, then Next.` };
        } else {
          state.sourceNote = {
            warn: true,
            text: `${file.name} isn't in the model folders here. Paste its full path below.`,
            title: `Looked in:\n${result.searched.join('\n')}`,
          };
        }
        return result.paths;
      } catch (error) {
        state.sourceNote = { warn: true, text: error.message };
        return [];
      }
    });
    if (paths?.length === 1) await detect();
    return paths?.length === 0;
  }

  function pickHub(pick) {
    if (!editing() || state.step !== 1) return;
    state.sourceText = pick.local ?? pick.ref;
    state.source = pick.local
      ? { kind: 'path', path: pick.local, name: fileName(pick.local), size_bytes: pick.size_bytes, text: pick.local }
      : { kind: 'ref', ...pick, text: pick.ref };
    return detect();
  }

  async function fromFamily() {
    if (!editing()) return;
    await read('loading-family', async () => {
      if (await ready) Object.assign(state, { source: null, detection: null, sourceText: '', showAllFamilies: true, step: 2 });
    });
  }

  async function detect() {
    const value = state.sourceText.trim();
    if (!value || !editing()) return;
    const ref = isRef(value);
    if (state.source?.text !== value) {
      state.source = ref ? { kind: 'ref', ref: value, name: sourceLabel(value), text: value }
        : { kind: 'path', path: value, name: fileName(value), text: value };
    }
    await read('detecting', async () => {
      const [detected, loaded] = await Promise.all([api.detectModel(ref ? { ref: value } : { path: value }), ready]);
      if (!loaded) return;
      state.detection = detected;
      const best = detected.guesses[0];
      state.family = best && best.score >= 0.5 ? best.family : '';
      state.showAllFamilies = !detected.guesses.length;
      if (!state.nameEdited) state.name = detected.name ?? '';
      state.step = 2;
    });
  }

  async function goFiles() {
    if (!state.family || !editing()) return;
    await read('loading-family', async () => {
      if (state.familyDetails?.id !== state.family) {
        state.familyDetails = await api.modelFamily(state.family);
        state.choices = {};
      }
      plan();
      state.step = 3;
      if (!disposed) loadHubSizes();
    });
  }

  const isGap = (unit) => {
    const choice = state.choices[unitKey(unit)];
    return !(choice.mine || choice.auto || choice.picked);
  };
  const disk = (unit) => onDisk(library, unit.map((component) => component.slot), { family: state.family });
  const hubInfo = (choice) => choice.kind === 'hub' ? (choice.pick ?? state.hubPicks.get(choice.ref)) || null : null;

  function plan() {
    const slots = state.familyDetails.slots.map(({ id: slot, flag, what, label, required, sources }) => ({
      slot, flag, what, label, required, sources,
    }));
    state.mainSlot = slots.find((slot) => MAIN_SLOTS.includes(slot.slot))?.slot ?? 'diffusion_model';
    const units = needUnits(slots, state.familyDetails.required_any ?? [], state.mainSlot);
    units.sort((a, b) => unitOrder(a) - unitOrder(b));
    const previous = state.choices;
    state.units = units;
    state.choices = Object.fromEntries(units.map((unit) => {
      const key = unitKey(unit);
      const old = previous[key];
      return [key, old && !old.mine ? old : firstChoice(unit)];
    }));
    const selected = units.find(isGap) ?? units[0];
    state.selectedUnit = selected ? unitKey(selected) : null;
  }

  function firstChoice(unit) {
    const slot = unitKey(unit);
    const source = state.source;
    if (slot === state.mainSlot && source) {
      if (source.kind === 'path') return { kind: 'file', slot, path: source.path, mine: true };
      const { repo, sha, variant, size_bytes } = source;
      const pick = variant ? { repo, sha, variant, size_bytes } : null;
      return { kind: 'hub', slot, ref: source.ref, mine: true, pick };
    }
    const [existing] = disk(unit);
    if (existing) return { kind: 'file', slot: existing.slot, path: existing.path, auto: existing.same };
    const withSource = unit.find((component) => component.sources.length);
    return withSource ? { kind: 'hub', slot: withSource.slot, ref: withSource.sources[0] } : { kind: 'none', slot };
  }

  function loadHubSizes() {
    const refs = state.units.flatMap((unit) => unit.flatMap((component) => component.sources.slice(0, 3)));
    if (state.source?.kind === 'ref' && !state.source.variant) refs.push(state.source.ref);
    for (const ref of refs) {
      if (state.hubPicks.has(ref)) continue;
      state.hubPicks.set(ref, null);
      hubPick(ref).then((info) => state.hubPicks.set(ref, info ?? false), () => state.hubPicks.set(ref, false))
        .finally(() => { if (editing() && state.step === 3) notify(); });
    }
  }

  function choose(unit, choice) {
    if (!editing()) return;
    state.choices[unitKey(unit)] = { ...choice, picked: true };
    notify();
  }

  async function save() {
    if (!editing() || state.step !== 3) return;
    const choices = state.units.map((unit) => state.choices[unitKey(unit)]);
    const components = Object.fromEntries(choices.filter((choice) => choice.kind === 'file' && !choice.mine)
      .map((choice) => [choice.slot, choice.path]));
    const body = { family: state.family, name: state.name.trim() || null, components };
    if (state.source?.kind === 'path') body.path = state.source.path;
    if (state.source?.kind === 'ref') body.ref = state.source.ref;

    setPhase('saving');
    try {
      state.card = await api.createModel(body);
    } catch (error) {
      if (!disposed) onError(error);
      setPhase('editing');
      return;
    }
    onSaved();
    await queueDownloads(choices.filter((choice) => choice.kind === 'hub'));
  }

  async function queueDownloads(choices) {
    // A saved card owns the requests from here on. A retry only sees the failed choices.
    setPhase('queuing');
    const model = state.card.id;
    const failed = [];
    for (const choice of choices) {
      const { ref, slot } = choice;
      let pick = hubInfo(choice);
      try {
        if (!pick?.variant || !pick.repo) pick = await hubPick(ref, { model, slot });
        if (!pick) throw new Error('No matching file in this repository.');
        if (pick.local) {
          await api.updateModel(model, { components: { [slot]: pick.local } });
        } else {
          await startHubDownload({ repo: pick.repo, revision: pick.sha ?? undefined, variant: pick.variant, model, key: slot });
          state.queuedCount += 1;
        }
      } catch (error) {
        failed.push({ choice: { ...choice, pick }, message: error.message });
      }
    }
    state.failedDownloads = failed;
    setPhase(failed.length ? 'retry' : 'done');
  }

  function retry() {
    if (disposed || state.phase !== 'retry') return;
    return queueDownloads(state.failedDownloads.map(({ choice }) => choice));
  }

  return {
    state, setSourceText, setName, setFamily, locate, pickHub, fromFamily, detect, goFiles,
    isGap, disk, hubInfo, firstChoice, choose, save, retry,
    back: (step) => edit({ step }),
    pickPath: (text) => edit({ sourceText: text }),
    browseFamilies: () => edit({ showAllFamilies: true }),
    selectUnit: (unit) => edit({ selectedUnit: unitKey(unit) }),
    dispose: () => { disposed = true; },
  };
}
