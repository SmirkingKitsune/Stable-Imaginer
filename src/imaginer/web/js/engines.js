// Engines (designs 1a–1d): one backend at a time, with its runtime, model files, LoRA folder,
// endpoint, capabilities and startup log; engines that have launch settings start and stop here.
// Runtime installs run in a dialog (1b plan, 1c progress) and keep going in the background.
// The status line in any header opens a popover of the default engines (1d).
//
// Changes save as you leave a field. The server applies them at once and writes them to
// config/<profile>.local.yaml, over the profile; API keys stay in the environment.

import { api, readEvents } from './api.js';
import { bindCardDrafts, createCardEditor } from './card-editor.js';
import { announce, connectionStrip, modal, statusLine, toast } from './chrome.js';
import { append, corners, h, icon, iconButton, clear, keepFocus } from './dom.js';
import { createEngineInstall } from './engine-install.js';
import { clock, plural } from './format.js';
import { hubDialog, looksLikeRef } from './hub.js';
import { downloadAssignedTo, downloadJobs, isActiveDownload, watchDownloads } from './hub-downloads.js';
import { lastPlace, loadBackends, loadModels, modelLibrary } from './store.js';

const POLL_MS = 5000;
const TITLES = {
  sdcpp: 'stable-diffusion.cpp sd-server',
  llamacpp: 'llama.cpp llama-server',
  diffusers: 'Diffusers, in process',
  linked: 'Shared by a linked instance',
};
const EXE = { sdcpp: 'sd-server', llamacpp: 'llama-server' };
const CAPS = {
  image: ['t2i', 'edit', 'multi_ref', 'rgba', 'lora'],
  llm: ['chat', 'stream', 'tools', 'vision_in'],
};
const STATUS_WORD = { ok: 'ready', degraded: 'loading', down: 'down', unavailable: 'off', unknown: '…' };
/** sd-server's --lora-apply-mode: [value ('' is its default), label, what it does]. */
const LORA_MODES = [
  ['', 'auto', 'sd-server decides: merged into full-precision weights, applied at runtime on quantized ones'],
  ['immediately', 'merge', 'merged into the weights before sampling: no slower per step, but switching LoRAs re-merges'],
  ['at_runtime', 'runtime', 'applied at every step: slower, but switching LoRAs costs nothing'],
];

const roleOf = (e) => (e.kind === 'llm' ? 'chat' : 'image');
const size = (bytes) => (bytes == null ? '' : bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB`
  : bytes >= 1e6 ? `${Math.round(bytes / 1e6)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`);
const endpointOf = (e) => (e.type === 'linked' ? 'linked instance' : e.host ? `${e.host}:${e.port}` : 'in-process');
const installKey = (job) => (job ? [job.started_at, job.state, job.step, job.label].join('|') : '');
const downloaded = (job) => (job.state === 'queued' ? 'queued' : `↓ ${Math.floor((100 * job.done_bytes) / (job.total_bytes || 1))}%`);

/** "EXITED · CODE 1", "RUNNING · PID 4120", or the backend's health when we didn't start it. */
function stateChip(e) {
  const p = e.process;
  if (e.install?.state === 'running') return h('span.state.run', `INSTALLING · ${e.install.step || 1}/${e.install.total || '?'}`);
  if (p?.state === 'exited') return h('span.state.fail', `EXITED · CODE ${p.exit_code}`);
  if (p?.state === 'running' || p?.state === 'starting') {
    return h('span.state.run', e.status === 'ok' ? `RUNNING · PID ${p.pid}` : `LOADING · PID ${p.pid}`);
  }
  if (p?.state === 'stopping') return h('span.state.wait', 'STOPPING');
  if (e.status === 'ok') return h('span.state.done', 'READY');
  if (!e.enabled) return h('span.state.wait', 'DISABLED');
  return h('span.state.wait', e.launchable ? 'STOPPED' : (STATUS_WORD[e.status] ?? e.status).toUpperCase());
}

/** One line for the header and the popover: what is going on with this engine. */
function stateLine(e) {
  const p = e.process;
  if (p?.state === 'exited') {
    return [p.exited_at && clock(p.exited_at), p.summary ?? `exited with code ${p.exit_code}`,
      e.host && e.status !== 'ok' && `port ${e.port} not listening`].filter(Boolean).join(' · ');
  }
  if (p?.state === 'running' || p?.state === 'starting') {
    return [`since ${clock(p.started_at)}`, e.status === 'ok' ? `listening on ${endpointOf(e)}` : 'loading models'].join(' · ');
  }
  return [e.model, STATUS_WORD[e.status] ?? e.status, e.detail].filter(Boolean).join(' · ');
}

// --- the screen (design 1a) -------------------------------------------------------------

export function enginesScreen({ name: wanted = null, navigate }) {
  let engines = [];
  let downloads = downloadJobs().filter(isActiveDownload);
  let current = wanted;
  let logSelection = null;
  let logFilter = 'all';
  let poll = null;
  let gone = false;
  const settings = new Map();
  let settingsRevision = 0;
  let refreshSequence = 0;
  let appliedRefresh = 0;

  const status = statusLine();
  const meta = h('span.topbar-meta');
  const header = h('header.topbar.sub',
    iconButton('back', 'Back', () => navigate(lastPlace())),
    h('div.topbar-heading', h('span.topbar-title', 'Engines'), meta),
    h('span.spacer'),
    h('div.only-wide', status.el),
    h('button.btn-line', { type: 'button', onclick: () => refresh({ probe: true }) }, icon('retry', 15), 'Check all'));

  const railList = h('div.rail-list');
  const routing = h('div.routing');
  const railHint = h('p.rail-hint');
  const rail = h('aside.rail.engines-rail', { 'aria-label': 'Backends' },
    h('span.eyebrow', 'Backends'), railList,
    h('span.eyebrow.routing-head', 'Routing'), routing, railHint);
  const main = h('main.engines-main');
  const strip = connectionStrip();
  const el = h('div.screen.engines', header, strip.el, rail, main);

  let shownSig = null;
  let shownEngine = null;
  let deferred = false;

  async function refresh({ probe = false } = {}) {
    const sequence = ++refreshSequence;
    const revision = settingsRevision;
    let next;
    try {
      next = await api.engines();
    } catch (err) {
      if (!gone && !engines.length) clear(main).append(h('div.notice', err.message));
      return;
    }
    if (gone || sequence < appliedRefresh) return;
    appliedRefresh = sequence;
    // A list response can contain settings from before a save finished.
    const currentEngines = new Map(engines.map((engine) => [engine.name, engine]));
    engines = next.map((engine) => (settings.get(engine.name)?.revision > revision
      ? currentEngines.get(engine.name) ?? engine : engine));
    if (probe) loadBackends();
    const previous = current;
    if (!current || !engines.some((e) => e.name === current)) {
      current = (engines.find((e) => e.launchable) ?? engines[0])?.name ?? null;
    }
    followSelectedLog();
    if (current !== previous) render();
    else renderUpdate(probe);
  }

  function renderUpdate(probe = false) {
    // Keep the actual input in place until the user finishes editing.
    const sig = signature();
    if (sig === shownSig && !probe) return;
    if (main.contains(document.activeElement) && document.activeElement.matches('input')) {
      deferred = true;
      return;
    }
    render();
  }
  function updateDownloads(changes, { initial }) {
    const mine = changes.filter(({ job, previous }) => engines.some((engine) =>
      downloadAssignedTo(job ?? previous, `${engine.name}.`)));
    downloads = downloadJobs().filter(isActiveDownload);
    if (!mine.length) return;
    if (!initial && mine.some(({ job, previous }) => job?.state === 'succeeded' || (!job && isActiveDownload(previous)))) {
      void refresh();
    } else {
      renderUpdate();
    }
  }
  /** What the view shows; downloads count in 5% steps, so progress doesn't redraw every poll. */
  function signature() {
    const progress = downloads.map((d) => [d.id, d.state, d.assign, Math.floor((20 * d.done_bytes) / (d.total_bytes || 1))]);
    return JSON.stringify([engines, current, logFilter, progress]);
  }
  main.addEventListener('focusout', () => setTimeout(() => {
    if (!gone && deferred && !main.contains(document.activeElement)) render();
  }));

  function select(name) {
    if (name === current) return;
    current = name;
    history.replaceState(null, '', `#/engines/${name}`);
    followSelectedLog();
    render();
  }

  function render() {
    const previous = settings.get(shownEngine);
    if (previous) previous.redraw(draw);
    else draw();
  }

  function draw() {
    deferred = false;
    shownSig = signature();
    shownEngine = current;
    const profile = engines[0]?.settings_file;
    meta.textContent = [profile && `saves to ${profile.split(/[\\/]/).slice(-2).join('/')}`, plural(engines.length, 'backend')]
      .filter(Boolean).join(' · ');
    renderRail();
    const e = engines.find((x) => x.name === current);
    clear(main);
    // Narrow screens hide the rail: the backends become tabs.
    main.append(h('div.engine-tabs', { role: 'group', 'aria-label': 'Backends' }, engines.map((x) => h('button.pick', {
      type: 'button', class: x.name === current ? 'on' : '', 'aria-pressed': String(x.name === current),
      onclick: () => select(x.name),
    }, x.name))));
    if (!e) {
      main.append(h('div.notice', engines.length ? 'Pick a backend.' : 'No backends are configured.'));
      return;
    }
    main.append(...engineView(e));
  }

  function renderRail() {
    clear(railList).append(...engines.map((e) => {
      const caps = e.capabilities.length ? `caps ${e.capabilities.join(',')}` : null;
      const role = e.default_for.length ? e.default_for.join(', ') : roleOf(e);
      const where = e.launchable ? `local · ${endpointOf(e)}` : endpointOf(e);
      const word = e.process?.state === 'exited' ? 'stopped' : e.process?.state === 'running' && e.status !== 'ok'
        ? 'loading' : !e.enabled ? 'disabled' : STATUS_WORD[e.status] ?? e.status;
      return h('button.rail-item', {
        type: 'button', class: e.name === current ? 'on' : '', 'aria-current': e.name === current ? 'true' : null,
        style: { opacity: e.enabled ? '' : '.6' }, onclick: () => select(e.name),
      },
      h('span.rail-icon', icon(e.type === 'linked' ? 'link' : e.type === 'diffusers' ? 'layers' : e.launchable ? 'cpu' : 'server', 16)),
      h('span.rail-text',
        h('span.rail-name', e.name),
        h('span.mono-meta', { class: e.status === 'ok' ? '' : 'accent' }, `${role} · ${word}`),
        h('span.mono-meta', e.enabled ? where : e.detail ?? 'disabled'),
        e.enabled && caps && h('span.mono-meta', caps)));
    }));
    clear(routing).append(...['chat', 't2i', 'edit'].map((task) => h('div.routing-row',
      h('span.muted', task), h('span', engines.find((e) => e.default_for.includes(task))?.name ?? '—'))));
    const file = engines[0]?.settings_file;
    railHint.textContent = file
      ? `Changes are saved to ${file.split(/[\\/]/).slice(-2).join('/')}, over the profile. API keys stay in the environment and are only named here.`
      : 'This server was started without a profile, so changes last until it restarts. API keys stay in the environment.';
  }

  // --- one engine ---------------------------------------------------------------------

  function engineView(e) {
    const p = e.process;
    const alive = p && ['starting', 'running', 'stopping'].includes(p.state);
    const installing = e.install?.state === 'running';
    const actions = [];
    if (p?.command) {
      actions.push(h('button.btn-line', {
        type: 'button', onclick: () => copy(p.command.map(quote).join(' ')),
      }, icon('terminal', 15), 'Copy command'));
    }
    if (e.launchable) {
      actions.push(alive
        ? h('button.btn.btn-secondary.engine-go', { type: 'button', disabled: p.state === 'stopping', onclick: () => act(() => api.stopEngine(e.name), 'Stopped') },
          h('span.stop-square.hollow'), `Stop ${EXE[e.type] ?? e.name}`)
        : h('button.btn.btn-primary.blueprint.engine-go', {
          type: 'button', disabled: installing || !e.enabled || e.status === 'ok',
          title: e.status === 'ok' ? `Already answering on ${endpointOf(e)}, started outside this server` : null,
          onclick: () => act(() => api.startEngine(e.name), 'Starting'),
        }, corners(), icon('play', 14), `Start ${EXE[e.type] ?? e.name}`));
    }
    const head = h('div.engine-head',
      h('div.engine-title',
        h('span.eyebrow.accent', `${roleOf(e) === 'chat' ? 'Chat' : 'Image'} backend · ${e.name}`),
        h('h2.hero-title', TITLES[e.type] ?? e.type),
        h('div.engine-state', stateChip(e), h('span.mono-meta', stateLine(e)))),
      ...actions);

    const left = h('div.engine-cells');
    if (e.runtime) left.append(runtimeCell(e));
    if (e.type === 'diffusers') left.append(modelCell(e));
    if (e.type === 'sdcpp') left.append(cardCell(e));
    if (e.launchable) left.append(filesCell(e));
    else if (e.files.length) left.append(remoteCell(e));
    if (e.loras) left.append(lorasCell(e));
    left.append(h('div.cell-pair', endpointCell(e), capsCell(e)));
    const right = e.launchable ? logPanel(e) : remoteNote(e);
    return [head, h('div.engine-grid', left, right)];
  }

  function runtimeCell(e) {
    const r = e.runtime;
    const job = e.install;
    const busy = job?.state === 'running';
    const fallback = r.requested_accelerator && `fallback for ${r.requested_accelerator}`;
    const line = r.installed
      ? [r.version, r.accelerator, fallback, r.method].filter(Boolean).join(' · ')
      : 'not installed';
    return h('div.tray-cell.row-cell',
      h('div.cell-grow',
        h('span.eyebrow', 'Runtime · this machine'),
        h('span.cell-big', line),
        h('span.mono-meta.wrap', busy ? `installing · ${job.label || 'starting'}` : r.executable ?? r.directory),
        job && !busy && job.state !== 'succeeded' && h('span.mono-meta.accent.wrap', `last install ${job.state}${job.error ? `: ${job.error}` : ''}`)),
      busy
        ? h('button.mini', { type: 'button', onclick: () => installDialog(e, refresh) }, 'Show install')
        : [
          r.installed && h('button.mini', { type: 'button', onclick: () => checkUpdate(e) }, 'Check update'),
          h('button.mini', { type: 'button', onclick: () => installDialog(e, refresh, { force: r.installed }) },
            r.installed ? 'Reinstall…' : 'Install…'),
        ]);
  }

  function filesCell(e) {
    const grid = h('div.files-grid');
    for (const f of e.files) {
      const input = h('input.seed-input.path-input', {
        type: 'text', value: f.path ?? '', placeholder: f.label ?? f.what, spellcheck: false, 'aria-label': `${f.flag} (${f.what})`,
        title: 'A path on this machine, or a Hugging Face URL or repo:QUANT to pick from',
        onkeydown: (ev) => { if (ev.key === 'Enter') input.blur(); },
      });
      if (e.model_card) {
        input.addEventListener('change', () => {
          const value = input.value.trim();
          if (pickHubRef(e, value)) input.value = f.path ?? '';
          else saveCard(e, { components: { [f.key]: value || null } });
        });
      } else {
        bindSetting(e, `file:${f.key}`, input, (engine) => engine.files.find((file) => file.key === f.key)?.path, (draft) => {
          const value = draft.trim();
          return pickHubRef(e, value) ? null : { launch: { files: { [f.key]: value || null } } };
        });
      }
      const bad = !!(f.path && f.problem);
      const job = downloads.find((d) => d.assign.includes(`${e.name}.${f.key}`));
      grid.append(
        h('span.mono-meta', { class: bad ? 'strong' : '', title: f.label ?? f.what }, f.flag, f.required && !f.path ? h('span.accent', ' *') : null),
        h('label.seed-field', { class: bad ? 'bad' : '' }, icon('folder', 13), input),
        job ? h('span.mono-meta.accent', { title: `downloading ${job.label}` }, downloaded(job)) : h('span.mono-meta', size(f.size_bytes)),
        h('span.file-mark', { class: bad ? 'bad' : f.path ? 'ok' : '', title: f.problem ?? (f.path ? f.format : 'not set') },
          f.path ? icon(bad ? 'alert' : 'check', 15) : null));
      if (bad) grid.append(h('span'), h('span.file-problem', `${f.problem}.`));
    }
    const vision = e.files.find((f) => f.key === 'llm_vision');
    const needsVision = e.type === 'sdcpp' && vision && !vision.path;
    return h('div.tray-cell',
      h('div.cell-head', h('span.eyebrow', e.model_card ? 'Model files · its card\u2019s' : 'Model files'), h('span.spacer'),
        h('span.tray-hint.only-wide', e.model_card ? 'saved to the card' : 'paths on this machine · checked on save'),
        h('button.mini', { type: 'button', onclick: () => hubDialog(e, { onChange: refresh }) }, icon('search', 12), 'Hugging Face')),
      grid,
      needsVision && h('span.tray-hint', 'Without --llm_vision, sd-server can only do t2i: drop edit and multi_ref below.'));
  }

  /** The engine's LoRA folder (sd-server's --lora-model-dir, Diffusers' lora_dir): what
   *  presets and messages can apply. */
  function lorasCell(e) {
    const l = e.loras;
    const diffusers = e.type === 'diffusers';
    const flag = diffusers ? 'lora_dir' : '--lora-model-dir';
    const input = h('input.seed-input.path-input', {
      type: 'text', placeholder: `not set · Hugging Face installs to ${l.default_path}`, spellcheck: false,
      'aria-label': `${flag} (LoRA folder)`, title: 'A folder of LoRAs only, on this machine; made if it is not there yet',
      onkeydown: (ev) => { if (ev.key === 'Enter') input.blur(); },
    });
    bindSetting(e, 'lora_dir', input, (engine) => engine.loras?.path, (draft) => {
      const value = draft.trim();
      return diffusers ? { lora_dir: value } : { launch: { lora_model_dir: value } };
    });
    const bad = !!(l.path && l.problem);
    const mode = l.apply_mode ?? '';
    const modes = !diffusers && h('div.tray-seg.small.lora-modes', LORA_MODES.map(([value, label, what]) => h('button.pick', {
      type: 'button', class: mode === value ? 'on' : '', 'aria-pressed': String(mode === value), title: what,
      onclick: () => save(e, (confirmed) => (confirmed.loras?.apply_mode ?? '') !== value
        ? { launch: { lora_apply_mode: value } } : null),
    }, label)));
    const restart = !diffusers && l.path && !bad && loraFolderPending(e);
    const engine = diffusers ? 'Diffusers' : 'sd-server';
    const hint = !l.path ? `Not set: ${engine} applies no LoRAs. The first LoRA installed from Hugging Face sets it.`
      : restart ? `Restart ${EXE[e.type]} to load LoRAs from this folder.`
        : diffusers ? 'Diffusers lists the .safetensors LoRAs in it, subfolders too, and loads one the first time an image uses it. A new folder needs no reload.'
          : 'sd-server lists the LoRAs in it, subfolders too, and finds new ones without a restart.';
    return h('div.tray-cell',
      h('div.cell-head', h('span.eyebrow', 'LoRAs'), h('span.spacer'),
        l.count > 0 && h('a.mini', { href: '#/loras' }, icon('puzzle', 12), 'Library'),
        h('button.mini', { type: 'button', onclick: () => hubDialog(e, { onChange: refresh }) }, icon('search', 12), 'Hugging Face')),
      h('div.files-grid',
        h('span.mono-meta', { class: bad ? 'strong' : '' }, flag),
        h('label.seed-field', { class: bad ? 'bad' : '' }, icon('folder', 13), input),
        h('span.mono-meta', l.count == null ? '' : plural(l.count, 'LoRA')),
        h('span.file-mark', { class: bad ? 'bad' : l.path ? 'ok' : '', title: l.problem ?? (l.path ? 'found' : 'not set') },
          l.path ? icon(bad ? 'alert' : 'check', 15) : null),
        bad && [h('span'), h('span.file-problem', `${l.problem}.`)],
        modes && [h('span.mono-meta', '--lora-apply-mode'), modes, h('span'), h('span')]),
      l.warning && h('span.file-problem.wrap', `${l.warning}.`),
      h('span.tray-hint.wrap', { class: restart ? 'accent' : '' }, hint),
      modes && h('span.tray-hint.wrap', LORA_MODES.find(([v]) => v === mode)[2]));
  }

  /** Whether the running sd-server was started without this LoRA folder. */
  function loraFolderPending(e) {
    const cmd = e.process?.state === 'running' || e.process?.state === 'starting' ? e.process.command : null;
    if (!cmd) return false;
    const at = cmd.indexOf('--lora-model-dir');
    if (at < 0) return true;
    if (/[%$~]/.test(e.loras.path)) return false; // expanded on launch: can't compare
    const key = (p) => p.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();
    return key(cmd[at + 1] ?? '') !== key(e.loras.path);
  }

  /** An sd-server engine's model card: which one it runs, and switching to another (which
   *  restarts one launched here). */
  function cardCell(e) {
    const lib = modelLibrary();
    if (!lib) loadModels().then((loaded) => { if (loaded && !gone) renderUpdate(true); });
    const cards = lib?.items ?? [];
    const card = cards.find((c) => c.id === e.model_card);
    const running = e.process?.state === 'running' || e.process?.state === 'starting';
    const pick = h('select.seed-input', {
      'aria-label': 'Model card',
      onchange: async () => {
        const id = pick.value;
        if (!id || id === e.model_card) return;
        const chosen = cards.find((c) => c.id === id);
        if (running && !window.confirm(`Restart ${EXE.sdcpp} with ${chosen?.name ?? id}?`)) {
          pick.value = '';
          return;
        }
        try {
          await api.useModel(id, { engine: e.name, start: running });
          toast(`${e.name} runs ${chosen?.name ?? id}${running ? ' · restarting' : ''}`);
          loadModels();
          loadBackends();
          refresh();
        } catch (err) {
          toast(err.message, { error: true });
          pick.value = '';
        }
      },
    }, h('option', { value: '' }, card ? 'Switch to…' : cards.length ? 'Pick a model card…' : 'No model cards yet'),
    cards.filter((c) => c.id !== e.model_card).map((c) => h('option', { value: c.id, disabled: e.launchable && !c.ready },
      `${c.name}${c.family_name ? ` · ${c.family_name}` : ''}${c.ready ? '' : ' (not ready)'}`)));
    const use = card?.engines.find((u) => u.engine === e.name && u.role === 'main');
    const restart = use?.needs_restart && h('button.mini', {
      type: 'button', onclick: () => act(async () => { await api.stopEngine(e.name); return api.startEngine(e.name); }, 'Restarting'),
    }, icon('play', 12), 'Restart to load its files');
    return h('div.tray-cell',
      h('div.cell-head', h('span.eyebrow', 'Model'), h('span.spacer'),
        h('a.mini', { href: '#/models' }, icon('layers', 12), 'Library')),
      card
        ? h('div.size-row',
          h('a.cell-big', { href: `#/models/${card.id}` }, card.name),
          h('span.mono-meta', [card.family_name, card.ready ? 'ready' : `needs ${card.missing.join(', ')}`].filter(Boolean).join(' · ')))
        : h('span.cell-big', e.model_card ? 'its model card is gone' : 'set up by hand'),
      h('label.seed-field', icon('layers', 13), pick),
      restart,
      h('span.tray-hint.wrap', card
        ? `Its files, defaults and presets are the card's.${e.launchable ? ` Switching restarts ${EXE.sdcpp}.` : ' It says what this engine runs: switch models where it runs.'}`
        : 'Without a card, the files below are used as they are set.'),
      e.launchable && editCardRow(e, cards, lib));
  }

  /** The card the engine switches to for edits (an edit model): an edit restarts it with
   *  that card, and the next text-to-image request switches back. */
  function editCardRow(e, cards, lib) {
    const edits = new Set((lib?.families ?? []).filter((f) => f.edit).map((f) => f.id));
    const choices = cards.filter((c) => c.id !== e.model_card && edits.has(c.family));
    const current = cards.find((c) => c.id === e.edit_card);
    const pick = h('select.seed-input', { 'aria-label': 'Edit card' },
      h('option', { value: '' }, 'Its model card'),
      choices.map((c) => h('option', { value: c.id, disabled: !c.ready },
        `${c.name}${c.family_name ? ` · ${c.family_name}` : ''}${c.ready ? '' : ' (not ready)'}`)));
    bindSetting(e, 'edit-card', pick, (engine) => engine.edit_card, (value) => ({ edit_card: value }), {
      event: 'change',
      word: (id) => `${e.name} edits with ${id ? cards.find((c) => c.id === id)?.name ?? id : 'its model card'}`,
    });
    if (pick.selectedIndex < 0) pick.selectedIndex = 0;
    const state = e.loading ? `loading ${e.loading}…`
      : e.loaded === 'edit' ? `${current?.name ?? 'the edit card'} is loaded`
        : e.loaded === 'main' ? 'its model card is loaded' : null;
    return h('div.edit-card',
      h('div.cell-head', h('span.eyebrow', 'Edits with'), h('span.spacer'), state && h('span.mono-meta.accent', state)),
      h('label.seed-field', icon('pencil', 13), pick),
      h('span.tray-hint.wrap', e.edit_card
        ? `An edit restarts ${EXE.sdcpp} with ${current?.name ?? 'it'}; the next new image switches back. Each switch loads a model.`
        : choices.length ? 'Pick an edit model (Kontext, Qwen Image Edit…) to switch to for edits.'
          : 'Import an edit model (Kontext, Qwen Image Edit…) to edit with it here.'));
  }

  async function saveCard(e, patch) {
    try {
      await api.updateModel(e.model_card, patch);
      loadModels();
      refresh();
      toast('Saved to its model card');
    } catch (err) {
      toast(err.message, { error: true });
      if (!gone) renderUpdate(true);
    }
  }

  function pickHubRef(e, value) {
    if (!looksLikeRef(value)) return false;
    hubDialog(e, { ref: value, onChange: refresh });
    return true;
  }

  /** A Diffusers backend's model: a Hub repo id, or a local Diffusers folder. */
  function modelCell(e) {
    const input = h('input.seed-input.path-input', {
      type: 'text', spellcheck: false, 'aria-label': 'Model (model_id)',
      placeholder: 'a Hugging Face repo id, or a Diffusers folder',
      onkeydown: (ev) => { if (ev.key === 'Enter') input.blur(); },
    });
    bindSetting(e, 'model_id', input, (engine) => engine.model_id, (draft) => {
      const value = draft.trim();
      return value && !pickHubRef(e, value) ? { model_id: value } : null;
    });
    const job = downloads.find((d) => d.assign.includes(`${e.name}.model_id`));
    const folder = /^([A-Za-z]:[\\/]|[\\/]|~|\.)/.test(e.model_id ?? '');
    return h('div.tray-cell',
      h('div.cell-head', h('span.eyebrow', 'Model'), h('span.spacer'),
        job && h('span.mono-meta.accent', `downloading · ${downloaded(job)}`),
        h('button.mini', {
          type: 'button', onclick: () => hubDialog(e, { ref: folder ? null : e.model_id, onChange: refresh }),
        }, icon('search', 12), 'Hugging Face')),
      h('label.seed-field', icon(folder ? 'folder' : 'layers', 13), input),
      h('span.tray-hint.wrap', folder
        ? 'A Diffusers folder on this machine. It loads on first use, or at startup with preload.'
        : 'A Hub repo id: Diffusers fetches it into the Hugging Face cache when it first loads. Download it from Hugging Face here to see progress.'));
  }

  function remoteCell(e) {
    return h('div.tray-cell',
      h('span.eyebrow', 'Launch'),
      h('span.tray-hint.wrap', `${e.name} is not started from here${e.loopback ? '' : `: it runs on ${e.host}`}. Add launch settings to start a local ${EXE[e.type] ?? 'engine'} with this server.`),
      e.loopback && h('div', h('button.mini', {
        type: 'button', onclick: () => save(e, { launch: { files: {} } }),
      }, icon('plus', 13), 'Set up launch')));
  }

  function endpointCell(e) {
    if (e.type === 'linked') {
      return h('div.tray-cell', h('span.eyebrow', 'Endpoint'), h('span.cell-big', 'linked instance'),
        h('span.tray-hint', 'Reached through the link, with its token.'));
    }
    if (!e.host) {
      return h('div.tray-cell', h('span.eyebrow', 'Endpoint'), h('span.cell-big', 'in process'),
        h('span.tray-hint', 'Diffusers runs inside this server; no endpoint to manage.'));
    }
    const host = h('input.seed-input', {
      type: 'text', 'aria-label': 'Host', spellcheck: false,
    });
    const port = h('input.seed-input', {
      type: 'number', min: 1, max: 65535, 'aria-label': 'Port',
    });
    bindSetting(e, 'host', host, (engine) => engine.host, (value) => value.trim() ? { host: value.trim() } : null);
    bindSetting(e, 'port', port, (engine) => engine.port, (value) => {
      const number = Number(value);
      if (!Number.isInteger(number) || number < 1 || number > 65535) throw new Error('Enter a port from 1 to 65535.');
      return { port: number };
    });
    const hint = e.api_key_env
      ? `API key from $${e.api_key_env}`
      : e.type === 'sdcpp' ? 'sd-server has no auth. Keep it on loopback or a trusted LAN.' : 'no API key';
    return h('div.tray-cell', h('span.eyebrow', 'Endpoint'),
      h('div.endpoint-row', h('label.seed-field', host), h('label.seed-field', port)),
      h('span.tray-hint', hint));
  }

  function capsCell(e) {
    const all = CAPS[e.kind === 'llm' ? 'llm' : 'image'];
    const declared = e.declared_capabilities;
    const live = new Set(e.capabilities);
    const picked = new Set(declared ?? all);
    const toggle = (cap) => save(e, (confirmed) => {
      const next = new Set(confirmed.declared_capabilities ?? all);
      if (next.has(cap)) next.delete(cap); else next.add(cap);
      return { declared_capabilities: [...next] };
    });
    const vision = e.files.find((f) => f.key === 'llm_vision');
    const hint = e.type === 'sdcpp'
      ? [vision && (vision.path ? 'edit and multi_ref need --llm_vision ✓' : 'edit and multi_ref need --llm_vision'),
        e.family_name && `${e.family_name} sets what it can do`,
        e.loras && (e.loras.path ? 'lora needs a LoRA folder ✓' : 'lora needs a LoRA folder')].filter(Boolean).join(' · ')
      : [e.status === 'ok' ? `the engine reports ${e.capabilities.join(', ') || 'none'}` : 'checked against the engine when it is up',
        e.loras && (e.loras.path ? 'lora needs a LoRA folder ✓' : 'lora needs a LoRA folder')].filter(Boolean).join(' · ');
    return h('div.tray-cell', h('span.eyebrow', 'Capabilities'),
      h('div.tray-opts', all.map((cap) => h('button.pick.cap', {
        type: 'button', class: picked.has(cap) ? 'on' : '', 'aria-pressed': String(picked.has(cap)),
        title: picked.has(cap) && e.status === 'ok' && !live.has(cap) ? `${cap}: declared, but the engine doesn't report it` : cap,
        onclick: () => toggle(cap),
      }, cap))),
      h('span.tray-hint', hint));
  }

  function remoteNote(e) {
    if (e.type === 'linked') {
      return h('div.engine-note',
        h('span.eyebrow', 'Health'),
        h('div.tool-row.wrap', h('span.tool-name', 'LINK'), h('span.tool-args', `${STATUS_WORD[e.status] ?? e.status}${e.detail ? ` · ${e.detail}` : ''}`)),
        h('p.rail-hint', 'The whole model runs on the linked instance that shares it. Pair, unlink and choose what to use on the Links screen.'),
        h('div', h('a.btn-line', { href: '#/links' }, icon('link', 15), 'Linked instances')));
    }
    return h('div.engine-note',
      h('span.eyebrow', 'Health'),
      h('div.tool-row.wrap', h('span.tool-name', 'GET'), h('span.tool-args', `${e.base_url ?? 'in process'} · ${STATUS_WORD[e.status] ?? e.status}${e.detail ? ` · ${e.detail}` : ''}`)),
      h('p.rail-hint', !e.host ? 'It runs inside this server: it loads on first use, or at startup with preload.'
        : e.loopback ? 'Start it yourself, or set up launch to start it from here.'
          : `This engine runs on ${e.host}. Start and update it there; this screen manages only how this server reaches it.`));
  }

  // --- startup log -------------------------------------------------------------------------

  const logBox = h('div.engine-log', { role: 'log', 'aria-live': 'off', tabindex: '0', 'aria-label': 'Startup log' });
  const logFrame = h('div.engine-log-frame.blueprint', corners(), logBox);

  function logPanel(e) {
    const p = e.process;
    const seg = (key, text) => h('button.pick', {
      type: 'button', class: logFilter === key ? 'on' : '', 'aria-pressed': String(logFilter === key),
      onclick: () => { logFilter = key; render(); },
    }, text);
    const span = p?.started_at ? `last run · ${clock(p.started_at)}${p.exited_at ? ` → ${clock(p.exited_at)}` : ' → now'}` : 'not started yet';
    paintLog();
    return h('div.engine-logcol',
      h('div.log-head',
        h('span.eyebrow', 'Startup log'), h('span.mono-meta', span), h('span.spacer'),
        h('div.tray-seg.small', seg('all', 'All'), seg('errors', 'Errors')),
        p?.log_path && iconButton('fileText', 'Open log file', () => openLogFile(e), 15)),
      logFrame);
  }

  function paintLog() {
    clear(logBox);
    const logLines = logSelection?.lines ?? [];
    const lines = logFilter === 'errors' ? logLines.filter((l) => l.error) : logLines;
    if (!lines.length) {
      logBox.append(h('div.muted', logFilter === 'errors' ? 'No errors in this run.' : 'Start the engine to see its output here.'));
    }
    for (const line of lines.slice(-400)) {
      const cmd = line.text.startsWith('$ ');
      logBox.append(h('div.log-line', { class: line.error ? 'error' : cmd ? 'cmd' : '' },
        !cmd && h('span.log-time', `${clock(line.at)}:${new Date(line.at).getSeconds().toString().padStart(2, '0')} `), line.text));
    }
    logBox.scrollTop = logBox.scrollHeight;
  }

  function stopFollowingLog() {
    const previous = logSelection;
    logSelection = null;
    previous?.controller.abort();
  }

  function followSelectedLog() {
    if (current === (logSelection?.name ?? null)) return;
    stopFollowingLog();
    if (!current) return;
    logSelection = { name: current, lines: [], controller: new AbortController() };
    void followLog(logSelection);
  }

  /** The selected engine's live output and state, while this screen is open. */
  async function followLog(selection) {
    const { name, controller } = selection;
    const { signal } = controller;
    const stillSelected = () => logSelection === selection && !signal.aborted;
    const lines = await api.engineLog(name, false, signal).catch(() => []);
    if (!stillSelected()) return;
    selection.lines = lines;
    if (engines.find((engine) => engine.name === name)?.launchable) paintLog();

    // Every line of install output is an event; the screen shows only the step and outcome,
    // so it reloads when those change instead of once per line.
    let shownInstall = installKey(engines.find((x) => x.name === name)?.install);
    try {
      const resp = await api.engineEvents(name, signal);
      if (!stillSelected()) return;
      await readEvents(resp, (type, _id, data) => {
        if (!stillSelected()) return;
        if (type === 'line') {
          lines.push(data);
          if (lines.length > 2000) lines.shift();
          const e = engines.find((x) => x.name === name);
          if (e?.launchable) paintLog();
        } else if (type === 'state') {
          refresh();
          if (data === 'exited') announce(`${name} exited`);
          if (data === 'running') announce(`${name} started`);
        } else if (type === 'install' && installKey(data) !== shownInstall) {
          shownInstall = installKey(data);
          refresh();
        }
      });
    } catch {
      // Aborted, or the connection dropped; the poll keeps the view current.
    }
  }

  // --- actions -------------------------------------------------------------------------------

  const confirmedEngine = (e) => engines.find((engine) => engine.name === e.name) ?? e;

  function bindSetting(e, field, input, read, prepare, options = {}) {
    return settingsFor(e).bindDraft(input, () => read(confirmedEngine(e)), prepare, { ...options, field });
  }

  function settingsFor(e) {
    const { name } = e;
    const existing = settings.get(name);
    if (existing) return existing;

    const editor = createCardEditor();
    const isActive = () => !gone && current === name;
    async function write(patch) {
      if (!patch) return null;
      let updated;
      if (patch.edit_card) {
        await api.useModel(patch.edit_card, { engine: name, role: 'edit' });
        // Model use returns the card. Read the engine to confirm its new settings.
        updated = await api.engine(name);
      } else {
        updated = await api.updateEngine(name, patch);
      }
      owner.revision = ++settingsRevision;
      engines = engines.map((engine) => (engine.name === name ? updated : engine));
      if (Object.hasOwn(patch, 'edit_card')) loadModels();
      return updated;
    }
    async function finishSave(request, { retry, word } = {}) {
      try {
        const updated = await request;
        if (!updated) return;
        if (!gone) renderUpdate();
        loadBackends();
        if (isActive()) toast(word ?? (updated.settings_file
          ? `Saved to ${updated.settings_file.split(/[\\/]/).slice(-2).join('/')}` : 'Applied until the server restarts'));
      } catch (err) {
        if (isActive()) toast(err.message, {
          error: true, action: retry?.available() ? { label: 'Retry', onclick: retry.run } : null,
        });
      }
    }
    const owner = {
      ...bindCardDrafts(editor, { isActive, write, finishSave }),
      revision: 0,
      update(patch) {
        return editor.run(() => write(typeof patch === 'function' ? patch(confirmedEngine(e)) : patch));
      },
      save(patch) {
        return finishSave(owner.update(patch));
      },
    };
    settings.set(name, owner);
    return owner;
  }

  const save = (e, patch) => settingsFor(e).save(patch);

  async function act(call, word) {
    const revision = settingsRevision;
    try {
      const updated = await call();
      if (!gone && !(settings.get(updated.name)?.revision > revision)) {
        engines = engines.map((x) => (x.name === updated.name ? updated : x));
        renderUpdate();
      }
      announce(`${word} ${updated.name}`);
      setTimeout(() => { refresh(); loadBackends(); }, 1500);
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  async function checkUpdate(e) {
    try {
      const u = await api.checkUpdate(e.name);
      const installed = u.current_version || u.installed_version || e.runtime.version;
      const update = { label: 'Update…', onclick: () => installDialog(e, refresh, { force: true }) };
      if (u.error) toast(`Update check failed: ${u.error}`, { error: true });
      else if (u.fallback) toast(u.warning || `${installed} is the ${u.fallback} fallback`, { error: true, action: update });
      else if (u.update_available) toast(`${u.latest_version} is available (installed ${installed})`, { error: true, action: update });
      // Behind, but not far enough to press for an update: say so rather than "up to date".
      else if (u.behind > 0) toast(`${installed} · ${u.behind} build${u.behind === 1 ? '' : 's'} behind ${u.latest_version}`, { action: update });
      else toast(`Up to date · ${installed}`);
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  async function openLogFile(e) {
    try {
      const text = await api.engineLogFile(e.name);
      const url = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
      window.open(url, '_blank', 'noopener');
      setTimeout(() => URL.revokeObjectURL(url), 60_000);
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  function copy(text) {
    navigator.clipboard?.writeText(text).then(() => toast('Command copied'), () => toast(text));
  }

  void refresh();
  const stopWatching = watchDownloads(updateDownloads);
  poll = setInterval(() => { if (!document.hidden) refresh(); }, POLL_MS);

  return {
    el,
    show(name) {
      if (!engines.length) current = name; // still loading: open on it once the list is in
      else if (engines.some((e) => e.name === name)) select(name);
    },
    destroy() {
      gone = true;
      clearInterval(poll);
      stopWatching();
      stopFollowingLog();
      status.destroy();
      strip.destroy();
    },
  };
}

const quote = (arg) => (/[\s"]/.test(arg) ? `"${arg.replace(/"/g, '\\"')}"` : arg);

// --- install dialog (designs 1b, 1c) ------------------------------------------------------------

/** Plan, then follow an install of e's runtime. onChange refreshes whoever opened it. */
export function installDialog(e, onChange = () => {}, { force = false } = {}) {
  const exe = EXE[e.type] ?? e.type;
  const workflow = createEngineInstall(e, {
    force,
    onChange: render,
    onError: (error) => toast(error.message, { error: true }),
    onTerminal: (job) => { announce(`Install ${job.state}`); onChange(); },
    onRefresh: onChange,
  });
  const layer = modal(() => h('div.dialog.blueprint.install-dialog', {
    role: 'dialog', 'aria-modal': 'true', 'aria-label': `Install ${exe}`,
  }), { onDismiss: workflow.close });
  const box = layer.el;
  const close = () => { layer.close(); workflow.close(); };
  let drawPlan;

  function render() {
    const state = workflow.state;
    if (state.job) {
      clear(box).append(...corners());
      renderJob(state.job, state.cancelling);
    } else {
      drawPlan ??= buildPlan();
      drawPlan(state);
    }
  }

  function buildPlan() {
    function drawOptions(group, key, choices, selected, disabled) {
      keepFocus(group, () => group.replaceChildren(...choices.map(([value, text]) => h('button.pick', {
        type: 'button', class: selected === value ? 'on' : '', 'aria-pressed': String(selected === value),
        dataset: { key: value }, disabled, onclick: () => workflow.setOption(key, value),
      }, text))));
    }
    const methods = h('div.tray-seg');
    const accelerators = h('div.tray-seg');
    const hardwareName = h('span.cell-big');
    const driver = h('span.tray-hint');
    const tag = h('input.seed-input', {
      type: 'text', 'aria-label': 'Release tag or git ref', spellcheck: false,
      oninput: () => workflow.setOption('version', tag.value),
    });
    const tagHint = h('span.tray-hint');
    const plan = h('div.install-steps');
    const install = h('button.btn.btn-primary', { type: 'button', onclick: workflow.start }, e.runtime?.installed ? 'Reinstall' : 'Install');
    box.append(
      ...corners(),
      h('div.dialog-head', h('span.eyebrow.accent', `${e.name} · ${e.runtime?.installed ? `installed ${e.runtime.version}` : 'not installed'}`),
        h('div.dialog-title', `${e.runtime?.installed ? 'Reinstall' : 'Install'} ${exe}`)),
      h('div.cell-grid',
        h('div.tray-cell', h('span.eyebrow', 'Method'), methods),
        h('div.tray-cell', h('span.eyebrow', 'Accelerator'), accelerators),
        h('div.tray-cell', h('span.eyebrow', 'This machine'), hardwareName, driver),
        h('div.tray-cell', h('span.eyebrow', 'Tag'), h('label.seed-field', tag), tagHint)),
      plan,
      h('div.dialog-actions', h('button.btn.btn-secondary', { type: 'button', onclick: close }, 'Cancel'), install));

    return ({ options, hardware: hw, preview, planFailed, starting, canInstall }) => {
      drawOptions(methods, 'method', [['auto', 'Auto'], ['release', 'Release'], ['source', 'Source']], options.method, starting);
      const accels = [...new Set([hw?.accelerator, 'cuda', 'vulkan', 'cpu'].filter((a) => a && (hw?.accelerators ?? []).includes(a)))];
      const accelChoices = accels.map((a) => [a, ['cuda', 'cpu'].includes(a) ? a.toUpperCase() : a[0].toUpperCase() + a.slice(1)]);
      if (accelChoices.length) drawOptions(accelerators, 'accelerator', accelChoices, options.accelerator, starting);
      else accelerators.replaceChildren(h('span.tray-hint', 'detecting…'));
      hardwareName.textContent = hw
        ? [hw.gpu ?? (hw.accelerator ?? 'cpu').toUpperCase(), hw.cuda_arch && `sm_${hw.cuda_arch}`].filter(Boolean).join(' · ')
        : 'detecting…';
      driver.textContent = !hw ? '' : hw.driver_cuda ? `driver CUDA ${hw.driver_cuda}`
        : hw.gpu ? 'driver CUDA version not reported' : 'no NVIDIA GPU found';
      if (tag.value !== options.version) tag.value = options.version;
      tag.readOnly = starting;
      tagHint.textContent = (options.version.trim() || 'latest') === 'latest'
        ? 'the newest release, resolved when installing' : 'a release tag or a git ref';

      const steps = [];
      (preview?.attempts ?? []).forEach((a, i) => {
        if (i > 0) steps.push(h('span.tray-hint', `if that fails: ${a.attempt} (${a.method}, ${a.accelerator})`));
        else a.steps.forEach((label, n) => steps.push(h('div.lin-row', h('span.lin-thumb.arrow.pending.step-n', String(n + 1)), h('span', label))));
      });
      append(clear(plan), [
        h('span.eyebrow', 'Plan · nothing is downloaded yet'),
        preview?.directory && h('span.tray-hint.wrap', `Installs on this machine, into ${preview.directory}.`),
        preview ? steps : h('span.tray-hint', planFailed ? 'Could not load the plan.' : 'Working out the plan…'),
        h('span.tray-hint', 'Auto falls back to a source build, then CPU. Any fallback is reported before activating.'),
      ]);
      install.disabled = !canInstall;
    };
  }

  function renderJob(job, cancelling) {
    const done = job.state !== 'running';
    const pct = job.fraction >= 0 ? Math.round(job.fraction * 100) : null;
    const rows = [];
    const total = Math.max(job.total, 1);
    for (let n = 1; n <= total; n += 1) {
      const past = n < job.step || (done && job.state === 'succeeded');
      const now = n === job.step && !done;
      rows.push(h('div.lin-row', { class: !past && !now ? 'later' : '' },
        h('span.lin-thumb.arrow.step-n', { class: now ? 'now' : past ? '' : 'pending' }, past ? icon('check', 13) : String(n)),
        h('span', { class: now ? 'lin-label' : '' }, n === job.step ? job.label : past ? `step ${n}` : `step ${n}`)));
      if (now) {
        rows.push(h('div.job-progress.step-progress',
          h('div.job-step', h('span.job-step-n', job.label || 'Working'), h('span.mono-meta.accent', pct == null ? '' : `${pct}%`)),
          h('div.step-bar', h('i', { style: { width: `${pct ?? 0}%` } }))));
      }
    }
    const chip = job.state === 'running' ? h('span.state.run', `STEP ${job.step || 1} / ${job.total || '?'}`)
      : job.state === 'succeeded' ? h('span.state.done', 'INSTALLED') : h('span.state.fail', job.state.toUpperCase());
    // The dom.js append: the native one would print a missing error or warning as "null".
    append(box, [
      h('div.dialog-head.row', h('div', h('span.eyebrow.accent', `${e.name} · ${done ? job.state : 'installing'}`),
        h('div.dialog-title', `Install ${exe}`)), chip),
      h('div.install-steps', rows),
      job.error && h('div.msg-error', job.error),
      job.warning && h('div.tool-error', h('span', job.warning)),
      h('div.reason-box.install-output', (job.output ?? []).slice(-6).join('\n') || 'starting…'),
      h('div.dialog-actions', done
        ? h('button.btn.btn-primary', { type: 'button', onclick: close }, 'Close')
        : [
          h('button.btn.btn-secondary', { type: 'button', disabled: cancelling, onclick: workflow.cancel }, 'Cancel install'),
          h('button.btn.btn-secondary', { type: 'button', onclick: close }, 'Run in background'),
        ]),
    ]);
  }

  workflow.open();
  return { ...layer, close };
}

// --- the status line's popover (design 1d) ---------------------------------------------------

/** Under the status line: the default engines, with Start and Log for local ones. */
export function enginePopover(anchor, list, close) {
  const shown = list.filter((e) => e.default_for.length);
  const rect = anchor.getBoundingClientRect();
  const go = (hash) => { close({ restore: false }); location.hash = hash; };
  const rows = shown.map((e) => {
    // Something already answers on its port (started elsewhere): nothing to start.
    const stopped = e.launchable && e.status !== 'ok' && !['starting', 'running', 'stopping'].includes(e.process?.state);
    const roles = e.default_for.map((t) => (t === 't2i' ? 'image' : t)).join(' · ');
    return h('div.pop-engine',
      h('div.pop-engine-row',
        h('span.ring', { class: e.status === 'ok' ? 'ok' : '' }),
        h('div.engine-text',
          h('span.engine-name', e.name, h('span.engine-default', roles)),
          h('span.engine-meta', e.process?.state === 'exited'
            ? [`exited with code ${e.process.exit_code}`, e.process.exited_at && clock(e.process.exited_at), e.process.summary].filter(Boolean).join(' · ')
            : [e.model, STATUS_WORD[e.status] ?? e.status, e.status === 'ok' && e.detail == null ? null : e.detail].filter(Boolean).join(' · ')))),
      (stopped || e.process) && h('div.pop-actions',
        stopped && e.enabled && h('button.mini.primary', {
          type: 'button',
          onclick: async () => {
            try {
              await api.startEngine(e.name);
              toast(`Starting ${e.name}`);
              setTimeout(loadBackends, 1500);
              close();
            } catch (err) {
              toast(err.message, { error: true, action: { label: 'Engines', onclick: () => go(`#/engines/${e.name}`) } });
            }
          },
        }, icon('play', 12), 'Start'),
        e.process && h('button.mini', { type: 'button', onclick: () => go(`#/engines/${e.name}`) }, icon('fileText', 13), 'Log')));
  });
  return h('div.menu.blueprint.engine-pop', {
    role: 'dialog', 'aria-label': 'Engines',
    style: { top: `${rect.bottom + 8}px`, right: `${Math.max(8, window.innerWidth - rect.right)}px` },
  },
  corners(),
  rows.length ? rows : h('div.pop-engine', h('span.tray-hint', 'No default engines are configured.')),
  h('button.menu-item.pop-settings', { type: 'button', onclick: () => go('#/engines') },
    icon('sliders', 15), 'Engine settings', h('span.spacer'), icon('arrowRight', 15)),
  h('button.menu-item.pop-settings', { type: 'button', onclick: () => go('#/agents') },
    icon('bot', 15), 'Agents', h('span.spacer'), icon('arrowRight', 15)),
  h('button.menu-item.pop-settings', { type: 'button', onclick: () => go('#/models') },
    icon('layers', 15), 'Model library', h('span.spacer'), icon('arrowRight', 15)),
  h('button.menu-item.pop-settings', { type: 'button', onclick: () => go('#/loras') },
    icon('puzzle', 15), 'LoRA library', h('span.spacer'), icon('arrowRight', 15)),
  h('button.menu-item.pop-settings', { type: 'button', onclick: () => go('#/artifacts') },
    icon('image', 15), 'Artifact library', h('span.spacer'), icon('arrowRight', 15)),
  h('button.menu-item.pop-settings', { type: 'button', onclick: () => go('#/links') },
    icon('link', 15), 'Linked instances', h('span.spacer'), icon('arrowRight', 15)));
}
