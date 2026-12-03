// Hugging Face (from the Engines screen): find a model repo, see which of its files can fill
// each of an engine's model settings, and use a copy already on this machine or download one.
//
// The server reads each repo's layout (GGUF quants and shards, mmproj projectors, Diffusers
// pipelines, ComfyUI repackages) and matches it to the engine, so this dialog only shows the
// result. Downloads run on the server and keep going after the dialog closes; once done, they
// set the engine's setting, as an edit on the Engines screen would.
//
// For a new agent (agentTarget), it only lists GGUF repos with a vision projector, since an
// agent must see images, and those whose chat template takes tools first. Picking one hands
// the repo back: the agent dialog then picks its quant and projector.

import { api } from './api.js';
import { announce, dialog, modal, toast } from './chrome.js';
import { append, corners, h, icon, clear } from './dom.js';
import { cancelHubDownload, downloadJobs, isActiveDownload, isDownloadProgress, startHubDownload, watchDownloads } from './hub-downloads.js';
import { createHubNavigation, TRENDING_TASK } from './hub-navigation.js';

export { looksLikeRef } from './model-files.js';

const FORMATS = [['gguf', 'GGUF'], ['diffusers', 'Diffusers'], ['safetensors', 'Safetensors'], ['any', 'Any']];
const KIND = {
  gguf: 'GGUF quants', diffusers: 'Diffusers pipeline', comfy: 'ComfyUI files',
  transformers: 'transformers checkpoint', safetensors: 'safetensors files', unknown: 'no model files',
};
const COMPONENT = {
  model: 'model', mmproj: 'vision projector', diffusion_model: 'diffusion model', vae: 'VAE',
  text_encoder: 'text encoder', lora: 'LoRA (not loaded here)', other: 'not loaded here',
};
const SHOWN = 6; // candidates per setting before "show all"
const WHERE = { hf_cache: 'in the HF cache', models_dir: 'downloaded', lora_dir: 'in the LoRA folder' };
/** A LoRA not in the LoRA folder yet, but on this machine: installing copies it. */
const COPY_FROM = { hf_cache: 'copies from the HF cache', models_dir: 'copies from the models folder' };
const EXE_WORD = 'sd-server';
// Tokens are made on the Hub itself, whichever endpoint (a mirror) the server reads through.
const TOKENS_PAGE = 'https://huggingface.co/settings/tokens';

const size = (bytes) => (bytes == null ? '' : bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB`
  : bytes >= 1e6 ? `${Math.round(bytes / 1e6)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`);
const count = (n) => (n == null ? '' : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${Math.round(n / 1e3)}k` : String(n));
const day = (iso) => (iso ? iso.slice(0, 10) : '');
const norm = (path) => path.replace(/\\/g, '/');

/** The dialog's target for a new agent: vision models only, tool callers first. */
export function agentTarget() {
  return { name: 'new-agent', label: 'New agent', type: 'llamacpp', agent: true };
}

/** Open the dialog for engine e. ref opens that repo straight away.
 *
 * A model card can be the target instead (modelTarget, whose `card` is the card's id): its
 * slots are matched instead of an engine's settings, and a download or a "Use" fills the
 * card's slot. (An engine's own `model` is what it reports running, not a card.)
 *
 * With onPick, nothing is downloaded: a repo lists its model files, and the one picked is
 * handed back ({repo, sha, variant, name, size_bytes, local, ref}) for a card not made yet. */
export function hubDialog(e, { ref = null, onChange = () => {}, onPick = null } = {}) {
  const navigation = createHubNavigation(e, {
    ref, picking: !!onPick, onChange: render, onPickRepo: pickRepo,
    onError: (error) => toast(error.message, { error: true }),
  });
  const browse = navigation.state;
  const state = {
    status: null,
    focusSearch: !ref, // once, when the search view is first shown
    editingFolder: false,
    editingToken: false,
    focusToken: false, // once, when the token field opens
    tokenDraft: '', // what is typed so far, kept across re-renders (a download's progress)
  };
  const requested = new Set(); // jobs started in this dialog, even if the user browses away
  const meters = new Map(); // variant id ('' for the pipeline) -> {bar, label}
  let stopWatching = () => {};
  let closed = false;
  let box;
  const layer = modal((close) => {
    box = h('div.dialog.blueprint.hub-dialog', { role: 'dialog', 'aria-modal': 'true', 'aria-label': `Hugging Face models for ${e.label ?? e.name}` });
    box.close = () => { close(); dismiss(); };
    return box;
  }, { onDismiss: dismiss });

  function dismiss() {
    if (closed) return;
    closed = true;
    navigation.close();
    stopWatching();
    onChange();
  }

  // --- rendering -------------------------------------------------------------------------

  function render() {
    if (closed) return;
    meters.clear();
    clear(box).append(...corners());
    append(box, [head(), browse.view === 'repo' ? repoView() : searchView(), foot()]);
  }

  function head() {
    return h('div.dialog-head.row',
      h('div',
        h('span.eyebrow.accent', `${e.label ?? e.name} · Hugging Face`),
        h('div.dialog-title', browse.repo?.id ?? 'Find a model')),
      h('button.icon-btn', { type: 'button', 'aria-label': 'Close', title: 'Close', onclick: () => box.close() }, icon('x', 16)));
  }

  function foot() {
    const s = state.status;
    if (!s) return null;
    return h('div.hub-foot', tokenRow(s), folderRow(s));
  }

  /** Whose token the server uses, and setting it here: saved where `hf auth login` saves it. */
  function tokenRow(s) {
    if (state.editingToken) {
      const input = h('input.seed-input.path-input', {
        type: 'password', value: state.tokenDraft, autocomplete: 'off', spellcheck: false,
        placeholder: 'hf_…', 'aria-label': 'Hugging Face access token',
        oninput: () => { state.tokenDraft = input.value; },
        onkeydown: (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); saveToken(input, save); } },
      });
      const save = h('button.mini.primary', { type: 'button', onclick: () => saveToken(input, save) }, 'Save');
      if (state.focusToken) {
        state.focusToken = false;
        setTimeout(() => input.focus());
      }
      return h('div.hub-foot-edit',
        h('div.hub-foot-row.hub-folder',
          h('label.seed-field', icon('key', 13), input), save,
          h('button.mini', { type: 'button', onclick: closeToken }, 'Cancel')),
        h('span.tray-hint.wrap', 'A read token is enough: ',
          h('a', { href: TOKENS_PAGE, target: '_blank', rel: 'noopener noreferrer' }, 'make one on the Hub'),
          `. The Hub checks it first. It is saved to ${s.token_file}, where the hf CLI and Diffusers on this machine find it too.`));
    }
    const text = !s.token ? 'No Hub token: gated and private repos need one'
      : s.token_valid === false ? `The Hub rejected the token from ${s.token_source}`
        : s.account ? `Signed in to the Hub as ${s.account} · token from ${s.token_source}`
          : `Hub token from ${s.token_source}`;
    const fromEnv = s.token && !s.token_editable;
    return h('div.hub-foot-row', { class: s.token_valid === false ? 'bad' : '' },
      icon('key', 13),
      h('span.tray-hint.wrap', { title: fromEnv ? 'Set where the server starts; it wins over a token set here.' : '' },
        fromEnv ? `${text} (the server's environment)` : text),
      s.token_editable && h('button.mini', { type: 'button', onclick: editToken }, s.token ? 'Change token' : 'Set token'),
      s.token_editable && s.token && h('button.mini', { type: 'button', onclick: logOut }, 'Log out'));
  }

  function folderRow(s) {
    if (state.editingFolder) {
      const input = h('input.seed-input.path-input', {
        type: 'text', value: s.models_dir, spellcheck: false, 'aria-label': 'Models folder',
        onkeydown: (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); saveFolder(input.value); } },
      });
      setTimeout(() => input.select());
      return h('div.hub-foot-row.hub-folder',
        h('label.seed-field', icon('folder', 13), input),
        h('button.mini.primary', { type: 'button', onclick: () => saveFolder(input.value) }, 'Save'),
        h('button.mini', { type: 'button', onclick: () => { state.editingFolder = false; render(); } }, 'Cancel'));
    }
    return h('div.hub-foot-row',
      icon('folder', 13),
      h('span.tray-hint.wrap', `Downloads go to ${s.models_dir}${s.hf_cache ? ' · copies in the Hugging Face cache are used in place' : ''}`),
      h('button.mini', { type: 'button', onclick: () => { state.editingFolder = true; state.editingToken = false; render(); } }, 'Change folder'));
  }

  function editToken() {
    Object.assign(state, { editingToken: true, editingFolder: false, focusToken: true, tokenDraft: '' });
    render();
  }

  function closeToken() {
    Object.assign(state, { editingToken: false, tokenDraft: '' });
    render();
  }

  async function saveToken(input, button) {
    const value = input.value.trim();
    if (!value) { input.focus(); return; }
    button.disabled = true;
    try {
      state.status = await api.setHubToken(value);
      toast(state.status.account ? `Signed in to the Hub as ${state.status.account}` : 'Hub token saved');
      Object.assign(state, { editingToken: false, tokenDraft: '' });
      await navigation.refreshRepo();
      render();
    } catch (err) {
      button.disabled = false;
      toast(err.message, { error: true });
      input.select();
    }
  }

  async function logOut() {
    const s = state.status;
    const ok = await dialog({
      title: 'Log out of the Hub?',
      body: `This removes the token saved at ${s.token_file}, so the hf CLI on this machine is logged out too. Gated and private repos stop working until a token is set again.`,
      confirm: 'Log out', danger: true,
    });
    if (!ok) return;
    try {
      state.status = await api.clearHubToken();
      toast('Logged out of the Hub');
      render();
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  async function saveFolder(value) {
    if (!value.trim()) return;
    try {
      state.status = await api.updateHub({ models_dir: value.trim() });
      state.editingFolder = false;
      toast(`Downloads now go to ${state.status.models_dir}`);
      await navigation.refreshRepo();
      render();
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  function searchView() {
    const input = h('input.seed-input', {
      type: 'search', value: browse.query, spellcheck: false, 'aria-label': 'Search the Hub, or paste a repo',
      placeholder: 'Search, or paste a repo, URL or repo:QUANT',
      onkeydown: (ev) => { if (ev.key === 'Enter') { ev.preventDefault(); navigation.submit(input.value); } },
    });
    if (state.focusSearch) {
      state.focusSearch = false;
      setTimeout(() => input.focus());
    }
    const seg = !e.agent && h('div.tray-seg.hub-formats', FORMATS.map(([key, text]) => h('button.pick', {
      type: 'button', class: browse.format === key ? 'on' : '', 'aria-pressed': String(browse.format === key),
      onclick: () => navigation.setFormat(key),
    }, text)));
    const rows = browse.results == null
      ? [h('span.tray-hint', browse.loading ? 'Searching…' : '')]
      : browse.results.length
        ? browse.results.map(resultRow)
        : [h('span.tray-hint', 'Nothing found.')];
    return h('div.hub-body',
      h('div.hub-search',
        h('label.seed-field', icon('search', 14), input),
        h('button.btn.btn-primary', { type: 'button', onclick: () => navigation.submit(input.value) }, 'Search')),
      seg,
      browse.base && h('div.hub-banner', h('span.mono-meta.wrap', `quantized versions of ${browse.base}`),
        h('button.mini', { type: 'button', onclick: navigation.clearBase }, 'Clear')),
      e.agent
        ? h('span.eyebrow', `${browse.query || browse.base ? 'Results' : 'Trending'} · GGUF that sees images · tool callers first`)
        : h('span.eyebrow', browse.query || browse.base ? 'Results'
          : ['Trending', TRENDING_TASK[e.type], FORMATS.find(([k]) => k === browse.format)[1]].filter(Boolean).join(' · ')),
      e.agent && h('span.tray-hint.wrap', 'Only models with a vision projector are listed: an agent sees the images it makes. Those whose chat template takes tools can make images themselves.'),
      h('div.hub-results', rows));
  }

  function gatedNote(s) {
    if (s?.token && s.token_valid !== false) {
      const who = s.account ? `the account ${s.account}` : 'the account whose token this server uses';
      return h('div.tool-error', h('span', `Gated: accept its terms on the Hub with ${who}.`));
    }
    const text = !s?.token ? 'Gated: accept its terms on the Hub, then set a Hub token.'
      : s.token_editable ? 'Gated, and the Hub rejected this server\'s token.'
        : `Gated, and the Hub rejected this server's token: change ${s.token_source} where the server starts.`;
    return h('div.tool-error', h('span', text),
      s?.token_editable && h('button.mini', { type: 'button', onclick: editToken }, icon('key', 12), s.token ? 'Change token' : 'Set token'));
  }

  function resultRow(r) {
    if (e.agent) return agentRow(r);
    const meta = [r.task, r.downloads != null && `↓ ${count(r.downloads)}`, r.likes != null && `♥ ${count(r.likes)}`,
      day(r.updated_at), ...r.formats.map((f) => f.toUpperCase())].filter(Boolean).join(' · ');
    return h('button.hub-result', { type: 'button', onclick: () => navigation.openRepo(r.id) },
      h('span.hub-result-id', r.id, r.gated && h('span.state.wait', 'GATED')),
      h('span.mono-meta', meta));
  }

  /** A vision model for a new agent: whether it calls tools, then its size and standing. */
  function agentRow(r) {
    const meta = [r.params, r.architecture, r.downloads != null && `↓ ${count(r.downloads)}`,
      r.likes != null && `♥ ${count(r.likes)}`, day(r.updated_at)].filter(Boolean).join(' · ');
    const tools = r.tools === true ? h('span.state.done', { title: 'Its chat template takes tools' }, 'CALLS TOOLS')
      : r.tools === false ? h('span.state.wait', { title: 'Its chat template takes no tools: it can’t make images itself' }, 'NO TOOLS')
        : h('span.state', { title: 'The Hub has no chat template for it' }, 'TOOLS ?');
    return h('button.hub-result.hub-agent', { type: 'button', onclick: () => pickRepo(r.id) },
      h('span.hub-result-id', r.id, r.gated && h('span.state.wait', 'GATED')),
      h('span.hub-agent-fit', h('span.state.done', 'SEES IMAGES'), tools),
      h('span.mono-meta', meta));
  }

  function pickRepo(id) {
    box.close();
    onPick?.({ ref: id, repo: id });
  }

  function repoView() {
    const r = browse.repo;
    const back = h('button.mini', { type: 'button', onclick: navigation.back },
      icon('chevronLeft', 13), 'Search');
    if (!r) {
      return h('div.hub-body', h('div', back), h('span.tray-hint', browse.loading ? `Reading ${browse.ref}…` : ''));
    }
    const meta = [KIND[r.kind], r.task, r.downloads != null && `↓ ${count(r.downloads)}`, r.likes != null && `♥ ${count(r.likes)}`,
      r.sha && `commit ${r.sha.slice(0, 7)}`].filter(Boolean).join(' · ');
    const body = h('div.hub-body',
      h('div.hub-repo-head', back, h('span.mono-meta.wrap', meta), h('span.spacer'),
        h('a.mini', { href: r.url, target: '_blank', rel: 'noopener noreferrer' }, 'Open on the Hub', icon('external', 12))),
      r.gated && gatedNote(state.status),
      r.notes.map((n) => h('span.tray-hint.wrap', n)));
    if (onPick) {
      body.append(pickCell(r));
      if (r.base_models.length) {
        body.append(h('div.hub-bases', h('span.mono-meta', 'based on'),
          r.base_models.map((b) => h('button.mini', { type: 'button', onclick: () => navigation.openRepo(b) }, b))));
      }
      return body;
    }
    // A repo of LoRAs fills no model setting: show only its LoRAs, not every empty setting.
    const loras = r.roles.some((role) => role.key === 'lora' && role.candidates.length);
    const models = r.roles.some((role) => role.key !== 'lora' && role.candidates.length);
    if (e.type === 'diffusers' && (r.pipeline || !loras)) body.append(pipelineCell(r));
    // A model card's slot: that slot only.
    const roles = e.slot ? r.roles.filter((role) => role.key === e.slot) : r.roles;
    body.append(...roles.map((role) => (role.key === 'lora' ? (role.candidates.length ? loraCell(r, role) : null)
      : e.type === 'diffusers' || (loras && !models) ? null : roleCell(r, role))).filter(Boolean));
    const quantizable = ['transformers', 'diffusers', 'safetensors'].includes(r.kind) || !r.roles.some((x) => x.candidates.length);
    if (quantizable) {
      body.append(h('div', h('button.mini', { type: 'button', onclick: () => navigation.quantized(r.id) }, icon('layers', 13), 'Quantized versions of this model')));
    }
    if (r.base_models.length) {
      body.append(h('div.hub-bases', h('span.mono-meta', 'based on'),
        r.base_models.map((b) => h('button.mini', { type: 'button', onclick: () => navigation.openRepo(b) }, b))));
    }
    const fits = new Set(r.roles.flatMap((x) => x.candidates));
    const rest = r.variants.filter((v) => !fits.has(v.id));
    if (rest.length && e.type !== 'diffusers') {
      body.append(h('details.hub-rest', h('summary.mono-meta', `${rest.length} other file${rest.length === 1 ? '' : 's'} this engine doesn't load`),
        rest.map((v) => h('div.hub-variant.dim', h('span.hub-name', v.name), h('span.mono-meta', COMPONENT[v.component]),
          h('span.mono-meta', size(v.size_bytes)), h('span'), h('span')))));
    }
    return body;
  }

  /** Picking for a card not made yet: the repo's model files, each to use. */
  function pickCell(r) {
    const mains = r.variants.filter((v) => ['diffusion_model', 'model'].includes(v.component));
    const list = mains.length ? mains : r.variants.filter((v) => !['lora', 'other'].includes(v.component));
    const all = browse.expanded.has('pick');
    const shown = all ? list : list.slice(0, SHOWN * 2);
    const pick = (v) => {
      box.close();
      onPick({
        repo: r.id, sha: r.sha ?? null, variant: v.id, name: v.name, size_bytes: v.size_bytes ?? null,
        local: v.local?.path ?? null, ref: `hf://${r.id}/${v.id}`,
      });
    };
    return h('div.tray-cell.hub-role',
      h('div.cell-head', h('span.eyebrow', 'Model files'), h('span.spacer'),
        h('span.mono-meta', `${list.length} in this repo`)),
      list.length
        ? shown.map((v) => h('div.hub-variant',
          h('span.hub-name', { title: v.files.map((f) => f.path).join('\n') }, v.name,
            v.shards > 1 && h('span.hub-tag', `${v.shards} shards`)),
          h('span.mono-meta', v.quant ?? v.format),
          h('span.mono-meta', size(v.size_bytes)),
          h('span.mono-meta', v.local ? WHERE[v.local.source] : ''),
          h('button.mini.primary', { type: 'button', onclick: () => pick(v) }, v.local ? 'Use this' : 'Pick')))
        : h('span.tray-hint', 'Nothing in this repo is a model file sd-server loads.'),
      list.length > SHOWN * 2 && h('div', h('button.mini', {
        type: 'button', onclick: () => { if (all) browse.expanded.delete('pick'); else browse.expanded.add('pick'); render(); },
      }, all ? 'Show fewer' : `Show all ${list.length}`)));
  }

  function roleCell(r, role) {
    const byId = new Map(r.variants.map((v) => [v.id, v]));
    const ordered = role.candidates.map((id) => byId.get(id)).filter(Boolean);
    if (role.suggested) ordered.sort((a, b) => (b.id === role.suggested) - (a.id === role.suggested));
    const all = browse.expanded.has(role.key);
    const shown = all ? ordered : ordered.slice(0, SHOWN);
    const current = role.current ? role.current.split(/[\\/]/).pop() : 'not set';
    return h('div.tray-cell.hub-role',
      h('div.cell-head', h('span.eyebrow', `${role.flag} · ${role.what}`), h('span.spacer'),
        h('span.mono-meta', { title: role.current ?? '' }, `now: ${current}`)),
      ordered.length
        ? shown.map((v) => variantRow(r, role, v))
        : h('span.tray-hint', 'Nothing in this repo fits here.'),
      ordered.length > SHOWN && h('div', h('button.mini', {
        type: 'button', onclick: () => { if (all) browse.expanded.delete(role.key); else browse.expanded.add(role.key); render(); },
      }, all ? 'Show fewer' : `Show all ${ordered.length}`)));
  }

  function variantRow(r, role, v) {
    const target = `${e.name}.${role.key}`;
    const local = v.local;
    const lora = role.key === 'lora';
    const where = local ? WHERE[local.source] : v.partial_bytes ? `${Math.floor((100 * v.partial_bytes) / v.size_bytes)}% downloaded`
      : v.copy_from ? h('span', { title: `Install copies it from ${v.copy_from.path}: nothing to download` }, COPY_FROM[v.copy_from.source]) : '';
    // A LoRA is used by being in the folder: installed is all there is to it.
    const installed = lora && local && !activeJob(r, v.id);
    return h('div.hub-variant', { class: v.id === role.suggested ? 'suggested' : '' },
      h('span.hub-name', { title: v.files.map((f) => f.path).join('\n') }, v.name,
        v.id === role.suggested && h('span.hub-tag', 'suggested'),
        v.shards > 1 && h('span.hub-tag', `${v.shards} shards`)),
      h('span.mono-meta', v.quant ?? v.format),
      h('span.mono-meta', size(v.size_bytes)),
      h('span.mono-meta', where),
      installed
        ? h('span.mono-meta.hub-installed', { title: local.path }, icon('check', 12), 'Installed')
        : action(r, v.id, local, target, () => ({ variant: v.id, key: role.key }),
          v.partial_bytes ? 'Resume' : lora ? 'Install' : 'Download'));
  }

  /** The repo's LoRAs, installed into the engine's LoRA folder (none: no cell). */
  function loraCell(r, role) {
    const cell = roleCell(r, role);
    const folder = role.folder.split(/[\\/]/).slice(-2).join('/');
    cell.querySelector('.cell-head .mono-meta').replaceWith(h('span.mono-meta', { title: role.folder }, `into …/${folder}`));
    const apply = 'Apply it with a preset or from the prompt bar.';
    cell.append(h('span.tray-hint.wrap', e.type === 'diffusers'
      ? `${role.current ? '' : `Installing one sets lora_dir to ${role.folder}. `}Diffusers lists a LoRA installed here at once. ${apply}`
      : role.current ? `sd-server finds a LoRA installed here without a restart. ${apply}`
        : `Installing one sets --lora-model-dir to ${role.folder}; ${EXE_WORD} needs a restart to load it.`));
    return cell;
  }

  function pipelineCell(r) {
    const p = r.pipeline;
    const role = r.roles[0];
    const cell = h('div.tray-cell.hub-role', h('div.cell-head', h('span.eyebrow', 'model_id · Diffusers pipeline'), h('span.spacer'),
      h('span.mono-meta', { title: role?.current ?? '' }, `now: ${role?.current ?? 'not set'}`)));
    if (!p) {
      cell.append(h('span.tray-hint.wrap', 'Not a Diffusers pipeline: the diffusers backend loads a repo with a model_index.json.'));
      return cell;
    }
    const target = `${e.name}.model_id`;
    const usingId = role?.current === r.id;
    // In the Hugging Face cache, Diffusers finds it by repo id (and follows later commits).
    const cached = p.local?.source === 'hf_cache';
    const button = !p.compatible ? h('span')
      : cached ? h('button.mini', { type: 'button', disabled: usingId, onclick: () => assign('model_id', r.id) }, usingId ? [icon('check', 12), 'In use'] : 'Use')
        : action(r, '', p.local, target, () => ({ key: 'model_id' }), p.partial_bytes ? 'Resume' : 'Download');
    append(cell, [
      h('div.hub-variant',
        h('span.hub-name', p.pipeline_class ?? 'Diffusers pipeline'),
        h('span.mono-meta', `${p.components.length} parts`),
        h('span.mono-meta', size(p.size_bytes)),
        h('span.mono-meta', p.local ? (cached ? 'in the HF cache' : 'downloaded') : p.partial_bytes ? `${Math.floor((100 * p.partial_bytes) / p.size_bytes)}% downloaded` : ''),
        button),
      h('span.tray-hint.wrap', p.compatible ? p.components.join(' · ') : `Can't be used: ${p.problem}.`),
      p.compatible && !p.local && h('div.hub-alt',
        h('button.mini', { type: 'button', disabled: usingId, onclick: () => assign('model_id', r.id) }, usingId ? 'Using the repo id' : 'Use the repo id instead'),
        h('span.tray-hint.wrap', 'Diffusers then downloads it into the Hugging Face cache when the model first loads, without progress here.')),
    ]);
    return cell;
  }

  /** Use / In use / progress / Download for one variant ('' is the pipeline). */
  function action(r, id, local, target, body, word) {
    const job = activeJob(r, id);
    if (job) return meter(id, job);
    if (local) {
      const using = local.in_use.includes(target);
      return h('button.mini', { type: 'button', disabled: using, title: local.path, onclick: () => assign(target.split('.').pop(), local.path) },
        using ? [icon('check', 12), 'In use'] : 'Use');
    }
    return h('button.mini.primary', { type: 'button', onclick: () => download(r, body()) }, icon('download', 12), word);
  }

  function meter(id, job) {
    const bar = h('i');
    const label = h('span.mono-meta');
    const el = h('div.hub-meter', h('div.step-bar', bar), label,
      h('button.icon-btn.hub-cancel', { type: 'button', title: 'Cancel download', 'aria-label': 'Cancel download', onclick: () => cancel(job.id) }, icon('x', 12)));
    meters.set(id, { bar, label });
    paint(id, job);
    return el;
  }

  function paint(id, job) {
    const m = meters.get(id);
    if (!m) return;
    const pct = job.total_bytes ? Math.min(100, Math.floor((100 * job.done_bytes) / job.total_bytes)) : 0;
    m.bar.style.width = `${pct}%`;
    const speed = job.speed_bps ? ` · ${size(job.speed_bps)}/s` : '';
    m.label.textContent = job.state === 'queued' ? 'queued' : `${pct}%${speed}`;
    m.label.title = [job.current_file, job.warning].filter(Boolean).join('\n');
  }

  function activeJob(r, id) {
    const end = norm(id ? `/${r.id}/${id}` : `/${r.id}`);
    return downloadJobs().find((job) => isActiveDownload(job) && norm(job.target ?? '').endsWith(end)) ?? null;
  }

  // --- actions -------------------------------------------------------------------------------

  async function assign(key, value) {
    const patch = key === 'model_id' ? { model_id: value } : { launch: { files: { [key]: value } } };
    try {
      // An engine that runs a model card loads the card's files.
      const card = e.card ?? (key !== 'model_id' ? e.model_card : null);
      if (card) await api.updateModel(card, { components: { [key]: value } });
      else await api.updateEngine(e.name, patch);
      toast(`${key} set to ${value.split(/[\\/]/).pop()}`);
      onChange();
      void navigation.refreshRepo();
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  async function download(r, body) {
    try {
      const target = e.card ? { model: e.card } : { engine: e.name };
      const job = await startHubDownload({ repo: r.id, revision: r.sha ?? undefined, ...target, ...body });
      requested.add(job.id);
      announce(`Downloading ${job.label}`);
      render();
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  async function cancel(id) {
    try {
      await cancelHubDownload(id);
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  function updateDownloads(changes, { initial }) {
    const r = browse.repo;
    const displayed = changes.filter(({ job, previous }) => r?.id === (job ?? previous).repo);
    let refresh = false;
    for (const { job, previous } of changes) {
      if (!job || isActiveDownload(job) || job.state === previous?.state) continue;
      const ours = requested.delete(job.id) || job.repo === r?.id;
      if (!ours || initial) continue;
      if (job.state === 'succeeded') {
        announce(`Downloaded ${job.label}`);
        const folderSet = job.assign.some((a) => a.endsWith('.lora_model_dir'));
        const load = folderSet ? ` · ${e.process?.state === 'running' ? 'restart' : 'start'} ${EXE_WORD} to load it` : '';
        toast(job.warning ? `${job.label}: ${job.warning}` : `Downloaded ${job.label}${job.assign.length ? ` · set ${job.assign.join(', ')}` : ''}${load}`, { error: !!job.warning });
        refresh = true;
      } else if (job.state === 'failed') {
        toast(`${job.label}: ${job.error}`, { error: true });
      }
    }
    if (refresh) onChange();
    if (!displayed.length || browse.view !== 'repo') return;
    if (displayed.every(isDownloadProgress)) {
      for (const id of meters.keys()) {
        const job = activeJob(r, id);
        if (job) paint(id, job);
      }
    } else {
      render();
      if (displayed.some(({ job, previous }) => !isActiveDownload(job) && (!initial || isActiveDownload(previous)))) {
        void navigation.refreshRepo();
      }
    }
  }

  api.hub().then((s) => { state.status = s; render(); }, () => {});
  void navigation.start();
  if (!onPick) stopWatching = watchDownloads(updateDownloads);
  return { ...layer, close: box.close };
}

/** A model card's slot as the dialog's target (in place of an engine). */
export function modelTarget(card, slot = null) {
  return { name: `model:${card.id}`, label: slot ? `${card.name} · ${slot}` : card.name, type: 'sdcpp', card: card.id, slot };
}
