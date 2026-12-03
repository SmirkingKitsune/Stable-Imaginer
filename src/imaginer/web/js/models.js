// The model library and one model card.
//
// #/models: a card per image model imported for sd-server, with its family (an sd-server
// recipe: SDXL, FLUX.1, Qwen Image 2.1...), whether every file it needs is here, and which
// engines run it. Below them, every component file on disk with the cards that use it, so a
// FLUX VAE or a T5 encoder is reused rather than downloaded again.
//
// #/models/<id> (design "Model Cards" 2a): readiness as the headline with one next action,
// then a section rail: its files (a missing one opens as a fix-it row), sampling as values
// beside their family defaults, presets as a matrix of what each changes, and prompting,
// launch arguments, notes and cover folded below. Every edit saves as you leave its field.
//
// Importing (2c, 1g, 2b) takes three steps: where the model is (dropped, a path, or the Hub),
// which family it is (ranked guesses), and what else it needs, drawn as its pipeline with
// each file matched to one already here, to download, or to leave for later.

import { api, setImage, setImageUrl } from './api.js';
import { formatArgv, parseArgv } from './argv.js';
import { bindCardDrafts, createCardEditor } from './card-editor.js';
import { connectionStrip, dialog, menu, modal, statusLine, toast } from './chrome.js';
import { append, corners, h, icon, iconButton, clear, keepFocus } from './dom.js';
import { ago, plural } from './format.js';
import { hubDialog, modelTarget } from './hub.js';
import { downloadAssignedTo, downloadFailure, downloadJobs, isActiveDownload, isDownloadProgress, startHubDownload, watchDownloads } from './hub-downloads.js';
import { importDownloadResult } from './import-dialog.js';
import { fileName, hubPick, isDecoder, looksLikeRef, MAIN_SLOTS, needUnits, onDisk, refParts, sourceLabel } from './model-files.js';
import { createModelImport, unitKey, unitOrder } from './model-import.js';
import { lastPlace, loadBackends, loadModels } from './store.js';

const VAE_FORMATS = ['', 'auto', 'flux', 'sd3', 'flux2', 'wan'];
const SAMPLERS = ['euler', 'euler_a', 'heun', 'dpm2', 'dpm++2s_a', 'dpm++2m', 'dpm++2mv2', 'ipndm', 'ipndm_v', 'lcm',
  'ddim_trailing', 'tcd', 'res_multistep', 'res_2s', 'er_sde'];
const SCHEDULERS = ['discrete', 'karras', 'exponential', 'ays', 'gits', 'sgm_uniform', 'simple', 'smoothstep',
  'kl_optimal', 'lcm', 'bong_tangent', 'flux', 'beta'];
const ASPECTS = [[1, 1], [4, 3], [3, 4], [16, 9], [9, 16]];
const CAPS = { t2i: 'text to image', edit: 'editing', multi_ref: 'several references', rgba: 'transparency', lora: 'LoRA' };
const WORDS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'];
const bytes = (n) => (n == null ? '' : n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB`
  : n >= 1e6 ? `${Math.round(n / 1e6)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`);
const enter = (e) => { if (e.key === 'Enter' && e.target.tagName === 'INPUT') e.target.blur(); };
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const pct = (score) => `${Math.round(score * 100)}%`;
const article = (word) => (/^[aeiou]/i.test(word) ? 'an' : 'a');
const hasFiles = (e) => [...(e.dataTransfer?.types ?? [])].includes('Files');
const jobPct = (job) => (job.state === 'queued' ? 'queued' : `↓ ${Math.floor((100 * job.done_bytes) / (job.total_bytes || 1))}%`);

/** A slot as the page names it: {kicker, short, heading}. c: a component or a family slot. */
function slotName(c, familyName = null) {
  const slot = c.slot ?? c.id;
  const what = c.what ?? slot;
  if (MAIN_SLOTS.includes(slot)) return { kicker: cap(what), short: familyName ?? cap(what), heading: cap(what) };
  if (isDecoder(slot)) {
    const tiny = /tiny/i.test(what);
    return { kicker: 'Decoder', short: tiny ? 'TAE' : 'VAE', heading: tiny ? 'Tiny autoencoder' : 'VAE' };
  }
  const m = /^(.*\S)\s+text encoder$/i.exec(what);
  if (m) return { kicker: 'Text encoder', short: m[1], heading: `Text encoder · ${m[1]}` };
  if (/text encoder/i.test(what)) {
    const short = (c.label ?? '').replace(/\s*text encoder\s*$/i, '').trim() || 'LLM';
    return { kicker: 'Text encoder', short, heading: `Text encoder · ${short}` };
  }
  return { kicker: cap(what), short: cap(what), heading: cap(what) };
}

const same = (a, b) => (a ?? null) === (b ?? null)
  || (typeof a === 'number' && typeof b === 'number' && Math.abs(a - b) < 1e-9)
  || (a != null && b != null && JSON.stringify(a) === JSON.stringify(b));

function stateChip(item) {
  if (item.ready) return h('span.state.done', 'READY');
  if (item.problems.length) return h('span.state.fail', { title: item.problems.join('\n') }, 'CAN\'T LOAD');
  return h('span.state.wait', `NEEDS ${item.missing.join(' · ').toUpperCase()}`);
}

/** Families for a picker, grouped (optgroups), the current one included even if hidden. */
function familyOptions(families, current) {
  const groups = new Map();
  for (const f of families) {
    if (f.hidden && f.id !== current) continue;
    const key = f.group ?? 'Other';
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(f);
  }
  return [...groups].sort(([a], [b]) => a.localeCompare(b)).map(([group, list]) => h('optgroup', { label: group },
    list.map((f) => h('option', { value: f.id, selected: f.id === current }, f.name))));
}

// --- the library -----------------------------------------------------------------------------

export function modelsScreen({ navigate }) {
  let lib = null;
  let error = null;
  let query = '';
  let gone = false;

  const status = statusLine();
  const meta = h('span.topbar-meta');
  const search = h('input.search-input', {
    type: 'search', placeholder: 'Search names, families, files', 'aria-label': 'Search models',
    oninput: () => { query = search.value.trim().toLowerCase(); render(); },
    onkeydown: (e) => { if (e.key === 'Escape') { search.value = ''; query = ''; render(); search.blur(); } },
  });
  const openImport = () => importWizard(lib, navigate, refresh);
  const add = h('button.btn.btn-primary.blueprint.engine-go', { type: 'button', onclick: openImport },
    corners(), icon('plus', 14), h('span.only-wide', 'Import a model'));
  const header = h('header.topbar.sub',
    iconButton('back', 'Back', () => navigate(lastPlace())),
    h('div.topbar-heading', h('span.topbar-title', 'Models'), meta),
    h('span.spacer'),
    h('label.search.lib-search', icon('search', 15), search),
    h('div.only-wide', status.el),
    add);
  const body = h('div.lib-body');
  const scroller = h('div.gallery-scroll.lib-scroll', body);
  const strip = connectionStrip();
  const el = h('div.screen.loras.models', header, strip.el, scroller);

  async function refresh() {
    try {
      lib = await loadModels();
      if (!lib) throw new Error('the model library could not be loaded');
      error = null;
    } catch (err) {
      error = err.message;
    }
    if (!gone) render();
  }

  const searched = (item) => !query || [item.name, item.family_name, item.group, item.main_file, ...item.tags]
    .filter(Boolean).join(' ').toLowerCase().includes(query);

  function render() {
    clear(body);
    if (!lib) {
      body.append(h('div.notice', error ?? 'Reading the model cards…'));
      return;
    }
    const ready = lib.items.filter((i) => i.ready).length;
    meta.textContent = [plural(lib.items.length, 'model'), ready !== lib.items.length && `${ready} ready`,
      plural(lib.components.length, 'file')].filter(Boolean).join(' · ');
    if (!lib.items.length) {
      body.append(h('div.notice.lib-empty',
        h('span.eyebrow.accent', 'No models yet'),
        h('span', 'Import a model file from this machine or Hugging Face: its family is detected, and the card lists the files it still needs.'),
        h('div.lib-empty-actions', h('button.btn-line', { type: 'button', onclick: openImport }, icon('plus', 15), 'Import a model'))));
      return;
    }
    const list = lib.items.filter(searched);
    append(body, [h('div.model-tiles', list.map(tile)),
      !list.length && h('div.notice', `Nothing matches “${query}”.`),
      componentsTable()]);
  }

  function tile(item) {
    let img;
    if (item.cover) {
      img = h('img.tile-pic', { alt: item.name, loading: 'lazy', decoding: 'async' });
      setImageUrl(img, item.cover.url);
    } else {
      img = h('span.tile-desc', item.family_name ?? 'no family yet');
    }
    const engines = item.engines.map((u) => `${u.running ? '●' : '○'} ${u.engine}${u.role === 'edit' ? ' (edits)' : ''}`).join('  ');
    const line = [item.family_name, bytes(item.size_bytes), item.uses ? plural(item.uses, 'image') : 'unused',
      item.last_used_at && ago(item.last_used_at)].filter(Boolean).join(' · ');
    return h('a.tile.result.lib-tile.model-tile', { href: `#/models/${item.id}`, 'aria-label': item.name },
      h('div.tile-img', { style: { aspectRatio: item.cover?.width ? `${item.cover.width} / ${item.cover.height}` : '4 / 3' } }, img),
      h('div.tile-foot.lib-foot',
        h('div.tile-foot-text',
          h('span.tile-title', item.pinned ? [icon('pin', 12), ' ', item.name] : item.name),
          h('span.mono-meta', line),
          h('span.model-tile-state', stateChip(item), engines && h('span.mono-meta', engines)))));
  }

  function componentsTable() {
    if (!lib.components.length) return null;
    const names = new Map(lib.items.map((i) => [i.id, i.name]));
    const rows = lib.components.map((c) => h('div.model-file-row',
      h('span.mono-meta.strong.wrap', { title: c.path }, fileName(c.path)),
      h('span.mono-meta', c.slots.join(', ')),
      h('span.mono-meta', c.exists ? bytes(c.size_bytes) : 'missing'),
      h('span.mono-meta.wrap', c.cards.map((id) => names.get(id) ?? id).join(', '))));
    return h('section.model-files',
      h('div.lib-usage-head', h('span.search-count', 'Files on disk'),
        h('span.mono-meta', 'each component file, and the cards that use it · a card can reuse any of them')),
      h('div.model-file-row.lib-head', h('span.eyebrow', 'File'), h('span.eyebrow', 'Slot'), h('span.eyebrow', 'Size'), h('span.eyebrow', 'Used by')),
      rows);
  }

  refresh();
  return {
    el,
    destroy() {
      gone = true;
      status.destroy();
      strip.destroy();
    },
  };
}

// --- importing: source, family, files ----------------------------------------------------------

/** Make a card in three steps: where the model is, which family it is, what else it needs. */
function importWizard(lib, navigate, refresh) {
  let box;
  const workflow = createModelImport(lib, {
    loadLibrary: loadModels,
    onChange: () => {
      if (state.phase === 'done') openCard();
      else render();
    },
    onError: (error, { fatal = false } = {}) => {
      toast(error.message, { error: true });
      if (fatal) close();
    },
    onSaved: refresh,
  });
  const state = workflow.state;
  const { isGap, disk, hubInfo, firstChoice, choose } = workflow;
  const famInfo = (id) => state.families.find((family) => family.id === id);
  const famName = () => famInfo(state.family)?.name ?? state.familyDetails?.name ?? state.family;
  const busy = () => state.phase !== 'editing';

  const layer = modal(() => {
    box = h('div.dialog.blueprint.mi', { role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Import a model' });
    render();
    return box;
  }, { onDismiss: workflow.dispose });

  function close() {
    workflow.dispose();
    layer.close();
  }

  function openCard(failure = null) {
    const { card, queuedCount } = state;
    close();
    navigate(`#/models/${card.id}`);
    if (failure) {
      const { slot, ref } = failure.choice;
      hubDialog(modelTarget(card, slot), { ref, onChange: refresh });
    } else if (state.phase === 'done') {
      toast(queuedCount ? `Made ${card.name} · downloading ${plural(queuedCount, 'file')}` : `Made ${card.name}`);
    }
  }

  function render() {
    keepFocus(box, () => {
      clear(box).append(...corners());
      if (state.card) {
        append(box, downloadResult());
        return;
      }
      const body = state.step === 1 ? sourceStep() : state.step === 2 ? familyStep() : filesStep();
      append(box, [steps(), h('div.mi-main', body), foot()]);
    });
    if (state.phase === 'retry') box.querySelector('.mi-go').focus();
  }

  function downloadResult() {
    const failures = state.failedDownloads;
    const slotTitle = (slot) => slotName(state.units.flat().find((component) => component.slot === slot) ?? { slot }).heading;
    return importDownloadResult({
      name: state.card.name,
      queuing: state.phase === 'queuing',
      failures: failures.map(({ choice, message }) => ({ name: slotTitle(choice.slot), message })),
      openLabel: 'Open model card', onOpen: () => openCard(), onRetry: workflow.retry,
      alternative: { label: 'Choose a file on Hugging Face', onClick: () => openCard(failures[0]) },
    });
  }

  // --- the step bar ------------------------------------------------------------------------

  function steps() {
    const guess = state.detection?.guesses.find((g) => g.family === state.family);
    const found = state.units.filter((u) => !isGap(u) && state.choices[unitKey(u)].kind !== 'none').length;
    const cells = [
      { word: 'Source', ask: 'Where is the model?', done: state.source?.name ?? 'No file yet', mono: !!state.source },
      { word: 'Family', ask: 'Which model is it?', done: state.family ? `${famName()}${guess ? ` · ${pct(guess.score)}` : ''}` : '' },
      { word: 'Files', ask: state.step === 3 ? `${found} of ${state.units.length} found` : 'What else it needs' },
    ];
    return h('div.mi-steps', cells.map((c, i) => {
      const n = i + 1;
      const now = state.step === n;
      const past = state.step > n;
      return h(past ? 'button.mi-step.done' : 'div.mi-step', {
        class: now ? 'now' : '', type: past ? 'button' : null, 'aria-current': now ? 'step' : null,
        title: past ? `Back to ${c.word.toLowerCase()}` : null,
        disabled: past && busy(), onclick: past ? () => workflow.back(n) : null,
      },
      h('span.mi-step-n', `0${n}${past ? ' ✓' : ''} ${c.word.toUpperCase()}`),
      h(past && c.mono ? 'span.mi-step-v.mono' : 'span.mi-step-v', past ? c.done : c.ask));
    }));
  }

  function foot() {
    const cancel = h('button.btn.btn-ghost.mi-btn', { type: 'button', onclick: close }, 'Cancel');
    const back = (n) => h('button.btn.btn-ghost.mi-btn', { type: 'button', disabled: busy(), onclick: () => workflow.back(n) }, 'Back');
    const primary = (label, onclick, disabled = false) => h('button.btn.btn-primary.blueprint.mi-btn.mi-go', {
      type: 'button', disabled: disabled || busy(), onclick,
    }, corners(), label);
    if (state.step === 1) {
      return h('div.mi-foot',
        h('span.mi-foot-text', 'Or ', h('button.link-btn', { type: 'button', disabled: busy(), onclick: workflow.fromFamily }, 'start from a family'), ' and add files later.'),
        h('span.spacer'), cancel,
        primary(busy() ? 'Reading…' : 'Next: family', workflow.detect, !state.sourceText.trim()));
    }
    if (state.step === 2) {
      return h('div.mi-foot', back(1), h('span.spacer'), cancel,
        primary(busy() ? 'Reading…' : 'Next: files', workflow.goFiles, !state.family));
    }
    const s = summary();
    const name = h('input.seed-input.text', {
      value: state.name, placeholder: famName(), 'aria-label': 'Name', spellcheck: false, dataset: { key: 'mi-name' },
      readOnly: busy(), oninput: () => workflow.setName(name.value),
      onkeydown: (e) => { if (e.key === 'Enter') { e.preventDefault(); workflow.save(); } },
    });
    return h('div.mi-foot',
      back(2),
      h('label.mi-name', h('span.eyebrow', 'Name'), h('span.seed-field', name)),
      h('span.mi-foot-text.mi-status', { class: s.ready ? 'ok' : '' }, s.text),
      primary(state.phase === 'saving' ? 'Saving the card…' : s.button, workflow.save));
  }

  // --- 01 source (2c) ------------------------------------------------------------------------

  function sourceStep() {
    const picker = h('input', {
      type: 'file', accept: '.gguf,.safetensors,.sft,.ckpt', hidden: true, disabled: busy(),
      onchange: () => { if (picker.files[0]) dropped(picker.files[0]); },
    });
    const zone = h('div.mi-drop', {
      tabindex: '0', role: 'button', 'aria-label': 'Drop a model file here, or choose one',
      class: busy() ? 'busy' : '', 'aria-disabled': String(busy()),
      ondragenter: (e) => { if (hasFiles(e)) { e.preventDefault(); zone.classList.add('over'); } },
      ondragover: (e) => { if (hasFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } },
      ondragleave: (e) => { if (!zone.contains(e.relatedTarget)) zone.classList.remove('over'); },
      ondrop: (e) => {
        e.preventDefault();
        zone.classList.remove('over');
        const file = e.dataTransfer.files[0];
        if (file) dropped(file);
      },
      onclick: () => picker.click(),
      onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); picker.click(); } },
    },
    icon('upload', 28),
    h('span.mi-drop-title', 'Drop a .gguf or .safetensors'),
    h('span.mi-drop-sub', 'Its family is read from the weights and the name.'));
    const path = h('input.seed-input.path-input', {
      type: 'text', value: state.sourceText, spellcheck: false, placeholder: 'or paste a path — D:\\models\\…', 'aria-label': 'A model file on this machine',
      dataset: { key: 'mi-path' }, readOnly: busy(),
      oninput: () => { workflow.setSourceText(path.value); syncNext(); },
      onkeydown: (e) => { if (e.key === 'Enter') { e.preventDefault(); workflow.detect(); } },
    });
    const found = state.pathMatches.length > 1 && h('div.mi-found', { role: 'radiogroup', 'aria-label': 'Which file' },
      state.pathMatches.map((p) => h('button.mi-found-row', {
        type: 'button', role: 'radio', 'aria-checked': String(state.sourceText === p), class: state.sourceText === p ? 'on' : '',
        disabled: busy(), onclick: () => workflow.pickPath(p),
      }, h('span.mi-radio'), h('span.mono-meta.wrap', p))));
    return h('div.mi-source',
      h('div.mi-source-here',
        h('span.mi-kicker', 'On this machine'),
        zone,
        state.sourceNote && h('span.mi-note', { class: state.sourceNote.warn ? 'warn' : '', title: state.sourceNote.title ?? null }, state.sourceNote.text),
        found,
        h('div.mi-path', h('label.seed-field', icon('folder', 13), path),
          h('button.btn.btn-secondary.mi-btn', { type: 'button', disabled: busy(), onclick: () => picker.click() }, 'Browse…'), picker)),
      h('div.mi-source-hub',
        h('span.mi-kicker', 'Not downloaded yet'),
        h('span.mi-copy', 'Find it on Hugging Face. The file downloads into the new card, and the family comes from the repo.'),
        h('button.btn.btn-secondary.mi-btn.mi-hub-btn', { type: 'button', disabled: busy(), onclick: searchHub }, icon('search', 14), 'Search Hugging Face'),
        h('span.spacer'),
        h('span.mi-small', 'Opens the same browser as the Engines screen.')));
  }

  /** The Next button follows the path field without rebuilding it while typing. */
  function syncNext() {
    const go = box.querySelector('.mi-go');
    if (go) go.disabled = !state.sourceText.trim() || busy();
  }

  async function dropped(file) {
    if (await workflow.locate(file)) box.querySelector('[data-key="mi-path"]')?.focus();
  }

  function searchHub() {
    hubDialog({ name: 'new-model', label: 'New model', type: 'sdcpp' }, { onPick: workflow.pickHub });
  }

  // --- 02 family (1g) ------------------------------------------------------------------------

  function familyStep() {
    const guesses = (state.detection?.guesses ?? []).slice(0, 4);
    const rows = guesses.map((g, i) => {
      const on = state.family === g.family;
      const group = famInfo(g.family)?.group;
      return h('button.mi-guess', {
        type: 'button', role: 'radio', 'aria-checked': String(on), class: [on && 'on', i === 0 && 'best'].filter(Boolean).join(' '),
        disabled: busy(), onclick: () => workflow.setFamily(g.family),
      },
      h('span.mi-radio'),
      h('span.mi-guess-text',
        h('span.mi-guess-name', h('b', g.name), group && h('span', group)),
        h('span.mi-guess-why', g.reasons.join(' · ') || 'Nothing points elsewhere')),
      h('span.mi-conf', h('b', pct(g.score)), h('span.mi-bar', h('i', { style: { width: pct(g.score) } }))));
    });
    const pick = h('select.seed-input', {
      'aria-label': 'Family', dataset: { key: 'mi-family' }, disabled: busy(),
      onchange: () => workflow.setFamily(pick.value),
    }, h('option', { value: '' }, 'Pick a family…'), familyOptions(state.families, state.family));
    return h('div.mi-family',
      guesses.length
        ? h('div.mi-guesses', { role: 'radiogroup', 'aria-label': 'Family' }, rows)
        : h('span.mi-copy', state.source ? 'Nothing about it says which family it is: pick one.'
          : 'Pick its family: it says which files the card needs, and how to drive it.'),
      guesses.length > 0 && !state.showAllFamilies && h('button.link-btn.mi-more', { type: 'button', disabled: busy(), onclick: workflow.browseFamilies },
        'None of these — browse all families'),
      state.showAllFamilies && h('label.seed-field.mi-all', pick));
  }

  function options(u) {
    const slot = unitKey(u);
    const out = [];
    if (slot === state.mainSlot && state.source) {
      const c = firstChoice(u);
      const info = hubInfo(c);
      out.push({ choice: c, title: state.source.kind === 'path' ? `This file · ${state.source.name}` : `Download ${state.source.name}`,
        sub: state.source.kind === 'path' ? state.source.path : refParts(state.source.ref).repo, size: state.source.size_bytes ?? info?.size_bytes });
    }
    const norm = (p) => p.replace(/\\/g, '/').toLowerCase();
    const listed = new Set();
    for (const f of disk(u)) {
      listed.add(norm(f.path));
      out.push({ choice: { kind: 'file', slot: f.slot, path: f.path }, title: `Reuse ${fileName(f.path)}`,
        sub: `On disk · ${f.names.join(', ')} ${f.names.length > 1 ? 'use' : 'uses'} it`, size: f.size_bytes, path: f.path });
    }
    for (const c of u) {
      for (const ref of c.sources.slice(0, 3)) {
        const info = state.hubPicks.get(ref);
        if (info?.local && listed.has(norm(info.local))) continue; // a card already uses that copy
        if (info?.local) {
          out.push({ choice: { kind: 'file', slot: c.slot, path: info.local }, title: `Use ${info.name}`,
            sub: 'On disk · in the Hugging Face cache', size: info.size_bytes, path: info.local });
        } else {
          out.push({ choice: { kind: 'hub', slot: c.slot, ref, pick: info || null },
            title: `Download ${info?.name ?? sourceLabel(ref)}${u.length > 1 ? ` · ${slotName(c).short}` : ''}`,
            sub: refParts(ref).repo, size: info?.size_bytes, asking: info === null });
        }
      }
    }
    return out;
  }

  const sameChoice = (a, b) => a.kind === b.kind && a.slot === b.slot && (a.path ?? a.ref ?? null) === (b.path ?? b.ref ?? null);

  async function choosePath(u) {
    const value = (await dialog({
      title: `${cap(u[0].what)} file`, body: 'A path on this machine.',
      input: { placeholder: 'D:\\models\\…' }, confirm: 'Use it',
    }))?.trim();
    if (value) choose(u, { kind: 'file', slot: unitKey(u), path: value });
  }

  function filesStep() {
    const total = state.units.length;
    const gaps = state.units.filter(isGap).length;
    const later = state.units.filter((u) => !isGap(u) && state.choices[unitKey(u)].kind === 'none').length;
    const matched = total - gaps - later;
    const word = (n) => WORDS[n] ?? String(n);
    const lede = [`${famName()} loads ${word(total)} ${total === 1 ? 'file' : 'files'}.`,
      matched && gaps ? ` ${matched === 1 ? 'One was' : `${cap(word(matched))} were`} matched to files you already have; pick ${gaps === 1 ? 'the last one' : `the other ${word(gaps)}`}.`
        : gaps ? ` Pick ${gaps === 1 ? 'it' : 'each'} below.`
          : later ? ` ${cap(word(matched))} ${matched === 1 ? 'is' : 'are'} set; ${later === 1 ? 'one waits' : `${word(later)} wait`} for the card.`
            : ' Each is matched: check them, or make the card.'].join('');
    const u = state.units.find((x) => unitKey(x) === state.selectedUnit) ?? state.units[0];
    return h('div.mi-files',
      h('span.mi-copy.muted', lede),
      pipeline(),
      u && choiceList(u));
  }

  function choiceList(u) {
    const current = state.choices[unitKey(u)];
    const c = u.find((x) => x.slot === current.slot) ?? u[0];
    const opts = options(u);
    const rows = opts.map((o, i) => {
      const on = sameChoice(o.choice, current);
      return h('button.mi-choice', {
        type: 'button', role: 'radio', 'aria-checked': String(on), class: on ? 'on' : '',
        disabled: busy(), onclick: () => choose(u, o.choice),
      },
      h('span.mi-radio'),
      h('span.mi-choice-text', h('b', { title: o.path ?? null }, o.title), h('span', o.sub)),
      h('span.mi-choice-size', o.asking ? '…' : bytes(o.size)),
      i === 0 && unitKey(u) !== state.mainSlot && o.choice.kind === 'file' ? h('span.tag.tag-accent.mi-best', 'BEST') : h('span'));
    });
    const none = { kind: 'none', slot: unitKey(u) };
    const isNone = current.kind === 'none';
    return h('div.mi-choices',
      h('div.mi-choices-head', h('b', u.length > 1 ? u.map((x) => slotName(x).heading).join(' or ') : cap(c.what)),
        h('span.mono-meta', u.map((x) => x.flag).join(' · '))),
      h('div.mi-choice-list', { role: 'radiogroup', 'aria-label': cap(c.what) }, rows,
        h('button.mi-choice.quiet', { type: 'button', disabled: busy(), onclick: () => choosePath(u) },
          h('span.mi-radio.square'), h('span.mi-choice-text', h('b', 'Another file on this machine…'), h('span', 'A path')), h('span'), h('span'))),
      unitKey(u) !== state.mainSlot || !state.source
        ? h('button.link-btn.mi-later', { type: 'button', disabled: busy(), class: isNone ? 'on' : '', 'aria-pressed': String(isNone), onclick: () => choose(u, none) },
          isNone ? 'Left empty: pick it later from the card.' : 'Or leave it empty and pick later from the card.')
        : null);
  }

  /** The family drawn as its pipeline: prompt → encoders → model → decoder → image. */
  function pipeline() {
    const enc = state.units.filter((u) => unitOrder(u) === 0);
    const main = state.units.find((u) => unitOrder(u) === 1);
    const dec = state.units.filter((u) => unitOrder(u) === 2);
    const W = { prompt: 64, enc: 140, main: 164, dec: 110, img: 86 };
    const GAP = 32;
    const stack = (n, bh) => n * bh + Math.max(0, n - 1) * (n > 2 ? 20 : 40);
    const H = Math.max(230, stack(enc.length, 70) + 40, stack(dec.length, 70) + 40);
    const cy = H / 2;
    let x = 0;
    const col = (w) => { const at = x; x += w + GAP; return at; };
    const xPrompt = col(W.prompt);
    const xEnc = enc.length ? col(W.enc) : null;
    const xMain = col(W.main);
    const xDec = dec.length ? col(W.dec) : null;
    const xImg = col(W.img);
    const width = xImg + W.img;
    const tops = (n, bh) => { const start = (H - stack(n, bh)) / 2; const step = bh + (n > 2 ? 20 : 40); return Array.from({ length: n }, (_, i) => start + i * step); };
    const paths = [];
    const line = (d, gap) => paths.push(`<path d="${d}" stroke="var(${gap ? '--color-accent' : '--color-accent-700'})"${gap ? ' stroke-dasharray="4 4"' : ''}/>`);
    const blocks = [];
    const encTops = tops(enc.length, 70);
    const mainGap = main && isGap(main);
    enc.forEach((u, i) => {
      const y = encTops[i] + 35;
      const gap = isGap(u) || state.choices[unitKey(u)].kind === 'none';
      line(`M${W.prompt} ${cy} H${xPrompt + W.prompt + GAP / 2} V${y} H${xEnc}`, gap);
      line(`M${xEnc + W.enc} ${y} H${xEnc + W.enc + GAP / 2} V${cy} H${xMain}`, gap);
      blocks.push(block(u, xEnc, encTops[i], W.enc, 70));
    });
    if (!enc.length) line(`M${W.prompt} ${cy} H${xMain}`, false);
    if (main) blocks.push(block(main, xMain, cy - 50, W.main, 100, true));
    const decTops = tops(dec.length, 70);
    dec.forEach((u, i) => {
      const y = decTops[i] + 35;
      const gap = isGap(u) || state.choices[unitKey(u)].kind === 'none';
      line(`M${xMain + W.main} ${cy} H${xMain + W.main + GAP / 2} V${y} H${xDec}`, gap || mainGap);
      line(`M${xDec + W.dec} ${y} H${xDec + W.dec + GAP / 2} V${cy} H${xImg}`, gap);
      blocks.push(block(u, xDec, decTops[i], W.dec, 70));
    });
    if (!dec.length) line(`M${xMain + W.main} ${cy} H${xImg}`, mainGap);
    const svg = h('span.mi-pipe-lines');
    svg.innerHTML = `<svg width="${width}" height="${H}" fill="none" stroke-width="1.5" aria-hidden="true">${paths.join('')}</svg>`;
    const fw = state.familyDetails.defaults?.width;
    const fh = state.familyDetails.defaults?.height;
    const size = fw && fh ? (fw === fh ? `${fw}²` : `${fw}×${fh}`) : '';
    return h('div.mi-pipe.blueprint', corners(),
      h('div.mi-pipe-scroll',
        h('div.mi-pipe-canvas', { style: { width: `${width}px`, height: `${H}px` } },
          svg,
          h('div.mi-node.mi-io', { style: { left: `${xPrompt}px`, top: `${cy - 25}px`, width: `${W.prompt}px`, height: '50px' } }, 'Prompt'),
          blocks,
          h('div.mi-node.mi-io.mi-image', { style: { left: `${xImg}px`, top: `${cy - 35}px`, width: `${W.img}px`, height: '70px' } },
            h('b', 'Image'), size && h('span', size)))));
  }

  function block(u, left, top, width, height, isMain = false) {
    const k = unitKey(u);
    const ch = state.choices[k];
    const c = u.find((x) => x.slot === ch.slot) ?? u[0];
    const nm = slotName(c, famName());
    const gap = isGap(u);
    let kicker;
    let sub;
    let cls = '';
    if (gap) {
      kicker = 'Pick one';
      const n = options(u).length;
      sub = `${n} option${n === 1 ? '' : 's'} below`;
      cls = 'gap';
    } else if (ch.kind === 'none') {
      kicker = 'Later';
      sub = 'Not set';
      cls = 'later';
    } else if (ch.mine) {
      const info = hubInfo(ch);
      kicker = ch.kind === 'hub' ? '↓ Downloads' : '✓ This file';
      sub = [state.source.name.match(/(Q\d[\w_]*|BF16|F16|FP8|FP16|fp8\w*|bf16)/i)?.[0], bytes(state.source.size_bytes ?? info?.size_bytes)].filter(Boolean).join(' · ') || state.source.name;
    } else if (ch.kind === 'hub') {
      const info = hubInfo(ch);
      kicker = '↓ Download';
      sub = info?.size_bytes ? bytes(info.size_bytes) : refParts(ch.ref).repo.split('/')[0];
    } else {
      const f = disk(u).find((x) => x.path === ch.path);
      kicker = f ? '✓ Reused' : '✓ On disk';
      sub = f ? `from ${f.names[0]}` : fileName(ch.path);
    }
    return h('button.mi-node.mi-block', {
      type: 'button', class: [cls, isMain && 'main', state.selectedUnit === k && 'sel'].filter(Boolean).join(' '),
      style: { left: `${left}px`, top: `${top}px`, width: `${width}px`, height: `${height}px` },
      'aria-pressed': String(state.selectedUnit === k), title: `${nm.heading} · ${c.flag}`,
      disabled: busy(), onclick: () => workflow.selectUnit(u),
    },
    h('span.mi-node-kicker', kicker),
    h('b', isMain ? famName() : nm.short),
    h('span.mi-node-sub', sub));
  }

  function summary() {
    const chosen = state.units.map((u) => state.choices[unitKey(u)]);
    const downloads = chosen.filter((c) => c.kind === 'hub');
    const empty = state.units.filter((u) => state.choices[unitKey(u)].kind === 'none');
    const sized = downloads.map((c) => (c.mine ? state.source.size_bytes ?? hubInfo(c)?.size_bytes : hubInfo(c)?.size_bytes));
    const known = sized.every((n) => n != null);
    const total = sized.reduce((n, s) => n + (s ?? 0), 0);
    const parts = [];
    if (empty.length) parts.push(`Still needs ${empty.map((u) => slotName(u[0]).short).join(', ')}: pick ${empty.length === 1 ? 'it' : 'them'} later`);
    if (downloads.length) parts.push(`${known ? bytes(total) : plural(downloads.length, 'file')} to download once it's made`);
    return {
      ready: !empty.length && !downloads.length,
      text: parts.length ? parts.join(' · ') : 'Ready to run · nothing to download',
      button: downloads.length ? (known ? `Make it · get ${bytes(total)}` : `Make it · download ${downloads.length}`) : 'Make the card',
    };
  }

}

// --- one card (2a) -----------------------------------------------------------------------------

export function modelScreen({ id, navigate }) {
  const destination = `model:${id}.`;
  const editor = createCardEditor();
  let d = null;
  let fam = null; // its family in full: slots, groups, defaults
  let lib = null;
  let error = null;
  let gone = false;
  let downloads = downloadJobs().filter((job) => downloadAssignedTo(job, destination));
  let loadVersion = 0;
  const { bindDraft, redraw } = bindCardDrafts(editor, {
    isActive: () => !gone, write: (body) => api.updateModel(id, body), finishSave,
  });
  const opened = new Set(); // folded sections that are open
  let editing = null; // the preset cell being typed in: {name, key}
  const hubs = new Map(); // `${slot}|${ref}` -> what the ref downloads into this card (null: asking)

  const status = statusLine();
  const meta = h('span.topbar-meta');
  const header = h('header.topbar.sub',
    iconButton('back', 'Models', () => navigate('#/models')),
    h('div.topbar-heading', h('span.topbar-title', 'Models'), meta),
    h('span.spacer'),
    h('div.only-wide', status.el));
  const main = h('main.links-main.lora-main.mc-main', { onscroll: () => track() });
  const strip = connectionStrip();
  const el = h('div.screen.lora.model', header, strip.el, main);

  async function load() {
    const version = ++loadVersion;
    try {
      const [, library] = await Promise.all([editor.run(() => api.model(id)), loadModels()]);
      if (gone || version !== loadVersion) return;
      d = editor.card;
      lib = library;
      await loadFamily();
      if (gone || version !== loadVersion) return;
      error = null;
    } catch (err) {
      if (gone || version !== loadVersion) return;
      error = err.message;
    }
    render();
  }

  async function loadFamily() {
    const familyId = d?.family;
    if (!familyId) {
      fam = null;
      return;
    }
    if (fam?.id === familyId) return;
    const family = await api.modelFamily(familyId).catch(() => null);
    if (editor.card?.family === familyId) fam = family;
  }

  function updateDownloads(changes) {
    const mine = changes.filter(({ job, previous }) =>
      downloadAssignedTo(job ?? previous, destination));
    if (!mine.length) return;
    downloads = downloadJobs().filter((job) => downloadAssignedTo(job, destination));
    if (mine.some(({ job, previous }) => job?.state === 'succeeded' || (!job && isActiveDownload(previous)))) {
      void load();
    } else if (d) {
      if (mine.every(isDownloadProgress)) paintJobs();
      else render();
    }
  }

  const assignedTo = (job, slots) => slots.some((slot) => job.assign.includes(destination + slot));
  const jobFor = (slots) => downloads.find((job) => isActiveDownload(job) && assignedTo(job, slots));

  /** Progress only, so a field being typed in isn't rebuilt every two seconds. */
  function paintJobs() {
    for (const node of main.querySelectorAll('[data-job]')) {
      const job = jobFor(node.dataset.job.split(','));
      if (job) node.textContent = node.classList.contains('long') ? `Downloading · ${jobPct(job).replace('↓ ', '')}` : jobPct(job);
    }
  }

  async function finishSave(request, { word = null, retry = null } = {}) {
    try {
      await request;
      if (!gone) {
        d = editor.card;
        if (word) toast(word);
      }
      const [library] = await Promise.all([loadModels(), gone ? null : loadFamily()]);
      lib = library;
      loadBackends();
    } catch (err) {
      if (!gone) {
        const action = retry?.available() ? { label: 'Retry', onclick: retry.run } : null;
        toast(err.message, { error: true, action });
      }
    }
    if (!gone) {
      d = editor.card;
      render();
    }
  }
  const save = (call, word = null) => finishSave(editor.run(call), { word });
  const patch = (body, word = null) => save((card) => api.updateModel(id, typeof body === 'function' ? body(card) : body), word);
  const setDefaults = (values, word = null) => patch({ defaults: values }, word);

  function render() {
    redraw(() => keepFocus(main, () => {
      clear(main);
      if (!d) {
        main.append(h('div.notice', error ?? 'Loading…'),
          error && h('div', h('a.btn-line', { href: '#/models' }, icon('back', 15), 'The library')));
        return;
      }
      meta.textContent = d.main_file ?? 'no model file yet';
      append(main, [hero(), h('div.mc-body', rail(), h('div.mc-sections',
        filesSection(), samplingSection(), presetsSection(), moreSection()))]);
    }));
    track();
  }

  // --- readiness -------------------------------------------------------------------------

  function units() {
    // A slot the card is missing though its recipe calls it optional: an edit model's vision
    // projector, which a GGUF text encoder needs.
    const comps = d.components.map((c) => (d.missing.includes(c.slot) ? { ...c, required: true } : c));
    return needUnits(comps, fam?.required_any ?? [], d.components.find((c) => MAIN_SLOTS.includes(c.slot))?.slot);
  }
  const filled = (u) => u.some((c) => c.path && !c.problem);
  const reuseFor = (u) => onDisk(lib, u.map((c) => c.slot), { family: d.family });

  /** What a Hub source downloads into a slot here, asked once. */
  function hubFor(slot, ref) {
    const key = `${slot}|${ref}`;
    if (!hubs.has(key)) {
      hubs.set(key, null);
      hubPick(ref, { model: id, slot }).then((v) => hubs.set(key, v ?? false), () => hubs.set(key, false))
        .finally(() => { if (!gone) render(); });
    }
    return hubs.get(key);
  }

  async function download(slot, ref) {
    try {
      const pick = hubFor(slot, ref) || await hubPick(ref, { model: id, slot });
      if (!pick) throw new Error('nothing in it fits');
      if (pick.local) {
        patch({ components: { [slot]: pick.local } }, 'Set from the Hugging Face cache');
        return;
      }
      await startHubDownload({ repo: pick.repo, revision: pick.sha ?? undefined, variant: pick.variant, model: id, key: slot });
      toast(`Downloading ${pick.name}`);
    } catch {
      hub(slot, ref);
    }
  }

  function hero() {
    const famPick = bindDraft(h('select.mc-family', {
      'aria-label': 'Family', title: 'Its family: the sd-server recipe it runs with', dataset: { key: 'family' },
    }, h('option', { value: '' }, 'No family yet'), familyOptions(lib?.families ?? [], d.family)),
    d.family, (value) => ({ family: value || null }), { event: 'change', word: 'Family changed' });
    const caps = [d.group && `${d.group} family`, ...d.capabilities.map((c) => CAPS[c] ?? c)].filter(Boolean).join(' · ');
    const best = d.detected[0];
    const other = best && best.family !== d.family && best.score >= 0.5;
    const name = bindDraft(h('input.mc-name', {
      'aria-label': 'Name', spellcheck: false, dataset: { key: 'name' }, onkeydown: enter,
    }), d.name, (value) => value.trim() ? { name: value } : null);
    const engines = d.engines.map((u) => [h('b', u.engine), u.role === 'edit' ? ' for edits' : '',
      ` (${u.loaded ? 'loaded' : u.running ? 'running' : 'stopped'})`,
      u.needs_restart ? h('span.accent', ' · restart to load the changes') : null]);
    const facts = [
      d.size_bytes ? `${bytes(d.size_bytes)} on disk` : 'nothing on disk yet',
      engines.length ? ['set on ', engines.flatMap((e, i) => (i ? [', ', e] : [e]))] : null,
      d.uses ? `${plural(d.uses, 'image')}${d.last_used_at ? `, the last ${ago(d.last_used_at)}` : ''}` : 'no images yet',
    ].filter(Boolean);
    return h('div.mc-hero',
      h('div.mc-title',
        h('div.mc-kicker',
          h('label.tag.tag-accent.mc-family-tag', famPick, icon('chevronDown', 13)),
          caps && h('span.mc-muted', caps)),
        h('div.mc-name-row', name,
          h('button.icon-btn.mc-pin', {
            type: 'button', class: d.pinned ? 'on' : '', title: d.pinned ? 'Pinned: unpin' : 'Pin', 'aria-pressed': String(d.pinned),
            onclick: () => patch((card) => ({ pinned: !card.pinned })),
          }, icon('pin', 18))),
        h('span.mc-facts', facts.flatMap((f, i) => (i ? [' · ', f] : [f]))),
        d.warnings?.length ? h('span.mc-facts.accent', d.warnings.join(' · ')) : null,
        other && h('span.mc-facts', 'Its file looks like ', h('button.link-btn', {
          type: 'button', title: best.reasons.join('\n'), onclick: () => patch({ family: best.family }, 'Family changed'),
        }, `${best.name} (${pct(best.score)})`), '.')),
      plate());
  }

  /** The setup plate: how many files it has, and the one next action. */
  function plate() {
    const us = units();
    const have = us.filter(filled).length;
    const gaps = us.filter((u) => !filled(u));
    const useBtn = (primary) => {
      const b = h(primary ? 'button.btn.btn-primary.blueprint.mc-act-btn' : 'button.btn.btn-secondary.mc-act-btn', {
        type: 'button', disabled: !d.ready, onclick: () => useMenu(b),
      }, primary && corners(), primary && icon('play', 14), 'Use on an engine');
      return b;
    };
    const bars = h('div.mc-bars', { style: { gridTemplateColumns: `repeat(${Math.max(1, us.length)}, 1fr)` } },
      us.map((u) => h('i', { class: filled(u) ? 'on' : jobFor(u.map((c) => c.slot)) ? 'busy' : '' })));
    let kicker = 'Setup';
    let big = `${have} of ${us.length} ${us.length === 1 ? 'file' : 'files'}`;
    let text;
    let actions;
    if (!d.family) {
      big = 'No family';
      text = 'Pick its family above: it says which files the card needs and how to drive it.';
      actions = [useBtn(false)];
    } else if (d.problems.length) {
      kicker = 'Can\'t load';
      text = d.problems[0];
      actions = [h('button.btn.btn-primary.blueprint.mc-act-btn', { type: 'button', onclick: () => jump('files') }, corners(), 'Show the files'), useBtn(false)];
    } else if (gaps.length) {
      const names = gaps.map((u) => u.map((c) => c.what).join(' or '));
      const list = names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${article(names.at(-1))} ${names.at(-1)}` : names[0];
      const local = gaps.map((u) => reuseFor(u)[0]);
      const job = jobFor(gaps.flatMap((u) => u.map((c) => c.slot)));
      const first = gaps[0];
      const ref = first.find((c) => c.sources.length)?.sources[0];
      const info = ref && !local.every(Boolean) ? hubFor(first.find((c) => c.sources.length).slot, ref) : null;
      let after;
      let primary;
      if (job) {
        after = ' It\'s downloading now.';
        primary = h('button.btn.btn-primary.blueprint.mc-act-btn', { type: 'button', disabled: true }, corners(),
          h('span.long', { dataset: { job: gaps.flatMap((u) => u.map((c) => c.slot)).join(',') }, class: 'long' }, `Downloading · ${jobPct(job).replace('↓ ', '')}`));
      } else if (local.every(Boolean)) {
        after = gaps.length === 1 ? ' One is already on disk — no download.' : ' Each is already on disk — no download.';
        primary = h('button.btn.btn-primary.blueprint.mc-act-btn', {
          type: 'button',
          onclick: () => patch({ components: Object.fromEntries(local.map((f) => [f.slot, f.path])) }, gaps.length === 1 ? 'Set' : 'All set'),
        }, corners(), gaps.length === 1 ? 'Use the one on disk' : 'Use the ones on disk');
      } else if (ref) {
        after = info?.local ? ' It\'s in the Hugging Face cache.' : info?.size_bytes ? ` ${bytes(info.size_bytes)} to download.` : ' Get it from Hugging Face.';
        const slot = first.find((c) => c.sources.length).slot;
        primary = h('button.btn.btn-primary.blueprint.mc-act-btn', { type: 'button', onclick: () => download(slot, ref) }, corners(),
          info?.local ? 'Use it' : 'Download it');
      } else {
        after = '';
        primary = h('button.btn.btn-primary.blueprint.mc-act-btn', { type: 'button', onclick: () => hub(first[0].slot, null) }, corners(), 'Find it');
      }
      text = [`Needs ${article(list)} `, h('b', list), `.${after}`];
      actions = [primary, useBtn(false)];
    } else {
      kicker = 'Ready';
      text = d.engines.length
        ? `Runs on ${d.engines.map((u) => (u.role === 'edit' ? `${u.engine} (for edits)` : u.engine)).join(', ')}.`
        : 'Every file it needs is here.';
      actions = [useBtn(true)];
    }
    return h('div.mc-plate.blueprint', { class: d.ready ? 'ready' : '' }, corners(),
      h('div.mc-plate-head', h('span.mc-plate-kicker', kicker), h('span.mc-plate-big', big)),
      bars,
      h('span.mc-plate-text', text),
      h('div.mc-plate-actions', actions));
  }

  function useMenu(anchor) {
    const engines = lib?.engines ?? [];
    if (!engines.length) {
      toast('No sd-server engine is configured', { error: true });
      return;
    }
    const edits = d.capabilities.includes('edit');
    menu(anchor, engines.flatMap((e) => [{
      label: `${e.name}${e.model_card === id ? ' · runs it' : ''}${e.launchable ? (e.running ? ' · restarts' : ' · loads on start') : ' · started elsewhere'}`,
      checked: e.model_card === id,
      onclick: async () => {
        if (e.running && e.model_card !== id && !(await dialog({ title: `Restart ${e.name}?`, body: `It stops, then starts with ${d.name}.`, confirm: 'Restart' }))) return;
        // A running engine restarts with it; a stopped one loads it when it is next started.
        save(() => api.useModel(id, { engine: e.name, start: false }), `${e.name} runs ${d.name}${e.running ? ' · restarting' : ''}`);
      },
    },
    // An edit model next to the engine's own: the engine switches to it for edits.
    edits && e.launchable && e.model_card !== id && {
      label: `${e.name} · for edits${e.edit_card === id ? ' · uses it' : ''}`,
      checked: e.edit_card === id,
      onclick: () => save(() => api.useModel(id, { engine: e.name, role: 'edit' }), `${e.name} edits with ${d.name}`),
    }].filter(Boolean)));
  }

  // --- the rail --------------------------------------------------------------------------

  const SECTIONS = [['files', 'Files'], ['sampling', 'Sampling'], ['presets', 'Presets'], ['prompting', 'Prompting'],
    ['launch', 'Launch'], ['notes', 'Notes & cover']];
  let current = 'files';

  function rail() {
    const us = units();
    const have = us.filter(filled).length;
    const count = { files: us.length ? h('span.mc-rail-badge', { class: d.ready ? '' : 'todo' }, `${have}/${us.length}`) : null,
      presets: Object.keys(d.presets).length ? h('span.mc-rail-n', String(Object.keys(d.presets).length)) : null };
    return h('nav.mc-rail', { 'aria-label': 'Sections' }, SECTIONS.map(([key, word], i) => h('a.mc-rail-item', {
      href: `#/models/${id}`, class: current === key ? 'on' : '', 'aria-current': current === key ? 'true' : null, dataset: { section: key },
      onclick: (e) => { e.preventDefault(); jump(key); },
    }, h('span.mc-rail-num', `0${i + 1}`), word, h('span.spacer'), count[key])));
  }

  function jump(key) {
    const section = main.querySelector(`#mc-${key}`);
    if (!section) return;
    if (section.tagName === 'DETAILS') {
      section.open = true;
      opened.add(key);
    }
    section.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
    current = key;
    paintRail();
  }

  /** The rail follows the section at the top of the scroll. */
  function track() {
    const top = main.getBoundingClientRect().top + 90;
    let now = SECTIONS[0][0];
    for (const [key] of SECTIONS) {
      const s = main.querySelector(`#mc-${key}`);
      if (s && s.getBoundingClientRect().top <= top) now = key;
    }
    if (main.scrollTop + main.clientHeight >= main.scrollHeight - 4) {
      const last = [...main.querySelectorAll('.mc-fold')].filter((f) => f.getBoundingClientRect().top < main.getBoundingClientRect().bottom).pop();
      if (last) now = last.id.replace('mc-', '');
    }
    if (now !== current) {
      current = now;
      paintRail();
    }
  }

  function paintRail() {
    for (const a of main.querySelectorAll('.mc-rail-item')) {
      const on = a.dataset.section === current;
      a.classList.toggle('on', on);
      if (on) a.setAttribute('aria-current', 'true');
      else a.removeAttribute('aria-current');
    }
  }

  const sectionHead = (title, text, ...extra) => h('div.mc-section-head', h('h3', title), text && h('span.mc-muted', text), ...extra);

  // --- 01 files --------------------------------------------------------------------------

  function filesSection() {
    if (!d.components.length) {
      return h('section.mc-section', { id: 'mc-files' }, sectionHead('Files', 'Pick its family to see which files it needs.'));
    }
    const us = units();
    const shown = new Set();
    const rows = [];
    for (const u of us) {
      if (filled(u) || u.some((c) => c.path)) {
        for (const c of u.filter((x) => x.path)) {
          rows.push(fileRow(c));
          shown.add(c.slot);
        }
      } else {
        rows.push(fixRow(u, us.filter((x) => !filled(x)).length === 1));
        u.forEach((c) => shown.add(c.slot));
      }
    }
    const rest = d.components.filter((c) => !shown.has(c.slot));
    for (const c of rest.filter((x) => x.path)) rows.push(fileRow(c));
    const empty = rest.filter((c) => !c.path);
    const more = empty.length > 0 && h('details.mc-optional', {
      open: opened.has('optional'), ontoggle: (e) => { if (e.target.open) opened.add('optional'); else opened.delete('optional'); },
    },
    h('summary', h('span.mc-summary-mark', '▸'), `${plural(empty.length, 'more file')} it can load`,
      h('span.mc-muted', empty.map((c) => slotName(c).short).join(', '))),
    empty.map((c) => fileRow(c)));
    const famWord = d.family_name ?? 'its family';
    return h('section.mc-section', { id: 'mc-files' },
      sectionHead('Files', `What sd-server loads for ${famWord}. Encoders and the VAE can be shared between cards.`),
      h('div.mc-table', rows, more));
  }

  function fileRow(c) {
    const bad = !!(c.path && c.problem);
    const nm = slotName(c, d.family_name);
    const job = jobFor([c.slot]);
    const note = bad ? `${c.problem}.`
      : [c.label !== c.what && !MAIN_SLOTS.includes(c.slot) && c.label, c.source && `From ${c.source.repo}`,
        c.shared_with.length && `Shared with ${c.shared_with.join(', ')}`].filter(Boolean).join(' · ');
    return h('div.mc-file', { class: bad ? 'bad' : c.path ? '' : 'empty' },
      h('span.mc-mark', { class: bad ? 'bad' : c.path ? 'ok' : '' }, c.path ? icon(bad ? 'alert' : 'check', 14) : null),
      h('span.mc-slot', h('b', nm.heading), h('span.mc-flag', c.flag)),
      h('span.mc-file-name',
        h('span.mc-path', { title: c.path ?? '' }, c.path ? fileName(c.path) : 'Not set'),
        note && h('span.mc-muted', { class: bad ? 'accent' : '' }, note)),
      job ? h('span.mc-size.accent', { dataset: { job: c.slot }, title: job.label }, jobPct(job)) : h('span.mc-size', bytes(c.size_bytes)),
      h('button.mc-link', { type: 'button', onclick: (e) => changeMenu(e.currentTarget, c) }, c.path ? 'Change' : 'Set'));
  }

  function changeMenu(anchor, c) {
    const others = reuseFor([c]).filter((s) => s.path !== c.path).slice(0, 6);
    menu(anchor, [
      { label: 'A path on this machine…', icon: 'folder', onclick: () => typePath(c) },
      ...others.map((s) => ({ label: `Reuse ${fileName(s.path)} · ${bytes(s.size_bytes)} · ${s.names.join(', ')}`, icon: 'layers',
        onclick: () => patch({ components: { [c.slot]: s.path } }, 'Reused') })),
      { label: 'Hugging Face…', icon: 'search', onclick: () => hub(c.slot, c.sources[0] ?? null) },
      c.path && { label: 'Clear it', icon: 'x', danger: true, onclick: () => patch({ components: { [c.slot]: null } }, 'Cleared') },
    ].filter(Boolean));
  }

  async function typePath(c) {
    const value = (await dialog({
      title: `${slotName(c).heading} file`, body: `${c.flag} · a path on this machine, or a Hugging Face URL or repo:QUANT.`,
      input: { value: c.path ?? '', placeholder: 'D:\\models\\…' }, confirm: 'Use it',
    }))?.trim();
    if (value == null || value === (c.path ?? '')) return;
    if (looksLikeRef(value)) hub(c.slot, value);
    else patch({ components: { [c.slot]: value || null } });
  }

  /** A missing file opens into the ways to get one: on disk, a download, or anything else. */
  function fixRow(u, last) {
    const c = u[0];
    const nm = slotName(c, d.family_name);
    const found = reuseFor(u);
    const withRef = u.find((x) => x.sources.length);
    const ref = withRef?.sources[0];
    const info = ref ? hubFor(withRef.slot, ref) : null;
    const slots = u.map((x) => x.slot);
    const job = jobFor(slots);
    const lastJob = downloads.find((entry) => assignedTo(entry, slots));
    const failure = !job && downloadFailure(lastJob);
    const opts = [];
    if (found[0]) {
      const f = found[0];
      const more = found.slice(1, 7);
      opts.push(h('div.mc-opt.best.blueprint', corners(),
        h('span.mc-opt-kicker', 'Recommended · on disk'),
        h('span.mc-path', { title: f.path }, fileName(f.path)),
        h('span.mc-muted', [bytes(f.size_bytes), `used by ${f.names.join(', ')}`].filter(Boolean).join(' · ')),
        h('div.mc-opt-actions',
          h('button.btn.btn-primary.mc-opt-btn', { type: 'button', onclick: () => patch({ components: { [f.slot]: f.path } }, 'Set') }, 'Use this file'),
          more.length > 0 && h('button.mc-link', {
            type: 'button',
            onclick: (e) => menu(e.currentTarget, more.map((s) => ({
              label: `${fileName(s.path)} · ${bytes(s.size_bytes)} · ${s.names.join(', ')}`, onclick: () => patch({ components: { [s.slot]: s.path } }, 'Set'),
            }))),
          }, `${more.length} more`))));
    }
    if (ref) {
      const { quant } = refParts(ref);
      opts.push(h('div.mc-opt',
        h('span.mc-opt-kicker', info?.local ? 'In the Hugging Face cache' : `Download${quant ? ` · ${quant.toUpperCase()}` : ''}`),
        h('span.mc-path', { title: ref }, info?.name ?? sourceLabel(ref)),
        h('span.mc-muted', [info?.size_bytes && bytes(info.size_bytes), refParts(ref).repo.split('/')[0]].filter(Boolean).join(' · ')),
        h('div.mc-opt-actions', job
          ? h('span.mc-size.accent', { dataset: { job: slots.join(',') } }, jobPct(job))
          : h('button.btn.btn-secondary.mc-opt-btn', { type: 'button', onclick: () => download(withRef.slot, ref) }, info?.local ? 'Use it' : 'Download'),
        withRef.sources.length > 1 && !job && h('button.mc-link', {
          type: 'button',
          onclick: (e) => menu(e.currentTarget, withRef.sources.slice(1).map((r) => ({ label: sourceLabel(r), icon: 'download', onclick: () => download(withRef.slot, r) }))),
        }, `${withRef.sources.length - 1} more`))));
    }
    opts.push(h('div.mc-opt',
      h('span.mc-opt-kicker', 'Something else'),
      h('span.mc-muted', 'A path on this machine, or another file from Hugging Face.'),
      h('div.mc-opt-actions',
        h('button.btn.btn-secondary.mc-opt-btn', { type: 'button', onclick: () => typePath(c) }, 'Path…'),
        h('button.btn.btn-ghost.mc-opt-btn', { type: 'button', onclick: () => hub(withRef?.slot ?? c.slot, ref ?? null) }, 'Hugging Face')),
      u.length > 1 && h('span.mc-muted', 'Or ', u.slice(1).map((x, i) => [i ? ', ' : '',
        h('button.link-btn', { type: 'button', onclick: () => typePath(x) }, `${article(x.what)} ${x.what}`)]), ' instead.')));
    return h('div.mc-fix',
      h('div.mc-fix-head',
        h('span.mc-mark.dashed'),
        h('span.mc-slot', h('b', u.length > 1 ? u.map((x) => slotName(x).heading).join(' or ') : nm.heading),
          h('span.mc-flag', `${u.map((x) => x.flag).join(' / ')} · required`)),
        h('span.mc-fix-text', last ? 'Not set. Pick one of these — the card is ready right after.' : 'Not set. Pick one of these.')),
      failure && h('span.mi-note.warn', failure),
      h('div.mc-opts', { style: { gridTemplateColumns: opts.map((_, i) => (i === 0 && found[0] ? '1.25fr' : '1fr')).join(' ') } }, opts));
  }

  function hub(slot, ref) {
    hubDialog(modelTarget(d, slot), { ref, onChange: () => { if (!gone) void load(); } });
  }

  // --- 02 sampling -----------------------------------------------------------------------

  // A family whose recipe names no size gets 1024 (library.DEFAULT_SIZE).
  const famDefault = (key) => fam?.defaults?.[key] ?? (key === 'width' || key === 'height' ? 1024 : null);
  const hasGuidance = () => famDefault('guidance') != null || d.defaults.guidance != null;
  // Image guidance (--img-cfg-scale): only families whose recipe has image CFG use it.
  const hasImgCfg = () => (fam?.features ?? []).includes('img_cfg') || d.defaults.img_cfg_scale != null;
  const takesRefs = () => (fam?.features ?? []).includes('ref_images');

  function numInput(key, value, { step = 1, integer = true, min = null, label, className = 'mc-num', allowEmpty = true } = {}) {
    return bindDraft(h(`input.${className}`, {
      type: 'number', step, min, placeholder: 'engine', 'aria-label': label, dataset: { key: `d-${key}` },
      onkeydown: enter,
    }), value, (text) => {
      const raw = text.trim();
      const v = integer ? Number.parseInt(raw, 10) : Number(raw);
      const next = raw === '' ? null : Number.isFinite(v) ? v : value ?? null;
      return !allowEmpty && !next ? null : { defaults: { [key]: next } };
    });
  }

  /** "Family default", or what the family has, clickable to go back to it. */
  function versus(keys) {
    if (!fam) return h('span.mc-versus');
    const edited = keys.filter((k) => !same(d.defaults[k], famDefault(k)));
    if (!edited.length) return h('span.mc-versus', 'Family default');
    const was = edited.map((k) => (famDefault(k) == null ? 'engine' : String(famDefault(k)))).join(' × ');
    return h('button.mc-versus.edited', {
      type: 'button', title: 'Back to the family\'s',
      onclick: () => setDefaults(Object.fromEntries(edited.map((k) => [k, famDefault(k)])), 'Back to the family\'s'),
    }, h('i'), `Edited · family: ${was}`);
  }

  function samplingSection() {
    const df = d.defaults;
    const w = df.width ?? famDefault('width') ?? 1024;
    const ht = df.height ?? famDefault('height') ?? 1024;
    const m = Math.max(64, fam?.size_multiple ?? 64);
    const area = w * ht;
    const aspects = ASPECTS.map(([a, b]) => {
      const ww = Math.max(m, Math.round(Math.sqrt((area * a) / b) / m) * m);
      const hh = Math.max(m, Math.round(area / ww / m) * m);
      const on = Math.abs(w / ht - a / b) < 0.03;
      const big = Math.max(a, b);
      return h('button.mc-aspect', {
        type: 'button', class: on ? 'on' : '', title: `${a}:${b} · ${ww} × ${hh}`, 'aria-label': `${a}:${b}`, 'aria-pressed': String(on),
        onclick: () => !on && setDefaults({ width: ww, height: hh }),
      }, h('i', { style: { width: `${Math.round((20 * a) / big)}px`, height: `${Math.round((20 * b) / big)}px` } }));
    });
    const steps = df.steps ?? famDefault('steps');
    const stepBy = (n) => patch((card) => ({
      defaults: { steps: Math.max(1, (card.defaults.steps ?? steps ?? 20) + n) },
    }));
    const cfg = df.cfg_scale ?? famDefault('cfg_scale');
    const noCfg = cfg != null && cfg <= 1;
    const guidance = df.guidance ?? famDefault('guidance') ?? 3.5;
    const range = bindDraft(h('input.mc-range', {
      type: 'range', min: 0, max: 10, step: 0.1, 'aria-label': 'Guidance', dataset: { key: 'd-guidance-range' },
      oninput: () => { range.style.setProperty('--at', `${(range.value / 10) * 100}%`); gnum.value = range.value; },
    }), guidance, (value) => ({ defaults: { guidance: Number(value) } }), { event: 'change' });
    range.style.setProperty('--at', `${(range.value / 10) * 100}%`);
    const gnum = numInput('guidance', df.guidance ?? famDefault('guidance'), { step: 0.1, integer: false, label: 'Guidance' });
    const select = (key, options, label) => {
      const value = df[key] ?? '';
      const list = value && !options.includes(value) ? [value, ...options] : options;
      return bindDraft(h('select.mc-select', {
        'aria-label': label, dataset: { key: `d-${key}` },
      }, h('option', { value: '' }, 'engine default'), list.map((o) => h('option', { value: o }, o))),
      value, (selected) => ({ defaults: { [key]: selected || null } }), { event: 'change' });
    };
    const row = (label, control, keys) => h('div.mc-srow', h('span.mc-slabel', label), h('div.mc-scontrol', control), versus(keys));
    const advanced = ['flow_shift', 'clip_skip', 'sigmas', 'negative_prompt', ...(takesRefs() ? ['ref_image_args'] : [])];
    const editedAdv = fam ? advanced.filter((k) => !same(k === 'negative_prompt' ? df[k] || null : df[k], k === 'negative_prompt' ? famDefault(k) || null : famDefault(k))) : [];
    const sigmas = bindDraft(h('input.seed-input.text', {
      placeholder: 'none · a list, or a preset name', spellcheck: false,
      'aria-label': 'Sigmas', dataset: { key: 'd-sigmas' },
      onkeydown: enter,
    }), Array.isArray(df.sigmas) ? df.sigmas.join(', ') : df.sigmas, (value) => {
      const text = value.trim();
      const list = text.split(/[\s,]+/).filter(Boolean).map(Number);
      return { defaults: { sigmas: !text ? null : list.every(Number.isFinite) ? list : text } };
    });
    const negative = bindDraft(h('textarea.edit-text.model-negative', {
      'aria-label': 'Negative prompt', placeholder: noCfg ? 'Has no effect while CFG is off' : 'What to keep out of every image',
      dataset: { key: 'd-negative' },
    }), df.negative_prompt, (value) => ({ defaults: { negative_prompt: value } }));
    const refArgs = takesRefs() && bindDraft(h('input.seed-input.text', {
      placeholder: 'none · e.g. resize_before_vae=false', spellcheck: false,
      'aria-label': 'Reference image args', dataset: { key: 'd-ref-args' },
      onkeydown: enter,
    }), df.ref_image_args, (value) => ({ defaults: { ref_image_args: value.trim() || null } }));
    return h('section.mc-section', { id: 'mc-sampling' },
      sectionHead('Sampling', 'Every image starts here. A message\'s own settings still win.', h('span.spacer'),
        h('button.btn.btn-ghost.mc-small-btn', { type: 'button', onclick: () => patch({ reset_defaults: true }, 'Back to the family\'s defaults') }, 'Reset to family')),
      h('div.mc-table',
        row('Size', [h('div.mc-aspects', aspects),
          // A size can't be empty: clearing it keeps the one it had.
          h('span.mc-size-pair', numInput('width', w, { step: 8, label: 'Width', className: 'mc-big', allowEmpty: false }), '×',
            numInput('height', ht, { step: 8, label: 'Height', className: 'mc-big', allowEmpty: false }))], ['width', 'height']),
        row('Steps', h('div.mc-stepper',
          h('button', { type: 'button', 'aria-label': 'One step fewer', onclick: () => stepBy(-1) }, '−'),
          numInput('steps', steps, { min: 1, label: 'Steps', className: 'mc-big' }),
          h('button', { type: 'button', 'aria-label': 'One step more', onclick: () => stepBy(1) }, '+')), ['steps']),
        hasGuidance() && row('Guidance', [range, gnum, h('span.mc-muted', 'Distilled guidance — how closely it follows the prompt.')], ['guidance']),
        row('CFG', [numInput('cfg_scale', cfg, { step: 0.1, integer: false, label: 'CFG', className: 'mc-big' }),
          noCfg && h('span.tag.tag-neutral.mc-off', 'OFF'),
          h('span.mc-muted', noCfg ? 'Distilled model — so no negative prompt either.' : 'How strongly it follows the prompt and avoids the negative one.')], ['cfg_scale']),
        hasImgCfg() && row('Image guidance', [numInput('img_cfg_scale', df.img_cfg_scale ?? famDefault('img_cfg_scale'), { step: 0.1, integer: false, min: 0, label: 'Image guidance', className: 'mc-big' }),
          h('span.mc-muted', 'Edits only: how closely the result keeps to the images it is given. Empty is 1.')], ['img_cfg_scale']),
        row('Sampler', [select('sampler', SAMPLERS, 'Sampler'), h('span.mc-muted', 'with'), select('scheduler', SCHEDULERS, 'Scheduler'),
          h('span.mc-muted', 'schedule')], ['sampler', 'scheduler']),
        h('details.mc-adv', {
          open: opened.has('advanced'), ontoggle: (e) => { if (e.target.open) opened.add('advanced'); else opened.delete('advanced'); },
        },
        h('summary', h('span.mc-summary-mark', '▸'), 'Advanced',
          h('span.mc-muted', `flow shift, CLIP skip, sigmas, negative prompt${takesRefs() ? ', reference images' : ''} · ${editedAdv.length ? `${plural(editedAdv.length, 'edit')} over the family's` : 'all from the family'}`)),
        h('div.mc-adv-body',
          h('div.model-fields',
            h('label.model-field', h('span.eyebrow', 'Flow shift'), h('span.seed-field', numInput('flow_shift', df.flow_shift, { step: 0.1, integer: false, label: 'Flow shift', className: 'seed-input' }))),
            h('label.model-field', h('span.eyebrow', 'CLIP skip'), h('span.seed-field', numInput('clip_skip', df.clip_skip, { min: 1, label: 'CLIP skip', className: 'seed-input' })))),
          h('label.model-field.wide', h('span.eyebrow', 'Sigmas'), h('span.seed-field', sigmas)),
          h('label.model-field.wide', h('span.eyebrow', 'Negative prompt'), negative),
          refArgs && h('label.model-field.wide', { title: "sd-server's ref_image_args for edits (stable-diffusion.cpp docs/edit.md)" },
            h('span.eyebrow', 'Reference image args'), h('span.seed-field', refArgs))))));
  }

  // --- 03 presets ------------------------------------------------------------------------

  function presetsSection() {
    const df = d.defaults;
    const names = Object.keys(d.presets);
    const rows = [['steps', 'Steps'], hasGuidance() && ['guidance', 'Guidance'], ['cfg_scale', 'CFG'],
      hasImgCfg() && ['img_cfg_scale', 'Image guidance'],
      (df.flow_shift != null || names.some((n) => d.presets[n].flow_shift != null)) && ['flow_shift', 'Flow shift'],
      ['sampler', 'Sampler'], ['size', 'Size'], ['loras', 'LoRAs']].filter(Boolean);
    const lorasText = (list) => (list == null ? null : list.length ? list.map((l) => `${fileName(l.path).replace(/\.[^.]+$/, '')} · ${l.weight}`).join(', ') : 'none');
    const show = (key, src) => {
      if (key === 'sampler') return src.sampler || src.scheduler ? [src.sampler ?? 'engine', src.scheduler].filter(Boolean).join(' · ') : null;
      if (key === 'size') return `${df.width} × ${df.height}`;
      if (key === 'loras') return lorasText(src.loras);
      if (key === 'cfg_scale' && src.cfg_scale != null && src === df && src.cfg_scale <= 1) return `${src.cfg_scale.toFixed(1)} · off`;
      const v = src[key];
      return v == null ? null : typeof v === 'number' && !Number.isInteger(v) ? String(v) : key === 'cfg_scale' || key === 'guidance' ? Number(v).toFixed(1) : String(v);
    };
    const setPreset = (name, values, word = null) => patch({ presets: { [name]: values } }, word);
    const cells = [];
    const head = (name) => {
      const p = d.presets[name];
      return h('button.mc-mhead.preset', {
        type: 'button', title: 'Describe, or delete',
        onclick: (e) => menu(e.currentTarget, [
          { label: 'Describe it…', icon: 'pencil', onclick: async () => {
            const text = await dialog({ title: `Describe ${name}`, body: 'Shown where it is picked.', input: { value: p.description ?? '', placeholder: 'e.g. 8-step draft' }, confirm: 'Save' });
            if (text != null) setPreset(name, { description: text.trim() });
          } },
          { label: `Delete ${name}`, icon: 'trash', danger: true, onclick: () => setPreset(name, null, `Deleted ${name}`) },
        ]),
      }, h('b', name), h('span', p.description || 'no description'));
    };
    cells.push(h('span.mc-mhead'), h('span.mc-mhead', h('b', 'Default'), h('span', 'every image')), names.map(head),
      h('button.mc-mhead.add', {
        type: 'button',
        onclick: async () => {
          const name = (await dialog({ title: 'New preset', body: 'Letters, digits, - and _.', input: { placeholder: 'e.g. lightning' }, confirm: 'Add' }))?.trim();
          if (name) setPreset(name, { description: '' }, `Added ${name}`);
        },
      }, '+ Preset'));
    for (const [key, label] of rows) {
      cells.push(h('span.mc-mlabel', label));
      cells.push(h('span.mc-mcell', { class: show(key, df) == null ? 'dim' : '' }, show(key, df) ?? 'engine'));
      for (const name of names) cells.push(presetCell(name, key, show));
      cells.push(h('span.mc-mcell.blank'));
    }
    const grid = h('div.mc-matrix', { style: { gridTemplateColumns: `minmax(110px, 180px) repeat(${names.length + 1}, minmax(120px, 1fr)) 120px` } }, cells);
    return h('section.mc-section', { id: 'mc-presets' },
      sectionHead('Presets', names.length ? 'Each inherits the sampling above; filled cells are what it changes. Click a cell to change it.'
        : 'None yet. A preset picks LoRAs with the steps and CFG they were made for.'),
      h('div.mc-matrix-scroll', grid),
      h('span.mc-muted.mc-foot-note', 'They belong to this model: an engine shows them while it runs it. Add a LoRA to one from the ',
        h('a', { href: '#/loras' }, 'LoRA library'), '.'));
  }

  function presetCell(name, key, show) {
    const p = d.presets[name];
    const df = d.defaults;
    const field = `p-${name}-${key}`;
    const own = key === 'sampler' ? p.sampler != null || p.scheduler != null : key === 'size' ? false : p[key] != null;
    const text = own ? show(key, p) : show(key, df) ?? 'engine';
    if (key === 'size') return h('span.mc-mcell.dim', { title: 'Presets keep the model\'s size' }, text);
    const set = (values, word = null) => patch({ presets: { [name]: values } }, word);
    const onclick = (e) => {
      const anchor = e.currentTarget;
      if (key === 'loras') {
        menu(anchor, [
          { label: 'The model\'s LoRAs', checked: p.loras == null, onclick: () => set({ loras: null }) },
          { label: 'No LoRAs', checked: Array.isArray(p.loras) && !p.loras.length, onclick: () => set({ loras: [] }) },
          ...(p.loras ?? []).map((l) => ({ label: `Remove ${fileName(l.path)}`, icon: 'x', onclick: () => set({ loras: p.loras.filter((x) => x !== l) }) })),
          { label: 'Add one from the LoRA library', icon: 'plus', onclick: () => navigate('#/loras') },
        ]);
        return;
      }
      if (key === 'sampler') {
        menu(anchor, [
          { label: 'The model\'s sampler', checked: !own, onclick: () => set({ sampler: null, scheduler: null }) },
          ...SAMPLERS.map((s) => ({ label: s, checked: p.sampler === s, onclick: () => set({ sampler: s }) })),
        ]);
        return;
      }
      // Numbers: edited in place (kept across a re-render); empty goes back to the model's.
      editing = { name, key };
      render();
      const input = main.querySelector(`[data-key="${CSS.escape(field)}"]`);
      input?.focus();
      input?.select();
    };
    const label = `${name} · ${key === 'cfg_scale' ? 'CFG' : key === 'img_cfg_scale' ? 'image guidance' : key.replace('_', ' ')}`;
    if (editing?.name === name && editing.key === key) {
      const integer = key === 'steps';
      const input = bindDraft(h('input.mc-cell-input', {
        type: 'number', step: integer ? 1 : 0.1, placeholder: show(key, df) ?? 'engine', 'aria-label': label,
        dataset: { key: field },
        onkeydown: (ev) => {
          if (ev.key === 'Enter') { ev.preventDefault(); input.blur(); }
          if (ev.key === 'Escape') {
            ev.preventDefault();
            ev.stopPropagation();
            editor.discard(field);
            editing = null;
            render();
          }
        },
      }), p[key], (value) => {
        const raw = value.trim();
        const v = integer ? Number.parseInt(raw, 10) : Number(raw);
        const next = raw === '' ? null : Number.isFinite(v) ? v : p[key] ?? null;
        return same(next, p[key]) ? null : { presets: { [name]: { [key]: next } } };
      }, {
        onCommit: (saving) => {
          if (editing?.name !== name || editing.key !== key) return;
          editing = null;
          if (!saving) render();
        },
      });
      return h('span.mc-mcell.editing', input);
    }
    return h('button.mc-mcell.edit', {
      type: 'button', class: own ? 'own' : 'dim', 'aria-label': `${label}: ${text}${own ? '' : ' (the model\'s)'}`,
      title: own ? 'Click to change · empty: the model\'s' : 'Click to override', onclick,
    }, text);
  }

  // --- 04-06 folded: prompting, launch, notes & cover ---------------------------------------

  function fold(key, title, summaryText, body) {
    return h('details.mc-fold', {
      id: `mc-${key}`, open: opened.has(key),
      ontoggle: (e) => { if (e.target.open) opened.add(key); else opened.delete(key); },
    },
    h('summary', h('span.mc-fold-title', title), h('span.mc-muted', summaryText), icon('chevronRight', 16)),
    h('div.mc-fold-body', body));
  }

  function moreSection() {
    const args = Object.keys(d.launch.model_args).length;
    const launchText = [d.launch.vae_format ? `--vae-format ${d.launch.vae_format}` : 'Family\'s VAE format',
      args ? plural(args, 'model arg') : 'model args',
      d.launch.extra_args.length ? d.launch.extra_args.join(' ') : 'no extra arguments'].join(' · ').replace(/^(Family's VAE format) · model args/, '$1 and model args');
    const notesText = [d.notes ? 'Notes' : 'No notes', d.tags.length ? plural(d.tags.length, 'tag') : 'no tags',
      d.cover ? `cover from ${d.cover.source}` : 'cover comes from its first image'].join(' · ');
    const promptText = d.prompt_hint ? `Its own: ${d.prompt_hint.slice(0, 90)}${d.prompt_hint.length > 90 ? '…' : ''}`
      : d.family_prompt_hint ? `Family's note: ${d.family_prompt_hint.slice(0, 90)}${d.family_prompt_hint.length > 90 ? '…' : ''}` : 'No note yet';
    return h('section.mc-folds',
      fold('prompting', 'Prompting', promptText, [d.family_note && h('div.tray-cell', h('span.eyebrow', 'About this family'), h('span.tray-hint.wrap', d.family_note)), promptCell()]),
      fold('launch', 'Launch', launchText, launchCell()),
      fold('notes', 'Notes & cover', notesText, [h('div.cell-pair.mc-pair', notesCell(), tagsCell()), coverCell(), deleteCell()]));
  }

  function launchCell() {
    const fmt = bindDraft(h('select.seed-input', { 'aria-label': '--vae-format', dataset: { key: 'l-vae' } },
      VAE_FORMATS.map((f) => h('option', { value: f }, f || 'its family\'s'))),
    d.launch.vae_format, (value) => ({ launch: { vae_format: value } }), { event: 'change' });
    const args = bindDraft(h('input.seed-input.text', {
      placeholder: 'key=value,…', spellcheck: false,
      'aria-label': '--model-args', dataset: { key: 'l-args' },
      onkeydown: enter,
    }), Object.entries(d.launch.model_args).map(([k, v]) => `${k}=${v}`).join(','), (value) => {
      const parsed = Object.fromEntries(value.split(',').map((x) => x.trim()).filter(Boolean)
        .map((x) => { const [k, ...v] = x.split('='); return [k.trim(), v.join('=').trim() || 'true']; }));
      return { launch: { model_args: parsed } };
    });
    const extra = bindDraft(h('input.seed-input.text', {
      placeholder: 'e.g. --offload-to-cpu --vae-tiling', spellcheck: false, 'aria-label': 'Extra arguments',
      dataset: { key: 'l-extra' },
      onkeydown: enter,
    }), formatArgv(d.launch.extra_args), (value) => ({ launch: { extra_args: parseArgv(value) } }));
    return h('div.tray-cell',
      h('label.model-field', h('span.mono-meta', '--vae-format'), h('span.seed-field', fmt)),
      h('label.model-field.wide', h('span.mono-meta', '--model-args'), h('span.seed-field', args)),
      h('label.model-field.wide', h('span.mono-meta', 'more arguments'), h('span.seed-field', extra)),
      h('span.tray-hint.wrap', 'Added to the engine\'s own when it starts with this model; its family\'s recommended model args come first.'));
  }

  function promptCell() {
    const area = bindDraft(h('textarea.edit-text.lib-notes', {
      'aria-label': 'How to prompt it', placeholder: d.family_prompt_hint ?? 'Natural language: a detailed description of the image.',
      dataset: { key: 'prompt' },
    }), d.prompt_hint, (value) => ({ prompt_hint: value }));
    return h('div.tray-cell', h('span.eyebrow', 'How to prompt it'), area,
      h('span.tray-hint.wrap', 'Told to the chat model when it writes prompts for this model. Empty: the family\'s note.'));
  }

  function notesCell() {
    const area = bindDraft(h('textarea.edit-text.lib-notes', {
      'aria-label': 'Notes', placeholder: 'What it is good at, settings that work…', dataset: { key: 'notes' },
    }), d.notes, (value) => ({ notes: value }));
    return h('div.tray-cell', h('span.eyebrow', 'Notes'), area);
  }

  function tagsCell() {
    const toggle = (t) => patch(({ tags }) => ({ tags: tags.includes(t) ? tags.filter((x) => x !== t) : [...tags, t] }));
    const all = [...new Set([...d.tags, ...(lib?.tags ?? []), 'Photo', 'Art', 'Fast'])];
    return h('div.tray-cell', h('span.eyebrow', 'Tags'),
      h('div.tray-opts', all.map((t) => h('button.pick.lib-tag', {
        type: 'button', class: d.tags.includes(t) ? 'on' : '', 'aria-pressed': String(d.tags.includes(t)), onclick: () => toggle(t),
      }, t)),
      h('button.pick.lib-tag.new', {
        type: 'button',
        onclick: async () => {
          const t = (await dialog({ title: 'New tag', input: { placeholder: 'Tag' }, confirm: 'Add' }))?.trim();
          if (t) patch(({ tags }) => ({ tags: [...tags, t] }));
        },
      }, '+ New')));
  }

  function coverCell() {
    const frame = h('div.tile-img.lib-cover', { style: { aspectRatio: d.cover?.width ? `${d.cover.width} / ${d.cover.height}` : '4 / 5' } });
    if (d.cover) {
      const img = h('img.tile-pic', { alt: `${d.name} cover` });
      setImageUrl(img, d.cover.url);
      frame.append(img);
    } else {
      frame.append(h('span.tile-desc', 'no cover yet'));
    }
    const fromHub = d.components.some((c) => c.source);
    const reel = d.recent_images.slice(0, 10).map((a) => {
      const pic = h('img.reel-pic', { alt: '' });
      setImage(pic, a);
      return h('button.reel-item.lib-reel', {
        type: 'button', class: d.cover?.artifact_id === a.id ? 'on' : '', title: `Use ${a.label} as the cover`,
        onclick: () => save(() => api.setModelCover(id, { artifact_id: a.id }), 'Cover set'),
      }, h('span.reel-thumb', pic), a.label);
    });
    return h('div.tray-cell.mc-cover',
      h('div.blueprint.lib-cover-frame.mc-cover-frame', corners(), frame),
      h('div.mc-cover-side',
        h('div.log-head', h('span.eyebrow', 'Cover'), h('span.spacer'), d.cover && h('span.mono-meta', d.cover.source),
          d.cover && iconButton('x', 'Remove the cover', () => save(() => api.clearModelCover(id)), 14)),
        h('div.lib-cover-actions',
          h('button.mini', {
            type: 'button', disabled: !fromHub, title: fromHub ? 'The first image on its Hugging Face card' : 'None of its files came from the Hub',
            onclick: () => save(() => api.setModelCover(id, { hub: true }), 'Cover set'),
          }, 'Use Hub thumbnail')),
        h('span.tray-hint', d.recent_images.length ? `Images made with it, newest first (${plural(d.uses, 'image')}):` : 'Images made with it show here; the first becomes the cover.'),
        reel.length > 0 && h('div.lib-reel-grid', reel)));
  }

  function deleteCell() {
    const users = d.engines.map((u) => u.engine);
    return h('div.tray-cell.row-cell',
      h('div.cell-grow', h('span.eyebrow', 'Remove'),
        h('span.mono-meta.wrap', users.length ? `${users.join(', ')} runs it: give ${users.length > 1 ? 'them' : 'it'} another model first.`
          : 'Forgets the card. Its files stay where they are; past images keep their record.')),
      h('button.mini', {
        type: 'button', disabled: users.length > 0,
        onclick: async () => {
          if (!(await dialog({ title: `Remove ${d.name}?`, body: 'The card goes; its files stay where they are.', confirm: 'Remove', danger: true }))) return;
          try {
            await api.deleteModel(id);
            loadModels();
            toast(`Removed ${d.name}`);
            navigate('#/models', { replace: true });
          } catch (err) {
            toast(err.message, { error: true });
          }
        },
      }, icon('trash', 13), 'Remove card…'));
  }

  load();
  const stopWatching = watchDownloads(updateDownloads);
  return {
    el,
    destroy() {
      gone = true;
      stopWatching();
      status.destroy();
      strip.destroy();
    },
  };
}
