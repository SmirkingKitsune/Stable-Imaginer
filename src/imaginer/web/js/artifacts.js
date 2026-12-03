// The artifact library: every image uploaded or made in any conversation, on this server and
// on linked instances, newest first and each distinct image once. Pick images to use in the
// next prompt: they are copied into that conversation when it is sent, where they get a
// label of their own (and can be @-mentioned like any other).
//
// #/artifacts: a masonry with filters (images or masks, where they came from, pinned, which
// instance) and a server-side search over prompts, file names, labels, titles and pins.
// Selecting tiles shows a bar to use, pin or unpin them together; a tile opens its details:
// how it was made, where it is, and the same actions.
//
// Pinning keeps a copy of an image in the library, so it outlives its conversation (and the
// linked instance it came from). An image whose conversation is gone is listed by its pin.
//
// libraryPicker() is the same library as a dialog: "From the artifact library" in the
// prompt bar's paperclip menu.

import { api, downloadLibraryItem, setLibraryImage } from './api.js';
import { createArtifactPager, keyOf } from './artifact-pager.js';
import { pinEditorFor, pinKey, pinPending, publishPinMetadata, savePin, watchPinSaves } from './artifact-pins.js';
import { bindCardDrafts } from './card-editor.js';
import { announce, connectionStrip, dialog, modal, modelName, statusLine, toast } from './chrome.js';
import { append, corners, h, icon, iconButton, clear, keepFocus } from './dom.js';
import { ago, loraName, plural, truncate } from './format.js';
import { convHash, place } from './origin.js';
import { addLibraryToDraft, draft, lastPlace, placeDraft } from './store.js';

const PREFS_KEY = 'imaginer.artifacts';
const MAX_ATTACHMENTS = 16; // MessageCreate.attachments
const SEARCH_DEBOUNCE_MS = 250;
const SOURCES = [['all', 'All'], ['generated', 'Generated'], ['edited', 'Edited'], ['upload', 'Uploaded']];
const KINDS = [['image', 'Images'], ['mask', 'Masks'], ['all', 'Both']];
const SOURCE_WORD = { upload: 'uploaded', generated: 'generated', edited: 'edited', derived: 'derived' };

const titleOf = (item) => item.pin?.name || item.conversation_title || item.original_filename || item.label || 'Image';
const bytes = (n) => (!n ? '' : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`);

function remembered() {
  const base = { kind: 'image', source: 'all', pinned: false, origin: null };
  try {
    return { ...base, ...JSON.parse(localStorage.getItem(PREFS_KEY) || '{}') };
  } catch {
    return base;
  }
}

function remember(prefs) {
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
  } catch {
    // Private mode: kept for this page only.
  }
}

/** "nas offline · old-box needs an update" for the sources that didn't list. */
function sourcesNote(sources) {
  const off = sources.filter((s) => s.status !== 'ok');
  return {
    text: off.map((s) => `${s.name} ${s.status === 'unreachable' ? 'offline'
      : s.status === 'unsupported' ? 'needs an update' : 'unavailable'}`).join(' · '),
    title: off.map((s) => `${s.name}: ${s.detail ?? s.status}`).join('\n'),
  };
}

// --- using images ------------------------------------------------------------------------

/** Put images into the prompt the user was working on, and go back there. */
function useInNextPrompt(items, navigate, { edit = false } = {}) {
  const key = placeDraft();
  const d = draft(key);
  const room = MAX_ATTACHMENTS - d.attachments.length;
  if (room <= 0) {
    toast(`The next prompt has ${MAX_ATTACHMENTS} images already`, { error: true });
    return;
  }
  const added = addLibraryToDraft(key, items, { max: MAX_ATTACHMENTS });
  if (edit && !d.text.trim()) {
    const att = d.attachments.find((a) => (a.library?.sha256 ?? a.artifact?.sha256) === items[0].sha256);
    const ref = att?.artifact?.label ?? att?.ref;
    if (ref) d.text = `Edit @${ref}: `;
  }
  if (items.length > room) toast(`Only ${plural(room, 'image')} fit in the next prompt`);
  else if (!added) toast(items.length === 1 ? 'It is in the next prompt already' : 'They are in the next prompt already');
  navigate(key === 'new' ? lastPlace() : convHash(key, 'chat'), { focusBar: true });
}

function openConversation(item, navigate) {
  if (!item.live || !item.conversation_id) return;
  place(item.conversation_id, item.origin.link_id);
  navigate(convHash(item.conversation_id, item.label));
}

// --- the screen ----------------------------------------------------------------------------

export function artifactsScreen({ navigate }) {
  const prefs = remembered();
  let query = '';
  let debounce = null;
  let gone = false;
  let detail = null;
  let bulkSaving = false;
  const checked = new Map(); // key -> item
  const tiles = new Map(); // key -> {el, sig, ratio}

  const params = () => ({
    kind: prefs.kind,
    source: prefs.source === 'all' ? [] : [prefs.source],
    pinned: prefs.pinned,
    origin: prefs.origin,
    q: query,
  });
  let list = createArtifactPager(params());

  const status = statusLine();
  const meta = h('span.topbar-meta');
  const offNote = h('span.topbar-tag.sources-off', { hidden: true });
  const search = h('input.search-input', {
    type: 'search', placeholder: 'Search prompts, files, titles, pins', 'aria-label': 'Search the artifact library',
    oninput: () => {
      clearTimeout(debounce);
      list.cancel();
      debounce = setTimeout(reload, SEARCH_DEBOUNCE_MS);
    },
    onkeydown: (e) => {
      if (e.key === 'Escape') { search.value = ''; reload(); search.blur(); }
    },
  });
  const header = h('header.topbar.sub',
    iconButton('back', 'Back', () => navigate(lastPlace())),
    h('div.topbar-heading', h('span.topbar-title', 'Artifact library'), meta),
    offNote,
    h('span.spacer'),
    h('label.search.lib-search', icon('search', 15), search, h('kbd', '/')),
    h('div.only-wide', status.el));
  const bar = h('div.lib-bar');
  const columns = h('div.masonry.art-masonry');
  const notice = h('div');
  const sentinel = h('div.sentinel');
  const end = h('div.lib-end');
  const scroller = h('div.gallery-scroll.lib-scroll', bar, notice, columns, sentinel, end);
  const bulk = h('div.pbar.lib-bulk', { hidden: true, role: 'toolbar', 'aria-label': 'Selected images' });
  const strip = connectionStrip();
  const el = h('div.screen.loras.artifacts', header, strip.el, scroller, bulk);

  function reload() {
    clearTimeout(debounce);
    debounce = null;
    query = search.value.trim();
    list.cancel();
    list = createArtifactPager(params());
    tiles.clear();
    checked.clear();
    void loadMore();
  }

  async function loadMore({ retry = false } = {}) {
    const mine = list;
    const { loading, done, error } = mine.state;
    if (gone || debounce !== null || loading || done || (error && !retry)) return;
    const pending = mine.more({ retry });
    render();
    const added = await pending;
    if (gone || mine !== list || debounce !== null) return;
    render();
    // Still room under the tiles: keep filling.
    if (added && !mine.state.done && sentinelVisible()) void loadMore();
  }

  const sentinelVisible = () => sentinel.getBoundingClientRect().top < scroller.getBoundingClientRect().bottom + 900;

  // --- filters ---------------------------------------------------------------------------

  function renderBar() {
    const seg = (options, key, label) => h('div.tray-seg.lib-filters', { role: 'group', 'aria-label': label },
      options.map(([value, word]) => h('button.pick', {
        type: 'button', class: prefs[key] === value ? 'on' : '', 'aria-pressed': String(prefs[key] === value),
        onclick: () => { prefs[key] = value; remember(prefs); reload(); },
      }, word)));
    const pinnedBtn = h('button.pick', {
      type: 'button', class: prefs.pinned ? 'on' : '', 'aria-pressed': String(prefs.pinned),
      title: 'Only images kept in the library',
      onclick: () => { prefs.pinned = !prefs.pinned; remember(prefs); reload(); },
    }, icon('pin', 13), 'Pinned');
    const sources = list.state.sources;
    const origins = sources.length > 1 || prefs.origin
      ? h('div.tray-seg.lib-filters', { role: 'group', 'aria-label': 'Instance' },
        [['', 'Everywhere'], ...sources.map((s) => [s.id, s.name])].map(([value, word]) => {
          const on = (prefs.origin ?? '') === value;
          return h('button.pick', {
            type: 'button', class: on ? 'on' : '', 'aria-pressed': String(on),
            onclick: () => { prefs.origin = value || null; remember(prefs); reload(); },
          }, value && value !== 'local' && icon('link', 12), word);
        }))
      : null;
    clear(bar).append(...[
      seg(SOURCES, 'source', 'Source'),
      h('div.tray-seg.lib-filters', pinnedBtn),
      origins,
      h('span.spacer'),
      seg(KINDS, 'kind', 'Kind'),
    ].filter(Boolean));
  }

  // --- tiles -------------------------------------------------------------------------------

  const sigOf = (item) => JSON.stringify([item.pin?.id, item.pin?.name, item.live, checked.has(keyOf(item))]);

  function tile(item) {
    const key = keyOf(item);
    const sig = sigOf(item);
    const cached = tiles.get(key);
    if (cached?.sig === sig) return cached;
    const img = h('img.tile-pic', { alt: titleOf(item), loading: 'lazy', decoding: 'async' });
    setLibraryImage(img, item);
    const remote = item.origin.link_id ? item.origin.name : null;
    const check = h('input', {
      type: 'checkbox', checked: checked.has(key), 'aria-label': `Select ${titleOf(item)}`,
      onchange: () => {
        if (check.checked) checked.set(key, item);
        else checked.delete(key);
        node.classList.toggle('on', check.checked); // in place: no new tile, so focus stays
        entry.sig = sigOf(item);
        renderBulk();
      },
    });
    const node = h('div.tile.art-tile', { class: checked.has(key) ? 'on' : '', dataset: { key } },
      h('button.art-open', { type: 'button', 'aria-label': `${titleOf(item)}, details`, onclick: () => openDetail(item) },
        h('div.tile-img', { style: { aspectRatio: item.width ? `${item.width} / ${item.height}` : '4 / 3' } }, img),
        h('div.tile-hover.blueprint', corners(),
          h('span.label-chip', item.label ?? 'pinned'),
          h('div.tile-foot', h('div.tile-foot-text',
            h('span.tile-title', titleOf(item)),
            h('span.mono-meta', [SOURCE_WORD[item.source], item.kind === 'mask' && 'mask', ago(item.created_at)].filter(Boolean).join(' · ')))))),
      h('label.art-check', { title: 'Select' }, check),
      h('div.art-badges',
        item.pin && h('span.tile-origin.art-badge', { title: item.live ? 'Pinned' : 'Pinned · its conversation is gone' }, icon('pin', 11), item.live ? 'pinned' : 'kept'),
        remote && h('span.tile-origin.art-badge', { title: `On ${remote}` }, icon('link', 11), remote)));
    const entry = { el: node, sig, ratio: item.width ? item.height / item.width : 0.75 };
    tiles.set(key, entry);
    return entry;
  }

  function columnCount() {
    const w = scroller.clientWidth || window.innerWidth;
    return w >= 1600 ? 6 : w >= 1200 ? 5 : w >= 900 ? 4 : w >= 600 ? 3 : 2;
  }

  function render() {
    if (gone) return;
    renderBar();
    const s = list.state;
    const note = sourcesNote(s.sources);
    offNote.hidden = !note.text;
    offNote.textContent = note.text;
    offNote.title = note.title;
    meta.textContent = s.items.length ? `${plural(s.items.length, 'image')}${s.done ? '' : '+'}` : '';
    clear(notice);
    if (s.error) notice.append(h('div.notice',
      h('span', s.error), ' ',
      h('button.btn-line', { type: 'button', onclick: () => loadMore({ retry: true }) }, 'Retry')));
    else if (!s.items.length && s.done) {
      notice.append(h('div.notice.lib-empty',
        h('span.eyebrow.accent', query || prefs.pinned || prefs.source !== 'all' || prefs.origin ? 'Nothing here' : 'No images yet'),
        h('span', query ? `Nothing matches “${query}”.`
          : prefs.pinned ? 'Pin an image to keep it here, even after its conversation is deleted.'
            : 'Images you upload or make in any conversation show up here, ready for the next prompt.')));
    } else if (!s.items.length) {
      notice.append(h('div.notice', 'Reading the library…'));
    }
    const n = columnCount();
    const cols = Array.from({ length: n }, () => h('div.masonry-col'));
    const heights = new Array(n).fill(0);
    for (const item of s.items) {
      const entry = tile(item);
      const i = heights.indexOf(Math.min(...heights));
      cols[i].append(entry.el);
      heights[i] += entry.ratio + 0.05;
    }
    clear(columns).append(...cols);
    clear(end);
    if (s.done && s.items.length) {
      end.append(h('div.rule-label', h('span.rule'), h('span', `END OF LIBRARY · ${plural(s.items.length, 'IMAGE')}`), h('span.rule')));
    }
    renderBulk();
  }

  function replace(key, next) {
    const s = list.state;
    const at = s.items.findIndex((item) => pinKey(item) === key);
    if (at === -1) return;
    const rowKey = keyOf(s.items[at]);
    tiles.delete(rowKey);
    checked.delete(rowKey);
    if (next && (!prefs.pinned || next.pin)) {
      // A pin of a linked instance's image is a copy here: it stands where that image stood.
      s.items.splice(at, 1, next);
    } else {
      s.items.splice(at, 1);
    }
  }

  // --- the bulk bar ------------------------------------------------------------------------

  function renderBulk() {
    const items = [...checked.values()];
    el.classList.toggle('selecting', items.length > 0);
    bulk.hidden = !items.length;
    if (bulk.hidden) return;
    const available = items.filter((item) => !pinPending(pinKey(item)));
    const pinnable = available.filter((i) => !i.pin);
    const pinned = available.filter((i) => i.pin);
    clear(bulk).append(
      h('span.lib-bulk-count', `${items.length} selected`),
      h('button.mini.primary', { type: 'button', onclick: () => useInNextPrompt(items, navigate) }, icon('arrowRight', 13), 'Use in next prompt'),
      h('span.lib-bulk-sep'),
      h('button.mini', { type: 'button', disabled: bulkSaving || !pinnable.length, onclick: () => saveSelection(pinnable, true) }, icon('pin', 13), 'Pin'),
      h('button.mini', { type: 'button', disabled: bulkSaving || !pinned.length, onclick: () => saveSelection(pinned, false) }, 'Unpin'),
      h('button.att-x', { type: 'button', title: 'Clear selection', 'aria-label': 'Clear selection', onclick: () => { checked.clear(); tiles.clear(); render(); } }, icon('x', 13)));
  }

  async function saveSelection(items, pinned) {
    if (bulkSaving) return;
    bulkSaving = true;
    renderBulk();
    try {
      const orphans = pinned ? 0 : items.filter((i) => !i.live).length;
      if (orphans) {
        const ok = await dialog({
          title: `Unpin ${plural(items.length, 'image')}?`,
          body: `${plural(orphans, 'of them has', 'of them have')} no conversation left: unpinning deletes ${orphans === 1 ? 'it' : 'them'} for good.`,
          confirm: 'Unpin', danger: true,
        });
        if (!ok || gone) return;
      }
      for (const item of items) await savePin(item, pinned);
      announce(pinned ? 'Pinned to the artifact library' : 'Unpinned');
    } catch (err) {
      if (!gone) toast(err.message, { error: true });
    } finally {
      bulkSaving = false;
      if (!gone) renderBulk();
    }
  }

  // --- one image -----------------------------------------------------------------------------

  function openDetail(item) {
    closeDetail();
    const session = { item, key: pinKey(item), confirming: false };
    session.layer = modal(() => h('div.dialog.blueprint.art-detail', { role: 'dialog', 'aria-modal': 'true' }), {
      onDismiss: () => closeDetail(session),
    });
    detail = session;
    drawDetail(session);
  }

  function closeDetail(session = detail) {
    if (!session || detail !== session) return;
    detail = null;
    session.layer.close();
  }

  function drawDetail(session) {
    const { item, layer } = session;
    const close = () => closeDetail(session);
    session.pinFields = item.pin && !item.origin.link_id ? makePinFields(session) : null;
    keepFocus(layer.el, () => {
      session.pinButton = drawDetailDialog(layer.el, item, {
        close, pinFields: session.pinFields?.el,
        onUse: (edit) => { close(); useInNextPrompt([item], navigate, { edit }); },
        onOpen: () => { close(); openConversation(item, navigate); },
        onPin: () => togglePin(session),
      });
      syncPinButton(session);
    });
  }

  function syncPinButton(session) {
    session.pinButton.disabled = session.confirming || pinPending(session.key);
  }

  function makePinFields(session) {
    const { key, item: { pin: { id } } } = session;
    const editor = pinEditorFor(id);
    const isActive = () => detail?.key === key && detail.item.pin?.id === id && !pinPending(key);
    const { bindDraft } = bindCardDrafts(editor, {
      isActive,
      write: async (patch) => (await api.updatePin(id, patch)).pin,
      async finishSave(request, { retry }) {
        try {
          publishPinMetadata(key, await request);
          if (isActive()) announce('Saved');
        } catch (err) {
          if (isActive()) toast(err.message, {
            error: true, action: retry.available() ? { label: 'Retry', onclick: retry.run } : null,
          });
        }
      },
    });
    return pinEditor(session.item, bindDraft, editor);
  }

  async function togglePin(session) {
    if (detail !== session || session.confirming || pinPending(session.key)) return;
    const { item } = session;
    const pinned = !item.pin;
    if (!pinned && !item.live) {
      session.confirming = true;
      syncPinButton(session);
      const ok = await dialog({
        title: 'Unpin this image?',
        body: 'Its conversation is gone: the pin is the only copy left, and it is deleted with it.',
        confirm: 'Unpin and delete', danger: true,
      });
      if (detail !== session) return;
      session.confirming = false;
      syncPinButton(session);
      if (!ok) return;
    }
    try {
      await savePin(item, pinned);
      announce(pinned ? 'Pinned to the artifact library' : 'Unpinned');
    } catch (err) {
      if (detail === session) toast(err.message, { error: true });
    }
  }

  function onPinSave(key, result) {
    const session = detail?.key === key ? detail : null;
    if (result?.pin) {
      const { pin } = result;
      const row = list.state.items.find((item) => pinKey(item) === key && item.pin?.id === pin.id);
      if (row) row.pin = pin;
      if (session?.item.pin?.id === pin.id) {
        session.item.pin = pin;
        syncDetailTitle(session.layer.el, session.item);
        session.pinFields?.sync(pin);
      }
      renderAfterPinSave();
    } else if (result) {
      const { next } = result;
      replace(key, next);
      renderAfterPinSave();
      if (session) {
        if (next) {
          session.item = next;
          drawDetail(session);
        } else closeDetail(session);
      }
    } else {
      renderBulk();
      if (session) syncPinButton(session);
    }
  }

  function renderAfterPinSave() {
    // A first page already in flight can still contain the state before the save.
    if (list.state.loading && !list.state.items.length && debounce === null) reload();
    else render();
  }

  // --- wiring ------------------------------------------------------------------------------

  const observer = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) void loadMore();
  }, { root: scroller, rootMargin: '900px 0px' });
  observer.observe(sentinel);
  let lastCols = 0;
  const resize = new ResizeObserver(() => {
    const n = columnCount();
    if (n !== lastCols) { lastCols = n; render(); }
  });
  resize.observe(scroller);
  const onSlash = (e) => {
    if (e.key !== '/' || e.target.closest?.('input, textarea, [contenteditable]')) return;
    e.preventDefault();
    search.focus();
  };
  document.addEventListener('keydown', onSlash);

  const stopWatchingPins = watchPinSaves(onPinSave);
  void loadMore();
  return {
    el,
    destroy() {
      gone = true;
      closeDetail();
      stopWatchingPins();
      clearTimeout(debounce);
      list.cancel();
      observer.disconnect();
      resize.disconnect();
      document.removeEventListener('keydown', onSlash);
      status.destroy();
      strip.destroy();
    },
  };
}

/** One image: big, with how it was made and where it is, and what can be done with it. */
function drawDetailDialog(box, item, { close, onUse, onOpen, onPin, pinFields }) {
  const img = h('img.art-detail-pic');
  setLibraryImage(img, item);
  const g = item.generation;
  const r = g?.resolved ?? {};
  const rows = [];
  const row = (key, value) => { if (value != null && value !== '' && value !== false) rows.push(h('dt', key), h('dd', value)); };
  const copyable = (text) => h('span.art-copy', h('span.call-text', text), h('button.mini', {
    type: 'button', onclick: () => copy(text),
  }, 'Copy'));
  row('prompt', item.prompt && copyable(item.prompt));
  row('negative', r.negative_prompt && copyable(r.negative_prompt));
  row('model', g && [g.backend, g.model && modelName(g.model), g.model_card && `card ${g.model_card}`].filter(Boolean).join(' · '));
  row('seed', g?.seed != null ? String(g.seed) : null);
  row('settings', g && [
    r.steps != null && plural(r.steps, 'step'), r.cfg_scale != null && `cfg ${r.cfg_scale}`,
    r.sampler, r.scheduler, g.alpha && 'transparent',
  ].filter(Boolean).join(' · '));
  row('loras', r.loras?.length ? r.loras.map((l) => `${loraName(l.path)} ×${l.weight ?? 1}`).join(', ') : null);
  row('image', [SOURCE_WORD[item.source], item.kind === 'mask' && 'mask', item.width && `${item.width}×${item.height}`,
    bytes(item.size_bytes), ago(item.created_at)].filter(Boolean).join(' · '));
  row('file', item.original_filename);
  row('where', item.live
    ? [item.label, item.conversation_title || 'Untitled', item.origin.link_id && `on ${item.origin.name}`,
      item.copies > 1 && `${item.copies} copies`].filter(Boolean).join(' · ')
    : ['its conversation is gone', item.pin?.source_instance_name && `from ${item.pin.source_instance_name}`].filter(Boolean).join(' · '));

  const pinBtn = h('button.btn.btn-secondary', {
    type: 'button', dataset: { key: 'pin' }, onclick: onPin,
  }, icon('pin', 14), item.pin ? 'Unpin' : 'Pin');
  append(clear(box), [
    corners(),
    h('div.art-detail-head',
      h('div.dialog-title'),
      h('span.spacer'),
      iconButton('x', 'Close', () => close(), 16)),
    h('div.art-detail-body',
      h('div.art-detail-frame', { style: { aspectRatio: item.width ? `${item.width} / ${item.height}` : '4 / 3' } }, img),
      h('div.art-detail-side',
        h('dl.call-detail.art-facts', rows),
        pinFields)),
    h('div.dialog-actions.art-detail-actions',
      h('button.btn.btn-secondary', { type: 'button', onclick: () => downloadLibraryItem(item).catch((err) => toast(err.message, { error: true })) },
        icon('download', 14), 'Download'),
      item.live && item.conversation_id && h('button.btn.btn-secondary', { type: 'button', onclick: onOpen }, icon('external', 14), 'Open conversation'),
      pinBtn,
      h('span.spacer'),
      item.kind === 'image' && h('button.btn.btn-secondary', { type: 'button', onclick: () => onUse(true) }, icon('pencil', 14), 'Edit in next prompt'),
      h('button.btn.btn-primary', { type: 'button', onclick: () => onUse(false) }, icon('arrowRight', 14), 'Use in next prompt')),
  ]);
  syncDetailTitle(box, item);
  return pinBtn;
}

function syncDetailTitle(box, item) {
  const title = titleOf(item);
  box.setAttribute('aria-label', title);
  box.querySelector('.dialog-title').textContent = truncate(title, 80);
  box.querySelector('.art-detail-pic').alt = title;
}

/** A pin's name and notes, saved as you leave each field. */
function pinEditor(item, bindDraft, editor) {
  const name = h('input.input', {
    placeholder: 'A name for it', maxlength: 200, 'aria-label': 'Pin name', dataset: { key: 'name' },
    onkeydown: (e) => { if (e.key === 'Enter' && !e.isComposing) name.blur(); },
  });
  const notes = h('textarea.input.lib-notes', {
    placeholder: 'Notes', maxlength: 4000, 'aria-label': 'Pin notes', dataset: { key: 'notes' },
  });
  const fields = { name, notes };
  for (const [field, input] of Object.entries(fields)) {
    bindDraft(input, () => item.pin[field], (value) => ({ [field]: value }));
  }
  return {
    el: h('div.art-pin-fields', h('span.eyebrow', 'Pinned'), name, notes,
      h('span.tray-hint', `kept ${ago(item.pin.pinned_at)}${item.live ? '' : ' · the only copy left'}`)),
    sync(pin) {
      for (const [field, input] of Object.entries(fields)) {
        const value = editor.value(field, pin[field] ?? '');
        if (input.value !== value) input.value = value;
      }
    },
  };
}

function copy(text) {
  if (!navigator.clipboard) {
    toast('Select the text to copy it: this page can\'t use the clipboard');
    return;
  }
  navigator.clipboard.writeText(text).then(() => announce('Copied'), () => toast('Couldn\'t copy', { error: true }));
}

// --- the picker (the prompt bar's "From the library") -------------------------------------

/**
 * The library as a dialog: pick up to `room` images, in order; onPick(items) gets them.
 * Masks are offered behind a toggle, since a mask goes with an image it was painted for.
 * The returned close function dismisses the picker and cancels its page request.
 */
export function libraryPicker({ room = MAX_ATTACHMENTS, onPick, onClose = () => {} }) {
  let query = '';
  let kind = 'image';
  let debounce = null;
  let closed = false;
  let list = createArtifactPager({ kind, q: query });
  const chosen = [];
  const keys = () => chosen.map(keyOf);

  const grid = h('div.lib-pick-grid.art-pick-grid');
  const status = h('div.art-pick-status');
  const moreBtn = h('button.btn-line', {
    type: 'button', hidden: true, onclick: () => load({ retry: !!list.state.error }),
  }, 'Load more');
  const addBtn = h('button.btn.btn-primary', { type: 'button', disabled: true }, 'Add');
  const search = h('input.search-input', {
    type: 'search', placeholder: 'Search prompts, files, titles', 'aria-label': 'Search the artifact library',
    oninput: () => {
      clearTimeout(debounce);
      list.cancel();
      debounce = setTimeout(restart, SEARCH_DEBOUNCE_MS);
    },
  });
  const kindBtn = (value, word) => h('button.pick', {
    type: 'button', dataset: { kind: value },
    onclick: () => { kind = value; restart(); },
  }, word);
  const kinds = h('div.tray-seg.small', { role: 'group', 'aria-label': 'Kind' }, kindBtn('image', 'Images'), kindBtn('mask', 'Masks'));

  function restart() {
    clearTimeout(debounce);
    debounce = null;
    query = search.value.trim();
    list.cancel();
    list = createArtifactPager({ kind, q: query });
    void load();
  }

  async function load({ retry = false } = {}) {
    const mine = list;
    const { loading, done, error } = mine.state;
    if (closed || debounce !== null || loading || done || (error && !retry)) return;
    const pending = mine.more({ retry });
    render();
    await pending;
    if (!closed && list === mine && debounce === null) render();
  }

  function toggle(item) {
    const at = keys().indexOf(keyOf(item));
    if (at !== -1) chosen.splice(at, 1);
    else if (chosen.length >= room) {
      toast(`Room for ${plural(room, 'more image')} in this prompt`, { error: true });
      return;
    } else chosen.push(item);
    render();
  }

  function render() {
    const s = list.state;
    for (const b of kinds.querySelectorAll('[data-kind]')) {
      const on = b.dataset.kind === kind;
      b.classList.toggle('on', on);
      b.setAttribute('aria-pressed', String(on));
    }
    const picked = keys();
    clear(grid).append(...s.items.map((item) => {
      const n = picked.indexOf(keyOf(item));
      const thumb = h('img', { alt: titleOf(item), loading: 'lazy' });
      setLibraryImage(thumb, item);
      return h('button.lib-pick.art-pick', {
        type: 'button', class: n !== -1 ? 'on' : '', 'aria-pressed': String(n !== -1),
        title: [item.label, titleOf(item), item.origin.link_id && `on ${item.origin.name}`].filter(Boolean).join(' · '),
        onclick: () => toggle(item),
      },
      h('span.art-pick-frame', thumb,
        n !== -1 && h('span.art-pick-n', String(n + 1)),
        item.origin.link_id && h('span.art-pick-origin', icon('link', 10), item.origin.name),
        item.pin && h('span.art-pick-pin', icon('pin', 10))),
      h('span.mono-meta', truncate(item.conversation_title || item.label || titleOf(item), 22)));
    }));
    const note = sourcesNote(s.sources);
    clear(status).append(...[
      s.error && h('span.tray-hint', s.error),
      !s.error && !s.items.length && h('span.tray-hint', s.done ? (query ? `Nothing matches “${query}”.` : 'No images yet.') : 'Reading the library…'),
      note.text && h('span.tray-hint', { title: note.title }, note.text),
    ].filter(Boolean));
    moreBtn.hidden = s.done;
    moreBtn.disabled = !!s.loading;
    moreBtn.textContent = s.error ? 'Retry' : 'Load more';
    addBtn.disabled = !chosen.length;
    addBtn.textContent = chosen.length ? `Add ${plural(chosen.length, 'image')}` : 'Add';
  }

  function dispose() {
    if (closed) return;
    closed = true;
    clearTimeout(debounce);
    list.cancel();
    onClose();
  }

  function closePicker() {
    dispose();
    layer.close();
  }

  addBtn.onclick = () => {
    if (closed) return;
    closePicker();
    onPick(chosen.slice());
  };
  const layer = modal(() => h('div.dialog.blueprint.lib-pick-dialog.art-picker', { role: 'dialog', 'aria-modal': 'true', 'aria-label': 'From the artifact library' },
      corners(),
      h('div.art-picker-head',
        h('div.dialog-title', 'From the artifact library'),
        h('span.spacer'),
        h('label.search', icon('search', 15), search),
        kinds),
      h('span.tray-hint', `Pick up to ${plural(room, 'image')}. Each is copied into this conversation when you send.`),
      grid,
      status,
      h('div.art-picker-more', moreBtn),
      h('div.dialog-actions', h('button.btn.btn-secondary', { type: 'button', onclick: closePicker }, 'Cancel'), addBtn)),
  { onDismiss: dispose });
  search.focus();
  void load();
  return closePicker;
}
