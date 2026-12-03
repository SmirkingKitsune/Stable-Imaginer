// Linked instances: other Imaginer instances on the network this one is paired with.
// A link is symmetric: each gallery shows the other's conversations (they stay where they
// are), and each side may use the engines the other shares, the whole model running there.
//
// Pairing takes a code: "Allow a link" shows one here, valid for ten minutes and once;
// typing it into the other instance (with this one's address) links the two. Headless
// hosts make codes with `imaginer link code`. Changes save to config/<profile>.local.yaml.

import { api } from './api.js';
import { connectionStrip, dialog, statusLine, toast } from './chrome.js';
import { append, corners, h, icon, iconButton, clear } from './dom.js';
import { ago, plural } from './format.js';
import { createLinkPairing } from './link-pairing.js';
import { linkSharing } from './link-sharing.js';
import { emit, lastPlace, loadBackends, on } from './store.js';

const POLL_MS = 5000;
const STATUS = { ok: 'LINKED', unknown: 'CHECKING', unreachable: 'OFFLINE', incompatible: 'INCOMPATIBLE', unauthorized: 'REFUSED' };
const FIT = { ready: 'READY', cold: 'LOADS ON USE', unfit: 'WON’T FIT', unavailable: 'UNAVAILABLE' };
const GALLERY = { full: 'Full', read: 'Read only', off: 'Off' };
const gb = (mb) => (mb == null ? null : `${(mb / 1024).toFixed(1)} GB`);

// Issuing a code invalidates the previous one. Keep one request pending across view visits.
let issuingCode = false;
const routeSaves = new Map();

/** Preserve click order for writes that share a route, even across screen visits. */
function saveRoutes(linkId, engine, tasks) {
  const previous = tasks.map((task) => routeSaves.get(task)).filter(Boolean);
  const save = Promise.allSettled(previous).then(() => api.useLinked(linkId, { engine, tasks }));
  for (const task of tasks) routeSaves.set(task, save);
  return save.finally(() => {
    for (const task of tasks) {
      if (routeSaves.get(task) === save) routeSaves.delete(task);
    }
  });
}

export function linksScreen({ navigate }) {
  const viewHash = location.hash;
  let overview = null;
  let engines = [];
  let found = [];
  let poll = null;
  let tick = null;
  let gone = false;
  let refreshRun = 0;
  let appliedRefresh = 0;
  let deferred = false; // a poll arrived while typing: render once focus leaves the field

  const status = statusLine();
  const meta = h('span.topbar-meta');
  const header = h('header.topbar.sub',
    iconButton('back', 'Back', () => navigate(lastPlace())),
    h('div.topbar-heading', h('span.topbar-title', 'Linked instances'), meta),
    h('span.spacer'),
    h('div.only-wide', status.el),
    h('button.btn-line', { type: 'button', onclick: () => refresh({ probe: true }) }, icon('retry', 15), 'Check all'));
  const main = h('main.links-main');
  const linked = h('div.engine-cells');
  const strip = connectionStrip();
  const el = h('div.screen.links', header, strip.el, main);
  const allowButton = h('button.btn.btn-secondary.engine-go', {
    type: 'button', disabled: issuingCode, onclick: allow,
  }, icon('plus', 14), 'Allow a link');
  const codeValue = h('span.pair-code');
  const codeInstructions = h('span.mono-meta.wrap');
  const codeLeft = h('span.mono-meta.code-left');
  const codePanel = h('div.tray-cell.row-cell.code-cell.blueprint', { hidden: true }, corners(),
    h('div.cell-grow', h('span.eyebrow', 'Pairing code'), codeValue, codeInstructions, codeLeft),
    iconButton('x', 'Hide the code', hideCode));

  // Typed into the form survives the polls: the form is built once.
  const urlInput = h('input.seed-input', { type: 'url', placeholder: 'http://nas.local:8700', spellcheck: false, 'aria-label': 'Address of the other instance' });
  const codeInput = h('input.seed-input', { type: 'text', placeholder: 'XXXX-XXXX', spellcheck: false, autocomplete: 'off', 'aria-label': 'Pairing code' });
  const nameInput = h('input.seed-input', { type: 'text', placeholder: 'name here (optional)', spellcheck: false, 'aria-label': 'Name for the link' });
  const linkBtn = h('button.btn.btn-primary.blueprint', { type: 'submit' }, corners(), icon('link', 14), 'Link');
  const fields = { url: urlInput, code: codeInput, name: nameInput };
  const pairing = createLinkPairing({
    pair: api.link,
    onChange: renderPairing,
    onLinked(link) {
      if (gone) return;
      toast(`Linked with ${link.peer_name}`);
      void refresh();
    },
    onError(error) { if (!gone) toast(error.message, { error: true }); },
  });
  for (const [field, input] of Object.entries(fields)) {
    input.addEventListener('input', () => pairing.edit(field, input.value));
  }
  const form = h('form.link-form', {
    noValidate: true,
    onsubmit: (event) => { event.preventDefault(); void pairing.submit(); },
  }, h('label.seed-field', icon('server', 13), urlInput),
  h('label.seed-field', icon('hash', 13), codeInput),
  h('label.seed-field', nameInput), linkBtn);

  async function refresh({ probe = false } = {}) {
    let run = ++refreshRun;
    let readRevision = linkSharing.revision;
    try {
      const [next, list, near] = await Promise.all([
        api.links(), api.engines(), api.discovered().catch(() => []),
      ]);
      if (gone) return;
      let snapshot = next;
      if (probe) {
        await Promise.all(next.links.map((l) => api.refreshLink(l.id).catch(() => null)));
        if (gone) return;
        run = ++refreshRun;
        readRevision = linkSharing.revision;
        snapshot = await api.links();
      }
      if (gone || run < appliedRefresh) return;
      appliedRefresh = run;
      overview = snapshot;
      engines = list.filter((e) => e.type !== 'linked');
      found = near;
      linkSharing.applyOverview(snapshot, readRevision);
    } catch (err) {
      if (!gone && !overview) clear(main).append(h('div.notice', err.message));
      return;
    }
    renderWhenReady();
  }

  function renderWhenReady() {
    renderLinked();
    if (main.contains(document.activeElement) && document.activeElement.matches('input:not([type=checkbox])')) {
      deferred = true;
      return;
    }
    deferred = false;
    render();
  }
  main.addEventListener('focusout', () => setTimeout(() => {
    if (deferred && !main.contains(document.activeElement)) { deferred = false; render(); }
  }));

  function renderLinked() {
    if (gone || !overview) return;
    const o = overview;
    meta.textContent = [o.settings_file && `saves to ${o.settings_file.split(/[\\/]/).slice(-2).join('/')}`,
      plural(o.links.length, 'link')].filter(Boolean).join(' · ');
    append(clear(linked), o.links.length ? o.links.map(linkCell) : [h('div.tray-cell',
      h('span.eyebrow', 'Links'),
      h('span.tray-hint.wrap', o.enabled
        ? 'Not linked yet. Allow a link here and type the code on the other instance, or link with one below using the code it shows.'
        : 'Turn linking on to see other instances here.'))]);
  }

  function render() {
    if (gone || !overview) return;
    const focus = main.contains(document.activeElement) && document.activeElement.dataset.shareControl;
    const o = overview;
    codeInstructions.textContent = `On the other instance: Linked instances › link with ${o.advertise_url} and this code.`;
    append(clear(main), [
      h('div.engine-head',
        h('div.engine-title',
          h('span.eyebrow.accent', o.enabled ? 'This instance' : 'Standalone'),
          h('h2.hero-title', o.name),
          h('div.engine-state',
            h('span.state', { class: o.enabled ? 'done' : 'wait' }, o.enabled ? 'LINKING ON' : 'LINKING OFF'),
            h('span.mono-meta', [o.advertise_url && `reachable at ${o.advertise_url}`, `id ${o.instance_id.slice(-12)}`,
              o.enabled && (o.discovery ? 'visible on the network' : 'not advertised')].filter(Boolean).join(' · ')))),
        o.enabled && allowButton),
      !o.enabled && offNote(),
      o.enabled && codePanel,
      h('div.engine-grid', linked,
        h('div.engine-cells',
          o.enabled && addCell(),
          o.enabled && found.length > 0 && foundCell(),
          shareCell())),
    ]);
    if (focus) main.querySelector(`[data-share-control="${CSS.escape(focus)}"]`)?.focus({ preventScroll: true });
  }

  function offNote() {
    return h('div.tray-cell.links-off',
      h('span.eyebrow', 'One computer, both engines'),
      h('span.tray-hint.wrap',
        'This instance runs on its own: its engines and conversations are all here. To use another instance’s engines, '
        + 'or show its conversations in this gallery, set links.enabled: true in the profile, bind server.host to the '
        + 'network (e.g. 0.0.0.0) and set IMAGINER_SERVER__AUTH_TOKEN, then restart.'));
  }

  // --- pairing ---------------------------------------------------------------------------

  const isCodeViewCurrent = () => !gone && location.hash === viewHash && overview?.enabled;

  async function allow() {
    if (issuingCode || !isCodeViewCurrent()) return;
    issuingCode = true;
    allowButton.disabled = true;
    hideCode();
    try {
      const code = await api.pairingCode();
      if (isCodeViewCurrent()) showCode(code);
    } catch (err) {
      if (isCodeViewCurrent()) toast(err.message, { error: true });
    } finally {
      issuingCode = false;
      emit('link-code');
    }
  }

  function showCode({ code, expires_at }) {
    const expiresAt = Date.parse(expires_at);
    if (!Number.isFinite(expiresAt)) return;
    codeValue.textContent = code;
    codePanel.hidden = false;
    function updateCountdown() {
      const remaining = expiresAt - Date.now();
      if (remaining <= 0 || !isCodeViewCurrent()) {
        hideCode();
        return;
      }
      const s = Math.round(remaining / 1000);
      codeLeft.textContent = `valid ${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')} more · single use`;
    }
    updateCountdown();
    if (!codePanel.hidden) tick = setInterval(updateCountdown, 1000);
  }

  function hideCode() {
    clearInterval(tick);
    tick = null;
    codePanel.hidden = true;
    codeValue.textContent = '';
    codeLeft.textContent = '';
  }

  function renderPairing() {
    if (gone) return;
    for (const [field, input] of Object.entries(fields)) {
      const value = pairing.draft[field];
      if (input.value !== value) input.value = value;
    }
    linkBtn.disabled = pairing.pending;
  }

  function addCell() {
    return h('div.tray-cell',
      h('div.cell-head', h('span.eyebrow', 'Link with an instance'), h('span.spacer'),
        h('span.tray-hint', 'the code comes from “Allow a link” there')),
      form);
  }

  function foundCell() {
    return h('div.tray-cell',
      h('span.eyebrow', 'On the network'),
      found.map((f) => h('div.found-row',
        h('span.ring', { class: f.link_id ? 'ok' : '' }),
        h('div.engine-text',
          h('span.engine-name', f.name),
          h('span.engine-meta', [f.url, f.link_id ? 'linked' : null].filter(Boolean).join(' · '))),
        !f.link_id && h('button.mini', {
          type: 'button',
          onclick: () => { pairing.edit('url', f.url); codeInput.focus(); },
        }, 'Link…'))));
  }

  // --- links -----------------------------------------------------------------------------

  function linkCell(l) {
    const ok = l.status === 'ok';
    return h('div.tray-cell.link-cell',
      h('div.pop-engine-row',
        h('span.ring', { class: ok ? 'ok' : '' }),
        h('div.engine-text',
          h('span.engine-name', l.peer_name, h('span.engine-default', l.name !== l.peer_name ? `as ${l.name}` : '')),
          h('span.engine-meta', [l.url, l.last_seen_at && `seen ${ago(l.last_seen_at)}`,
            l.gallery && l.gallery !== 'full' && `gallery ${GALLERY[l.gallery].toLowerCase()}`].filter(Boolean).join(' · '))),
        h('span.state', { class: ok ? 'done' : 'fail' }, STATUS[l.status] ?? l.status.toUpperCase())),
      !ok && l.detail && h('span.tray-hint.wrap', l.detail),
      ok && (l.engines.length
        ? l.engines.map((e) => sharedRow(l, e))
        : h('span.tray-hint', `${l.peer_name} shares no engines.`)),
      l.used_by.length > 0 && h('span.mono-meta.wrap', `used here by ${l.used_by.join(', ')}`),
      h('div.pop-actions.flush',
        h('button.mini', { type: 'button', onclick: () => check(l) }, icon('retry', 12), 'Check'),
        h('button.mini', { type: 'button', onclick: () => unlink(l) }, icon('x', 12), 'Unlink')));
  }

  function sharedRow(l, e) {
    const a = e.availability;
    const usable = a.state === 'ready' || a.state === 'cold';
    const numbers = [a.need_mb != null && `needs ~${gb(a.need_mb)}`, a.vram_free_mb != null && `${gb(a.vram_free_mb)} free`]
      .filter(Boolean).join(' · ');
    const tasks = e.kind === 'llm' ? ['chat'] : ['t2i', 'edit'];
    return h('div.shared-row',
      h('div.engine-text',
        h('span.engine-name', e.name, h('span.engine-default', e.kind === 'llm' ? 'chat' : 'image')),
        h('span.engine-meta', [e.model, a.detail, numbers, e.queue_depth ? `${e.queue_depth} queued` : null].filter(Boolean).join(' · '))),
      h('span.state', { class: a.state === 'ready' ? 'done' : usable ? 'wait' : 'fail' }, FIT[a.state] ?? a.state),
      h('button.mini.primary', {
        type: 'button', disabled: !usable,
        title: `Make ${e.name} on ${l.peer_name} this instance’s ${e.kind === 'llm' ? 'chat' : 'image'} engine`,
        onclick: () => use(l, e, tasks),
      }, e.kind === 'llm' ? 'Use for chat' : 'Use for images'));
  }

  async function use(l, e, tasks) {
    try {
      await saveRoutes(l.id, e.name, tasks);
      loadBackends();
      if (gone || location.hash !== viewHash) return;
      toast(`${tasks.includes('chat') ? 'Chat' : 'Images'} now run on ${l.peer_name} (${e.name})`);
      await refresh();
    } catch (err) {
      if (!gone && location.hash === viewHash) toast(err.message, { error: true });
    }
  }

  async function check(l) {
    try {
      await api.refreshLink(l.id);
      await refresh();
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  async function unlink(l) {
    const yes = await dialog({
      title: `Unlink ${l.peer_name}?`,
      body: `Its conversations leave this gallery and its engines stop working here${l.used_by.length ? ` (${l.used_by.join(', ')})` : ''}. `
        + `${l.peer_name} is told to forget this instance too. Linking again takes a new code.`,
      confirm: 'Unlink', danger: true,
    });
    if (!yes) return;
    try {
      await api.unlink(l.id);
      toast(`Unlinked ${l.peer_name}`);
      loadBackends();
      await refresh();
    } catch (err) {
      toast(err.message, { error: true });
    }
  }

  // --- sharing ---------------------------------------------------------------------------

  function shareCell() {
    const settings = linkSharing.settings;
    const saving = linkSharing.pending ? (linkSharing.needsOverview ? 'Waiting to save…' : 'Saving…') : '';
    return h('div.tray-cell',
      h('div.cell-head', h('span.eyebrow', 'Shared from here'), h('span.spacer'),
        saving && h('span.mono-meta', { role: 'status' }, saving),
        h('span.tray-hint', 'linked instances may use these')),
      engines.length ? engines.map((e) => {
        const share = Object.hasOwn(settings.share, e.name) ? settings.share[e.name] : null;
        return h('div.share-row',
          h('label.check', h('input', {
            type: 'checkbox', checked: !!share, dataset: { shareControl: `share:${e.name}` },
            onchange: (ev) => linkSharing.setShared(e.name, ev.target.checked),
          }),
            h('span.engine-name', e.name, h('span.engine-default', e.kind === 'llm' ? 'chat' : 'image'))),
          h('label.check.small', { class: share && e.launchable ? '' : 'off', title: e.launchable ? null : 'Only engines started by this instance can be started for others' },
            h('input', {
              type: 'checkbox', checked: !!share?.remote_start, disabled: !share || !e.launchable,
              dataset: { shareControl: `start:${e.name}` },
              onchange: (ev) => linkSharing.setRemoteStart(e.name, ev.target.checked),
            }), h('span.mono-meta', 'may start it')));
      }) : h('span.tray-hint', 'No local engines to share.'),
      h('div.cell-head', h('span.eyebrow', 'Conversations here'), h('span.spacer'),
        h('div.tray-seg.small', { role: 'group', 'aria-label': 'What linked instances may do with this instance’s conversations' },
          Object.entries(GALLERY).map(([key, text]) => h('button.pick', {
            type: 'button', class: settings.gallery === key ? 'on' : '', 'aria-pressed': String(settings.gallery === key),
            dataset: { shareControl: `gallery:${key}` },
            onclick: () => linkSharing.setGallery(key),
          }, text)))),
      h('span.tray-hint.wrap', {
        full: 'Linked instances list them, and can continue them: turns run here, with these engines.',
        read: 'Linked instances list and open them, but can’t change them.',
        off: 'Linked instances don’t see them.',
      }[settings.gallery]));
  }

  const unsubscribeSharing = linkSharing.subscribe((error) => {
    if (error) {
      toast(error.message, { error: true });
      void refresh();
    }
    renderWhenReady();
  });
  const unsubscribeCode = on('link-code', () => { allowButton.disabled = issuingCode; });

  refresh();
  poll = setInterval(() => { if (!document.hidden) refresh(); }, POLL_MS);
  return {
    el,
    destroy() {
      gone = true;
      unsubscribeSharing();
      unsubscribeCode();
      clearInterval(poll);
      hideCode();
      status.destroy();
      strip.destroy();
    },
  };
}
