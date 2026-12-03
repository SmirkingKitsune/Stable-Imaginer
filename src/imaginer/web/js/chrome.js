// Pieces every screen shares: the brand, the engine status line, dialogs and menus.

import { api } from './api.js';
import { append, corners, h, icon, clear } from './dom.js';
import { agentById, backendWork, connection, defaultBackend, offline, on, reconnectNow } from './store.js';

export const brand = () => h('a.brand', { href: '#/' }, h('span.brand-mark'), 'Stable-Imaginer');

let activeEnginePopover = null;

/**
 * "● chat · qwen3-vl-8b  ● image · sdcpp". Each dot says what its engine is doing: filled
 * when ready, pulsing while it works on a turn this page follows, a blinking ring while it
 * loads, a struck ring when it is down, a plain ring with none or while the server can't be
 * reached. The tooltip says it in words.
 */
export function statusLine({ short = false } = {}) {
  // A button: it opens the engine popover (design 1d).
  const el = h('button.status-line.status-btn', {
    type: 'button', 'aria-haspopup': 'dialog', 'aria-expanded': 'false', title: 'Engines',
    onclick: () => toggleEnginePopover(el),
  });
  // Built once and updated in place: job progress re-renders often, and rebuilding the dot
  // would restart its animation.
  const items = ['chat', 'image'].map((role) => {
    const dot = h('span.dot');
    const text = short ? null : h('span.status-text');
    return { role, dot, text, el: h('span.status-item', dot, text) };
  });
  el.append(...items.map((i) => i.el), icon('chevronDown', 13));
  const render = () => {
    const down = offline();
    const work = backendWork();
    for (const item of items) {
      const b = defaultBackend(item.role === 'chat' ? 'chat' : 't2i');
      const [kind, word] = down ? ['off', 'the server is unreachable'] : dotState(b, work.get(b?.name));
      item.dot.className = `dot ${kind}`.trim();
      item.el.title = b && !down
        ? [`${item.role}: ${b.name}`, b.model && modelName(b.model) !== b.name && b.model, word].filter(Boolean).join(' · ')
        : `${item.role}: ${word}`;
      if (item.text) {
        const name = item.role === 'chat' ? modelName(b?.model) || b?.name : b?.name;
        item.text.textContent = `${item.role} · ${down ? 'offline' : name ?? 'none'}`;
      }
    }
    el.setAttribute('aria-label', `Engines: ${items.map((i) => i.el.title).join('; ')}`);
  };
  render();
  const offs = [on('backends', render), on('turns', render)];
  return {
    el,
    destroy() {
      if (activeEnginePopover?.anchor === el) activeEnginePopover.close({ restore: false });
      offs.forEach((off) => off());
    },
  };
}

async function toggleEnginePopover(anchor) {
  if (activeEnginePopover?.anchor === anchor) {
    activeEnginePopover.close();
    return;
  }
  activeEnginePopover?.close({ restore: false });

  const controller = new AbortController();
  const { signal } = controller;
  const hash = location.hash;
  const opening = { anchor, close };
  let sheet = null;
  activeEnginePopover = opening;
  const isCurrent = () => activeEnginePopover === opening && anchor.isConnected && location.hash === hash;

  function close({ restore = true } = {}) {
    if (activeEnginePopover !== opening) return;
    activeEnginePopover = null;
    controller.abort();
    sheet?.remove();
    anchor.setAttribute('aria-expanded', 'false');
    anchor.classList.remove('open');
    if (restore && anchor.isConnected && location.hash === hash) anchor.focus();
  }

  document.addEventListener('pointerdown', (event) => {
    if (!sheet?.contains(event.target) && !anchor.contains(event.target)) close({ restore: false });
  }, { capture: true, signal });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    event.preventDefault();
    close();
  }, { capture: true, signal });
  window.addEventListener('hashchange', () => {
    if (location.hash !== hash) close({ restore: false });
  }, { signal });

  try {
    const [{ enginePopover }, list] = await Promise.all([import('./engines.js'), api.engines(signal)]);
    if (!isCurrent()) {
      close({ restore: false });
      return;
    }
    sheet = enginePopover(anchor, list, close);
    anchor.setAttribute('aria-expanded', 'true');
    anchor.classList.add('open');
    document.body.append(sheet);
    sheet.querySelector('button')?.focus();
  } catch (error) {
    if (isCurrent()) toast(error.message, { error: true });
    close({ restore: false });
  }
}

/** The status dot's class and its words for backend `b`, given what it is doing for a turn. */
function dotState(b, work) {
  if (!b) return ['off', 'none set'];
  if (work) return ['busy', work.progress != null ? `${work.word} ${Math.round(work.progress * 100)}%` : work.word];
  if (b.status === 'ok') return ['', 'ready'];
  if (b.status === 'degraded') return ['warm', b.detail ? `loading (${b.detail})` : 'loading'];
  if (b.status === 'unknown') return ['warm', 'checking'];
  if (!b.enabled) return ['off', 'disabled'];
  return ['fail', b.detail ? `down (${b.detail})` : 'down'];
}

// --- connection strip (designs 4a, 4b) -------------------------------------------------

const secondsAgo = (t) => Math.max(0, Math.round((Date.now() - t) / 1000));
const span = (ms) => (ms < 90_000 ? `${Math.max(1, Math.round(ms / 1000))} s` : `${Math.round(ms / 60_000)} min`);

/**
 * The strip under a screen's header: reconnecting (with a countdown and Retry now), retries
 * exhausted (Reconnect, and Reload when the screen has a conversation), and back online.
 * It adds .has-strip to its screen so the content below moves down.
 */
export function connectionStrip({ onReload = null, turnRunning = () => false } = {}) {
  const el = h('div.conn-strip', { hidden: true });
  let last = 'online';
  let ticker = null;

  const render = () => {
    const s = connection();
    if (s.status !== last) {
      if (s.status === 'reconnecting' && last === 'online') announce('Connection lost. Reconnecting.');
      if (s.status === 'restored') announce('Back online.');
      last = s.status;
    }
    const shown = s.status !== 'online';
    el.hidden = !shown;
    el.parentElement?.classList.toggle('has-strip', shown);
    el.className = `conn-strip ${s.status}`;
    el.setAttribute('role', s.status === 'offline' ? 'alert' : 'status');
    clearInterval(ticker);
    ticker = null;
    clear(el);
    if (!shown) return;
    if (s.status === 'reconnecting') {
      const wait = s.nextAt ? Math.max(0, Math.ceil((s.nextAt - Date.now()) / 1000)) : 0;
      const parts = [`attempt ${s.attempt} of ${s.max}`];
      if (s.lastEventId) parts.push(`last event #${s.lastEventId}, ${secondsAgo(s.lastEventAt)} s ago`);
      el.append(
        icon('wifiOff', 16),
        h('span.conn-title', wait ? `Connection lost. Reconnecting in ${wait} s` : 'Connection lost. Reconnecting…'),
        h('span.mono-meta', parts.join(' · ')),
        h('span.spacer'),
        h('span.typing', { 'aria-hidden': 'true' }, h('i'), h('i'), h('i')),
        h('button.btn-line', { type: 'button', onclick: () => reconnectNow() }, icon('retry', 14), 'Retry now'));
      ticker = setInterval(render, 1000);
    } else if (s.status === 'offline') {
      const note = [`${s.max} attempts over ${span((s.gaveUpAt ?? Date.now()) - s.startedAt)}`];
      if (turnRunning()) note.push('the turn keeps running on the server');
      append(el, [
        icon('wifiOff', 16),
        h('span.conn-title', "Couldn't reconnect"),
        h('span.mono-meta', note.join(' · ')),
        h('span.spacer'),
        onReload && h('button.btn-line', { type: 'button', onclick: () => onReload() }, 'Reload conversation'),
        h('button.btn.btn-primary', { type: 'button', onclick: () => reconnectNow() }, icon('retry', 14), 'Reconnect')]);
    } else if (s.status === 'restored') {
      const note = s.resumedFrom
        ? [`resumed from event #${s.resumedFrom}`, `caught up ${s.caughtUp ?? 0} event${s.caughtUp === 1 ? '' : 's'}`]
        : ['the server is reachable again'];
      el.append(
        icon('check', 15),
        h('span.conn-title', 'Back online'),
        h('span.mono-meta', note.join(' · ')));
    }
  };
  const off = on('conn', render);
  // The screen puts the strip in place after building it.
  queueMicrotask(render);
  return {
    el,
    destroy() {
      off();
      clearInterval(ticker);
    },
  };
}

/** "C:\…\Qwen3VL-8B-Instruct-UD-Q4_K_XL.gguf" → "qwen3vl-8b-instruct" */
export function modelName(model) {
  if (!model) return '';
  // A Hugging Face cache snapshot (.../models--Owner--Name/snapshots/<commit>) by its repo.
  const cached = model.match(/[\\/]models--[^\\/]+--([^\\/]+)[\\/]snapshots[\\/][0-9a-f]{40}[\\/]?$/i);
  if (cached) return cached[1].toLowerCase();
  return model.split(/[\\/]/).pop()
    .replace(/\.(gguf|safetensors)$/i, '')
    .replace(/-\d{5}-of-\d{5}$/i, '')
    .replace(/[-_.]?(UD[-_.])?(I?Q\d.*|F16|BF16|FP16|F32)$/i, '')
    .toLowerCase();
}

// --- dialogs (design 7a: focus trap + restore) -------------------------------------

let ids = 0;
const uid = (prefix) => `${prefix}-${(ids += 1)}`;
const modals = []; // open modal roots, topmost last
const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

/** Make everything but the topmost modal inert, or nothing once none is open. */
function syncInert() {
  const top = modals[modals.length - 1] ?? null;
  for (const child of document.body.children) {
    if (child.matches('.sr-live, .toast')) continue;
    child.inert = !!top && child !== top;
  }
}

/**
 * A modal layer: the page behind it is inert, Tab cycles inside it, Esc (or a backdrop
 * click, unless `sticky`) dismisses it, and focus returns to whatever had it before.
 * build(close) returns the dialog element; close(value) removes the layer.
 */
export function modal(build, { onDismiss = () => {}, sticky = false } = {}) {
  const opener = document.activeElement;
  let open = true;
  const close = () => {
    if (!open) return;
    open = false;
    backdrop.remove();
    modals.splice(modals.indexOf(backdrop), 1);
    syncInert();
    document.removeEventListener('keydown', onKey, true);
    if (opener?.isConnected) opener.focus();
  };
  const onKey = (e) => {
    if (modals[modals.length - 1] !== backdrop) return;
    if (e.key === 'Escape') {
      e.stopPropagation();
      e.preventDefault();
      if (!sticky) { close(); onDismiss(); }
    } else if (e.key === 'Tab') {
      const items = [...box.querySelectorAll(FOCUSABLE)].filter((el) => el.offsetParent !== null);
      if (!items.length) return;
      const [first, last] = [items[0], items[items.length - 1]];
      const inside = box.contains(document.activeElement);
      if (e.shiftKey && (document.activeElement === first || !inside)) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && (document.activeElement === last || !inside)) { e.preventDefault(); first.focus(); }
    }
  };
  const box = build(close);
  const backdrop = h('div.dialog-backdrop', {
    onclick: (e) => { if (e.target === backdrop && !sticky) { close(); onDismiss(); } },
  }, box);
  document.body.append(backdrop);
  modals.push(backdrop);
  syncInert();
  document.addEventListener('keydown', onKey, true);
  return { el: box, close };
}

/** A modal over a backdrop. Resolves with the input's value (or true), or null if dismissed.
 * Focus starts on the safe action: Cancel for a dangerous one, otherwise the input or OK. */
export function dialog({ title, body, input = null, confirm = 'OK', danger = false }) {
  return new Promise((resolve) => {
    const titleId = uid('dlg-title');
    const bodyId = body ? uid('dlg-body') : null;
    const field = input
      ? h('input.input', { type: input.type ?? 'text', value: input.value ?? '', placeholder: input.placeholder ?? '', 'aria-labelledby': titleId })
      : null;
    let cancelBtn;
    let okBtn;
    const layer = modal((close) => {
      const done = (value) => { close(); resolve(value); };
      const ok = () => done(field ? field.value : true);
      field?.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.isComposing) ok(); });
      cancelBtn = h('button.btn.btn-secondary', { type: 'button', onclick: () => done(null) }, 'Cancel');
      okBtn = h('button.btn', { type: 'button', class: danger ? 'btn-danger' : 'btn-primary', onclick: ok }, confirm);
      return h('div.dialog.blueprint', {
        role: danger ? 'alertdialog' : 'dialog', 'aria-modal': 'true',
        'aria-labelledby': titleId, 'aria-describedby': bodyId,
      },
      corners(),
      h('div.dialog-title', { id: titleId }, title),
      body && h('div.dialog-body', { id: bodyId }, body),
      field,
      h('div.dialog-actions', cancelBtn, okBtn));
    }, { onDismiss: () => resolve(null) });
    (danger ? cancelBtn : field ?? okBtn).focus();
    field?.select();
    return layer;
  });
}

// --- menus (design 7a: roving focus) -----------------------------------------------

/**
 * A small menu anchored under a button: items = [{label, icon, onclick, danger, checked, hint}].
 * An item with `checked` (true or false) is a radio item, e.g. the branch shown; `hint` is a
 * muted second line. It opens above the button when there is no room below (the prompt bar).
 * Arrow keys move with wrap-around, Home/End jump, a letter jumps to the next match,
 * Tab closes it and moves on; focus returns to the anchor.
 */
export function menu(anchor, items) {
  const rect = anchor.getBoundingClientRect();
  anchor.setAttribute('aria-haspopup', 'menu');
  anchor.setAttribute('aria-expanded', 'true');
  const menuId = uid('menu');
  anchor.setAttribute('aria-controls', menuId);
  let open = true;
  const close = ({ restore = true } = {}) => {
    if (!open) return;
    open = false;
    sheet.remove();
    anchor.setAttribute('aria-expanded', 'false');
    document.removeEventListener('pointerdown', outside, true);
    document.removeEventListener('keydown', onKey, true);
    window.removeEventListener('hashchange', onRoute);
    if (restore && anchor.isConnected) anchor.focus();
  };
  const onRoute = () => close({ restore: false });
  const outside = (e) => { if (!sheet.contains(e.target) && !anchor.contains(e.target)) close({ restore: false }); };
  const buttons = items.map((item) => h('button.menu-item', {
    type: 'button', tabindex: '-1',
    role: item.checked == null ? 'menuitem' : 'menuitemradio',
    'aria-checked': item.checked == null ? null : String(!!item.checked),
    class: [item.danger && 'danger', item.checked && 'checked'].filter(Boolean).join(' '),
    onclick: () => { close(); item.onclick(); },
  }, item.icon && icon(item.icon, 15),
  item.hint ? h('span.menu-text', h('span.menu-label', item.label), h('span.menu-hint', item.hint)) : h('span.menu-label', item.label),
  item.checked && [h('span.spacer'), icon('check', 14)]));
  const focusAt = (i) => {
    const n = buttons.length;
    if (!n) return;
    const target = buttons[((i % n) + n) % n];
    for (const b of buttons) b.tabIndex = b === target ? 0 : -1;
    target.focus();
  };
  const current = () => buttons.indexOf(document.activeElement);
  const onKey = (e) => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); close(); return; }
    if (!sheet.contains(document.activeElement)) return;
    if (e.key === 'ArrowDown') { e.preventDefault(); focusAt(current() + 1); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); focusAt(current() - 1); }
    else if (e.key === 'Home') { e.preventDefault(); focusAt(0); }
    else if (e.key === 'End') { e.preventDefault(); focusAt(buttons.length - 1); }
    // Focus the anchor and let the browser's Tab carry on from there.
    else if (e.key === 'Tab') { close(); }
    else if (e.key.length === 1 && /\S/.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey) {
      const key = e.key.toLowerCase();
      const start = current();
      for (let step = 1; step <= buttons.length; step += 1) {
        const i = (start + step) % buttons.length;
        const text = buttons[i].querySelector('.menu-label').textContent.replace(/^[\s↳]+/, '').toLowerCase();
        if (text.startsWith(key)) { focusAt(i); break; }
      }
    }
  };
  const kbd = (key, word) => h('span', h('kbd', key), ` ${word}`);
  const sheet = h('div.menu.blueprint', {
    id: menuId, role: 'menu', 'aria-orientation': 'vertical',
    style: { top: `${rect.bottom + 6}px`, right: `${Math.max(8, window.innerWidth - rect.right)}px` },
  },
  corners(),
  buttons,
  h('div.menu-keys', { 'aria-hidden': 'true' }, kbd('↑↓', 'move'), kbd('↵', 'select'), kbd('esc', 'close')));
  document.body.append(sheet);
  // Squeezed against the left edge it wraps and grows taller, so it is measured again once moved.
  let box = sheet.getBoundingClientRect();
  if (box.left < 8) {
    Object.assign(sheet.style, { right: 'auto', left: `${Math.max(8, rect.left)}px` });
    box = sheet.getBoundingClientRect();
  }
  if (box.bottom > window.innerHeight - 8 && rect.top - box.height - 6 >= 8) sheet.style.top = `${rect.top - box.height - 6}px`;
  setTimeout(() => document.addEventListener('pointerdown', outside, true));
  document.addEventListener('keydown', onKey, true);
  window.addEventListener('hashchange', onRoute);
  const checked = items.findIndex((item) => item.checked);
  focusAt(checked === -1 ? 0 : checked);
  return { close };
}

// --- toasts (design 7a: announced) -----------------------------------------------------

// Mounted once: screen readers announce what is written into a region that already exists.
const politeRegion = h('div.sr-live.sr-only', { role: 'status', 'aria-live': 'polite', 'aria-atomic': 'true' });
document.body.append(politeRegion);

/** Say something to screen readers without showing it (job finished, branch switched). */
export function announce(text) {
  politeRegion.textContent = '';
  // A fresh text node after a tick, so repeating the same words is announced again.
  setTimeout(() => { politeRegion.textContent = text; }, 30);
}

/**
 * A short message under the header. Plain toasts are announced politely and fade out.
 * `error` toasts are alerts; with an `action` ({label, onclick}) they stay until dismissed.
 * Timers pause while the toast is hovered or focused.
 */
export function toast(text, { error = false, action = null } = {}) {
  document.querySelectorAll('.toast').forEach((old) => old.remove());
  const el = h('div.toast', {
    class: error ? 'alert' : '',
    role: error ? 'alert' : null,
    'aria-hidden': error ? null : 'true',
  }, h('span', text),
  action && h('button.btn-line', {
    type: 'button', onclick: () => { dismiss(); action.onclick(); },
  }, action.label),
  action && h('button.att-x', { type: 'button', title: 'Dismiss', 'aria-label': 'Dismiss', onclick: () => dismiss() }, icon('x', 13)));
  if (!error) announce(text);
  document.body.append(el);
  let timer = null;
  let gone = false;
  const dismiss = () => {
    if (gone) return;
    gone = true;
    clearTimeout(timer);
    el.classList.add('out');
    setTimeout(() => el.remove(), 400);
  };
  const arm = () => {
    clearTimeout(timer);
    if (!action) timer = setTimeout(dismiss, 3200);
  };
  const hold = () => clearTimeout(timer);
  el.addEventListener('pointerenter', hold);
  el.addEventListener('pointerleave', () => { if (!el.contains(document.activeElement)) arm(); });
  el.addEventListener('focusin', hold);
  el.addEventListener('focusout', (e) => { if (!el.contains(e.relatedTarget)) arm(); });
  arm();
  return { dismiss };
}

/**
 * Why the server wouldn't start a turn (a send, an edit & branch, a retry) as {text, action}.
 * Only a 409 that names the running turn (turn_id) means one is running here. Any other
 * refusal is said the way the server put it, such as the conversation's agent not being the
 * one its engine is set to run, which offers that agent's card (its Use on switches the engine).
 */
export function turnRefusal(err, { running = 'A turn is already running here.' } = {}) {
  const problem = err.problem ?? {};
  if (err.status === 409 && problem.turn_id) return { text: running, action: null, running: true };
  const agent = agentById(problem.agent_id); // a linked instance's agents aren't known here
  const action = agent && { label: 'Open agent', onclick: () => { location.hash = `#/agents/${agent.id}`; } };
  return { text: err.message || 'Something went wrong.', action, running: false };
}

/** turnRefusal as an error toast. onRunning: where "Show" goes when a turn is running. */
export function toastRefusal(err, { onRunning = null } = {}) {
  const { text, action, running } = turnRefusal(err);
  toast(text, { error: true, action: action ?? (running && onRunning ? { label: 'Show', onclick: onRunning } : null) });
}
