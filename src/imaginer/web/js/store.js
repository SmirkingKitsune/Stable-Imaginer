// Client state: the gallery, loaded conversations with their live turns, drafts and the
// quick options. Views subscribe to topics and re-render from this state:
//   'backends'  engine list and health
//   'gallery'   the conversation list, from this server and every linked instance
//   'turns'     any turn's running state or job progress (gallery tiles)
//   `conv:<id>` anything in one conversation
//   'loras'     the LoRA library (display names, weights, words, compatibility, pins)
//
// A conversation's messages form a tree (parent_id): edits and retried tool calls are
// siblings. Each conversation shows one path through it, see pathOf().

import { api } from './api.js';
import { createBackendRequests } from './backend-requests.js';
import { announce } from './chrome.js';
import { titleFrom } from './format.js';
import { createGalleryPager } from './gallery-pager.js';
import { createJobState } from './job-state.js';
import { loraNamesIn, renameMentions, uploadRef } from './mentions.js';
import { baseOf, linkOf, place } from './origin.js';
import { createPromptDraft } from './prompt-draft.js';
import { createTurn } from './turn.js';

// --- topics ---------------------------------------------------------------------

const listeners = new Map();
const pending = new Set();
let scheduled = false;

export function on(topic, fn) {
  if (!listeners.has(topic)) listeners.set(topic, new Set());
  listeners.get(topic).add(fn);
  return () => listeners.get(topic)?.delete(fn);
}

export function emit(...topics) {
  topics.forEach((t) => pending.add(t));
  if (scheduled) return;
  scheduled = true;
  // Normally the next frame renders. Frames are paused in background tabs and some
  // embedded views, so a timer makes sure the page is current when it's shown again.
  requestAnimationFrame(flush);
  setTimeout(flush, 100);
}

function flush() {
  if (!scheduled) return;
  scheduled = false;
  const now = [...pending];
  pending.clear();
  for (const topic of now) for (const fn of [...(listeners.get(topic) ?? [])]) fn();
}

const deletedConversations = new Set();
export const isConversationDeleted = (id) => deletedConversations.has(id);

const galleryPager = createGalleryPager({
  fetchPage: fetchGalleryPage,
  includeItem: (item) => !isConversationDeleted(item.id),
  onChange: () => emit('gallery'),
  onPage(page, visible) {
    for (const c of page) place(c.id, c.origin?.link_id);
    for (const c of visible) if (c.turn_running) watchTurn(c.id);
  },
  onError: (error) => { if (error.status === 0) connectionLost(); },
});

export const state = {
  backends: [],
  get gallery() { return galleryPager.state; },
  convs: new Map(),
  conn: { status: 'online' }, // see connection(), below
};

// --- engines --------------------------------------------------------------------

let localLorasSig = null;
const backendRequests = createBackendRequests({
  onList(list, base) {
    state.backends = list;
    if (!base) {
      const sig = JSON.stringify(list.map((b) => [b.name, b.model, b.available_loras]));
      if (localLorasSig !== null && sig !== localLorasSig) loadLoras();
      localLorasSig = sig;
    }
    emit('backends');
  },
  onError(error, base) {
    const linkUnreachable = base && error.code === 'engine_unavailable' && error.problem?.link;
    if (error.status === 0 || linkUnreachable) return false;
    state.backends = [];
    emit('backends');
    return true;
  },
});

/** Show the backends behind `base` ('' for this server's) from now on. */
export function backendsFrom(base) {
  if (!backendRequests.select(base)) return;
  state.backends = [];
  emit('backends');
  void loadBackends();
}

export async function loadBackends() {
  const result = await backendRequests.load();
  if (result?.selection !== backendRequests.selection) return;
  if (!result.reachable) connectionLost();
  // A poll can find the active instance again after retries ran out.
  else if (result.loaded && state.conn.status === 'offline' && !looping) {
    void reconnectLoop({ reachable: result.selection });
  }
}

export const defaultBackend = (task) => state.backends.find((b) => b.default_for.includes(task));

// --- the LoRA library -------------------------------------------------------------

let library = null; // GET /v1/loras
let libraryIndex = new Map(); // `${engine}\n${path}` -> {item, use}
let libraryLoad = null;

/** Load (or reload) the library. Resolves with it; a failure keeps the last one. */
export function loadLoras({ fresh = false } = {}) {
  if (fresh && libraryLoad) return libraryLoad.then(() => loadLoras());
  libraryLoad ??= api.loras().then((lib) => {
    library = lib;
    libraryIndex = new Map();
    for (const item of lib.items) for (const use of item.engines) libraryIndex.set(`${use.engine}\n${use.path}`, { item, use });
    emit('loras');
    return lib;
  }, () => library).finally(() => { libraryLoad = null; });
  return libraryLoad;
}

export const loraLibrary = () => library;

/** What the library knows of a LoRA engine lists as path: {item, use}, or null (the
 * library isn't loaded, or the engine lives on a linked instance whose LoRAs these are). */
export function libraryLora(engine, path) {
  if (backendRequests.base) return null;
  return libraryIndex.get(`${engine}\n${path}`) ?? null;
}

// --- the model library -----------------------------------------------------------

let models = null; // GET /v1/models
let modelsLoad = null;

/** Load (or reload) the model library. Resolves with it; a failure keeps the last one. */
export function loadModels() {
  modelsLoad ??= api.models().then((lib) => {
    models = lib;
    emit('models');
    return lib;
  }, () => models).finally(() => { modelsLoad = null; });
  return modelsLoad;
}

export const modelLibrary = () => models;

// --- agents ------------------------------------------------------------------------
// A chat model plus a persona: name, system prompt, portrait. Assistant messages name the
// agent that wrote them (message.agent); a conversation remembers its agent
// (info.metadata.agent). Linked instances' agents aren't known here.

let agents = null; // GET /v1/agents
let agentsLoad = null;

/** Load (or reload) the agents. Resolves with them; a failure keeps the last list. */
export function loadAgents() {
  agentsLoad ??= api.agents().then((lib) => {
    agents = lib;
    emit('agents');
    return lib;
  }, () => agents).finally(() => { agentsLoad = null; });
  return agentsLoad;
}

export const agentLibrary = () => agents;
export const agentById = (id) => (id && agents?.items.find((a) => a.id === id)) || null;
/** The agent new prompts go to. */
export const defaultAgent = () => agentById(agents?.default);

/** The agent a conversation talks to: its own, else the default one (this server's only). */
export function agentOf(c) {
  if (!c || baseOf(c.id)) return null;
  return agentById(c.info?.metadata?.agent) ?? defaultAgent();
}

/** The agent that wrote an assistant message, if it is known here. */
export function agentOfMessage(c, m) {
  if (!c || baseOf(c.id)) return null;
  return agentById(m?.agent) ?? null;
}

// Where the user was working (a conversation, or the gallery) before opening a settings
// screen: those screens' Back goes there, and so does "Use in next prompt" in the library,
// however many cards were opened in between.
let workPlace = '#/';
let workDraft = 'new';
export function notePlace(hash, draftKey = 'new') {
  workPlace = hash || '#/';
  workDraft = draftKey || 'new';
}
export const lastPlace = () => workPlace;
/** The draft the place the user was working in writes: a conversation's id, or 'new'. */
export const placeDraft = () => workDraft;

/**
 * Put artifact library images into a draft ("Use in next prompt", the bar's library
 * picker). One the conversation already has goes in as that artifact; any other is copied
 * into the conversation when the message is sent (store.send), and named "@lib-…" in the
 * text until then. Returns how many were added (an image already there is skipped).
 */
export function addLibraryToDraft(key, items, { max = Infinity } = {}) {
  const d = draft(key);
  const here = key === 'new' ? null : state.convs.get(key);
  const taken = new Set(d.attachments.map((a) => a.artifact?.label ?? a.ref));
  const sha = (a) => a.artifact?.sha256 ?? a.library?.sha256;
  let added = 0;
  for (const item of items) {
    if (d.attachments.length >= max) break;
    if (d.attachments.some((a) => sha(a) === item.sha256)) continue;
    const own = here && item.live && item.conversation_id === key ? here.artifacts.get(item.id) : null;
    if (own) {
      d.attachments.push({ artifact: own });
    } else {
      const ref = uploadRef(`lib-${item.label ?? 'image'}`, taken);
      taken.add(ref);
      d.attachments.push({ library: item, ref });
    }
    added += 1;
  }
  if (added) emit(`draft:${key}`);
  return added;
}

// LoRAs to put in the next prompt bar that opens ("Use in next prompt" in the library).
let queued = [];
export function queueLoras(loras) { queued = loras.slice(); }
export function takeQueuedLoras() {
  const out = queued;
  queued = [];
  return out;
}
export const imageBackends = () => state.backends.filter((b) => b.kind === 'image' && b.enabled);

/**
 * What the turns this page follows have the shown backends doing, by name: an image job
 * running ('generating', with its progress 0..1) or waiting ('queued'), and otherwise the
 * chat model ('writing': answering, calling a tool or checking an image).
 */
export function backendWork() {
  const work = new Map();
  for (const c of state.convs.values()) {
    if (!c.turn?.running || baseOf(c.id) !== backendRequests.base) continue;
    const live = [...c.jobs.values()].filter((j) => j.status === 'running' || j.status === 'queued');
    for (const j of live) {
      if (work.get(j.backend)?.word === 'generating') continue;
      if (j.progress?.phase === 'loading') work.set(j.backend, { word: 'loading' }); // an edit card swap
      else work.set(j.backend, j.status === 'queued' ? { word: 'queued' } : { word: 'generating', progress: jobProgress(j) });
    }
    const chat = defaultBackend('chat')?.name;
    if (!live.length && chat) work.set(chat, { word: 'writing' });
  }
  return work;
}

// --- connection (design 4a/4b) ----------------------------------------------------
// One recovery loop for the whole page. A dropped turn stream or a failed engine poll
// starts it; it probes the server with backoff and, once back, re-attaches every turn
// that lost its stream from its last event id. Turns keep running on the server.
//
//   status  'online' | 'reconnecting' (attempt n of max, next try at nextAt)
//           | 'offline' (retries exhausted) | 'restored' (back, shown for 3 s)

const BACKOFF_S = [1, 2, 4, 8, 16];
const RESTORED_MS = 3000;
const resumeQueue = new Set(); // conversations whose turn stream must be re-attached
let wake = null; // resolves the current backoff wait early ("Retry now")
let looping = false;

export const connection = () => state.conn;
export const offline = () => state.conn.status === 'reconnecting' || state.conn.status === 'offline';

function setConn(patch) {
  state.conn = { ...state.conn, ...patch };
  emit('conn', 'backends', 'turns');
  for (const id of resumeQueue) emit(`conv:${id}`);
}

/** Something could not reach the server. c: a conversation whose turn stream dropped. */
export function connectionLost(c = null) {
  if (c) resumeQueue.add(c.id);
  if (looping) {
    if (c) emit(`conv:${c.id}`);
    return;
  }
  const lastEvent = c?.turn ? { lastEventId: c.turn.lastEventId, lastEventAt: c.turn.lastEventAt ?? Date.now() } : {};
  state.conn = { status: 'reconnecting', attempt: 0, max: BACKOFF_S.length, startedAt: Date.now(), ...lastEvent };
  reconnectLoop();
}

/** Skip the rest of the current wait, or start over once retries ran out. */
export function reconnectNow() {
  if (wake) wake();
  else if (!looping) {
    state.conn = { ...state.conn, status: 'reconnecting', attempt: 0, startedAt: Date.now() };
    reconnectLoop();
  }
}

async function reconnectLoop({ reachable = null } = {}) {
  looping = true;
  try {
    if (reachable && await restored(reachable)) return;
    for (let i = 0; i < BACKOFF_S.length; i += 1) {
      setConn({ status: 'reconnecting', attempt: i + 1, nextAt: Date.now() + BACKOFF_S[i] * 1000 });
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, BACKOFF_S[i] * 1000);
        wake = () => { clearTimeout(timer); resolve(); };
      });
      wake = null;
      setConn({ nextAt: null });
      const probe = await backendRequests.probe();
      if (probe.reachable && await restored(probe.selection)) return;
    }
    setConn({ status: 'offline', nextAt: null, gaveUpAt: Date.now() });
  } finally {
    looping = false;
    wake = null;
  }
}

async function restored(selection) {
  if (selection !== backendRequests.selection) return false;
  const from = state.conn.lastEventId ?? null;
  setConn({ status: 'restored', resumedFrom: from, caughtUp: 0, at: Date.now() });
  await Promise.all([...resumeQueue].map((id) => state.convs.get(id)?.turn.resume()));
  if (selection !== backendRequests.selection || resumeQueue.size) return false;
  void loadGallery({ fresh: true });
  const at = state.conn.at;
  setTimeout(() => {
    if (state.conn.status === 'restored' && state.conn.at === at) setConn({ status: 'online' });
  }, RESTORED_MS);
  return true;
}

/** Throw away what is loaded for a conversation and read it again from the server. */
export async function reloadConversation(id) {
  const c = state.convs.get(id);
  if (c) {
    c.turn.reset();
    c.loaded = false;
    c.messages.clear();
    c.artifacts.clear();
    c.jobs.clear();
    c.rev += 1;
  }
  try {
    await ensureLoaded(id);
    if (state.conn.status === 'offline' && !resumeQueue.size) setConn({ status: 'online' });
  } catch (err) {
    if (err.status === 0) connectionLost();
    throw err;
  }
}

// --- gallery --------------------------------------------------------------------

export const { setArchived, load: loadGallery } = galleryPager;

async function fetchGalleryPage(options) {
  const revision = ++metadataRevision;
  const page = await api.gallery(options);
  if (options.signal.aborted) return page;
  const items = page.items.map((summary) => {
    const { id, title, created_at, updated_at, archived_at, metadata } = summary;
    const c = state.convs.get(id);
    if (!c) return summary;
    const info = applyConversationInfo(c, { id, title, created_at, updated_at, archived_at, metadata }, revision);
    return { ...summary, ...info };
  });
  return { ...page, items };
}

function patchGalleryItem(id, fn) {
  const item = state.gallery.items.find((c) => c.id === id);
  if (item) {
    fn(item);
    emit('gallery');
  }
}

function forgetGalleryItem(id) {
  if (!state.gallery.items.some((item) => item.id === id)) return;
  state.gallery.items = state.gallery.items.filter((c) => c.id !== id);
  emit('gallery');
}

// --- conversations --------------------------------------------------------------

let metadataRevision = 0;

/** Publish one metadata snapshot to the chat and any loaded gallery tile. */
function applyConversationInfo(c, info, revision) {
  if (state.convs.get(c.id) !== c || revision < c.infoRevision) return c.info;
  c.infoRevision = revision;
  c.info = info;
  if (Boolean(info.archived_at) === state.gallery.archived) {
    patchGalleryItem(c.id, (item) => Object.assign(item, info));
  } else {
    forgetGalleryItem(c.id);
  }
  emit(`conv:${c.id}`);
  return info;
}

function conv(id) {
  let c = state.convs.get(id);
  if (!c) {
    const jobState = createJobState({
      requestCancel: (jobId) => api.cancelJob(jobId, id),
      onCancelChange: (updated) => {
        emit(`conv:${id}`);
        if (updated) emit('turns');
      },
    });
    c = {
      id, info: null, infoRevision: 0, infoWrites: Promise.resolve(),
      messages: new Map(), artifacts: new Map(), jobs: jobState.items, jobState,
      attachmentUploads: new WeakMap(),
      lineage: new Map(), loading: null, loaded: false, missing: false,
      error: null, // the last turn's error event, if it failed
      branches: [], // from the server: names, counts, forks
      sel: null, // the message whose newest branch is shown; null = the latest branch
      branchSelection: 0, // explicit selections, independent of the turn's automatic selection
      rev: 0, // bumped when messages are added or replaced, for the tree cache
      tree: null,
      branchesLoading: null, branchesStale: false,
    };
    c.turn = createTurn(id, {
      onStart: () => { c.error = null; },
      onChange: () => {
        if (!c.turn.waiting) resumeQueue.delete(id);
        emit(`conv:${id}`, 'turns');
      },
      onEvent: (type, data, selectBranch) => applyTurnEvent(c, type, data, selectBranch),
      onReplay: () => {
        if (state.conn.status !== 'restored') return;
        state.conn = { ...state.conn, caughtUp: (state.conn.caughtUp ?? 0) + 1 };
        emit('conn');
      },
      onDisconnect: () => connectionLost(c),
      onFinish: (terminal, isCurrent) => finishTurn(c, terminal, isCurrent),
    });
    state.convs.set(id, c);
  }
  return c;
}

export const getConv = (id) => state.convs.get(id) ?? null;

/** Load a conversation fully, then attach to its running turn, if any. */
export function ensureLoaded(id) {
  const c = conv(id);
  if (c.loaded) return Promise.resolve(c);
  if (c.loading) return c.loading;
  const revision = ++metadataRevision;
  const observedJobs = c.jobState.observe();
  c.loading = (async () => {
    try {
      const [info, messages, artifacts, jobs, turn, branches] = await Promise.all([
        api.conversation(id), api.messages(id), api.artifacts(id), api.jobs(id), api.turn(id),
        api.branches(id),
      ]);
      applyConversationInfo(c, info, revision);
      c.branches = branches;
      for (const m of messages) if (!c.messages.has(m.id) || !c.turn?.running) c.messages.set(m.id, m);
      c.rev += 1;
      for (const a of artifacts) c.artifacts.set(a.id, a);
      c.jobState.applySnapshot(jobs, observedJobs);
      c.loaded = true;
      // A gallery watcher may already be applying events while this snapshot is fetched.
      if (turn?.running) c.turn.watch();
      return c;
    } catch (err) {
      if (err.status === 404) c.missing = true;
      throw err;
    } finally {
      c.loading = null;
      emit(`conv:${id}`);
    }
  })();
  return c.loading;
}

export const images = (c) =>
  [...c.artifacts.values()].filter((a) => a.kind === 'image').sort((a, b) => (a.id < b.id ? -1 : 1));

export const byLabel = (c, label) => [...c.artifacts.values()].find((a) => a.label === label) ?? null;

export const orderedMessages = (c) => [...c.messages.values()].sort((a, b) => a.seq - b.seq);

// --- branches -------------------------------------------------------------------

function treeOf(c) {
  if (c.tree?.rev === c.rev) return c.tree;
  const ordered = orderedMessages(c);
  const children = new Map(); // parent id ('' for first messages) -> children, oldest first
  const attachedBy = new Map(); // artifact id -> the first message attaching it
  for (const m of ordered) {
    const key = m.parent_id ?? '';
    if (!children.has(key)) children.set(key, []);
    children.get(key).push(m);
    for (const aid of m.attachments) if (!attachedBy.has(aid)) attachedBy.set(aid, m);
  }
  // The newest leaf under every message: walking up from the newest messages first, the
  // first leaf to reach a message is the newest one below it.
  const newest = new Map();
  for (let i = ordered.length - 1; i >= 0; i -= 1) {
    const leaf = ordered[i];
    for (let m = leaf; m && !newest.has(m.id); m = c.messages.get(m.parent_id)) newest.set(m.id, leaf);
  }
  c.tree = { rev: c.rev, ordered, children, attachedBy, newest };
  return c.tree;
}

/** The messages shown, oldest first: the path to the newest leaf under the selection. */
export function pathOf(c) {
  const t = treeOf(c);
  const anchor = c.sel ? t.newest.get(c.sel) : null;
  const path = [];
  for (let m = anchor ?? t.ordered[t.ordered.length - 1]; m; m = c.messages.get(m.parent_id)) path.push(m);
  return path.reverse();
}

export const leafOf = (c) => pathOf(c).at(-1) ?? null;

/** m and its alternatives at the fork, oldest first: edits of a user message, or attempts
 * at one tool call. */
export function siblingsOf(c, m) {
  return (treeOf(c).children.get(m.parent_id ?? '') ?? [])
    .filter((s) => s.role === m.role && (m.role !== 'tool' || s.tool_call_id === m.tool_call_id));
}

/** Show the newest branch through this message. */
export function select(c, messageId) {
  c.sel = messageId;
  c.branchSelection += 1;
  emit(`conv:${c.id}`);
}

/** The server's branch whose leaf is the newest one under this message. */
export function branchAt(c, messageId) {
  const leaf = treeOf(c).newest.get(messageId);
  return c.branches.find((b) => b.leaf_id === leaf?.id) ?? null;
}

/** The branch shown. While a turn extends it, the list may still name its previous leaf. */
export function currentBranch(c) {
  const path = pathOf(c);
  const leaf = path.at(-1);
  if (!leaf) return null;
  const exact = branchAt(c, leaf.id);
  if (exact) return exact;
  const ids = new Set(path.map((m) => m.id));
  return c.branches.find((b) => ids.has(b.leaf_id)) ?? null;
}

/** The message that brought an artifact into the conversation (upload or tool result). */
export const attacherOf = (c, artifactId) => treeOf(c).attachedBy.get(artifactId) ?? null;

/** Artifact ids attached somewhere on the shown path. */
export const onPath = (c) => new Set(pathOf(c).flatMap((m) => m.attachments));

function loadBranches(c) {
  if (c.branchesLoading) {
    c.branchesStale = true;
    return;
  }
  c.branchesLoading = api.branches(c.id).then((list) => { c.branches = list; }, () => {}).finally(() => {
    c.branchesLoading = null;
    emit(`conv:${c.id}`);
    if (c.branchesStale) {
      c.branchesStale = false;
      loadBranches(c);
    }
  });
}

export function lineageOf(c, artifactId) {
  const cached = c.lineage.get(artifactId);
  if (cached) return cached;

  const request = api.lineage(artifactId, c.id).catch(() => {
    if (c.lineage.get(artifactId) === request) c.lineage.delete(artifactId);
    return null;
  });
  c.lineage.set(artifactId, request);
  return request;
}

function updateConversationInfo(id, patch) {
  const c = conv(id);
  const saved = c.infoWrites.then(async () => {
    const info = await api.updateConversation(id, patch);
    // A successful write supersedes every read that started before it finished.
    applyConversationInfo(c, info, ++metadataRevision);
  });
  c.infoWrites = saved.catch(() => {});
  return saved;
}

export const rename = (id, title) => updateConversationInfo(id, { title: title || null });

export const setArchivedFlag = (id, archived) => updateConversationInfo(id, { archived });

function discardConversation(id) {
  state.convs.get(id)?.turn.reset();
  state.convs.delete(id);
  forgetGalleryItem(id);
}

export async function remove(id) {
  await api.deleteConversation(id);
  deletedConversations.add(id);
  discardConversation(id);
  emit('gallery'); // Search may be showing a result that was never in the gallery list.
}

// --- turns ----------------------------------------------------------------------

export const running = (id) => !!state.convs.get(id)?.turn?.running;

/** Progress of the turn's newest unfinished job as 0..1, or null if none. */
export function progressOf(id) {
  const c = state.convs.get(id);
  if (!c?.turn?.running) return null;
  const live = [...c.jobs.values()].filter((j) => j.status === 'running' || j.status === 'queued');
  const job = live[live.length - 1];
  return job ? jobProgress(job) ?? 0 : null;
}

/** A job's progress over all its images as 0..1, or null before it reports steps. */
function jobProgress(job) {
  const p = job.progress;
  if (!p?.total_steps) return null;
  return Math.min(1, ((p.image ?? 1) - 1 + p.step / p.total_steps) / (p.images ?? 1));
}

/** A draft retains the same attachment objects when a message is refused. */
async function artifactForAttachment(c, attachment) {
  if (attachment.artifact) return attachment.artifact;
  const link = linkOf(c.id);
  const saved = c.attachmentUploads.get(attachment);
  const cached = saved?.link === link ? c.artifacts.get(saved.id) : null;
  if (cached) return cached;

  const artifact = attachment.library
    ? await api.importImage(c.id, attachment.library.ref, link)
    : await api.upload(c.id, attachment.file);
  c.attachmentUploads.set(attachment, { link, id: artifact.id });
  return artifact;
}

/**
 * Send a message: create the conversation first if there is none (cid = null), upload
 * new files, then start the turn. Resolves with the conversation id once the server has
 * accepted the turn; the turn then streams in the background. A brand-new conversation
 * whose first message is refused is deleted again, so a failed send leaves nothing behind.
 * The message continues the branch shown when Send starts, or with editOf replaces that message.
 * mode and qa (the prompt mode and the quality check) are sent as given; null leaves them
 * to the server's defaults.
 */
export async function send(cid, { text, attachments, options, mode = null, qa = null, editOf = null }) {
  const fresh = !cid;
  const open = fresh ? null : getConv(cid);
  const c = fresh ? adopt(await api.createConversation(titleFrom(loraNamesIn(text))))
    : open?.loaded ? open : await ensureLoaded(cid);
  const parentId = editOf ? null : leafOf(c)?.id;
  const branchSelection = c.branchSelection;
  try {
    const ids = [];
    const labelled = new Map(); // an upload's (or library image's) "@name" -> the label it got
    for (const att of attachments) {
      const artifact = await artifactForAttachment(c, att);
      c.artifacts.set(artifact.id, artifact);
      if (!ids.includes(artifact.id)) ids.push(artifact.id); // an import can be one it has
      if (att.ref && att.ref !== artifact.label) labelled.set(att.ref, artifact.label);
    }
    const body = { content: renameMentions(text, labelled), attachments: ids };
    if (options?.mask && labelled.has(options.mask)) options = { ...options, mask: labelled.get(options.mask) };
    if (options && Object.keys(options).length) body.image_options = options;
    if (mode && mode !== 'chat') body.mode = mode;
    if (qa != null) body.qa = qa;
    if (editOf) body.edit_of = editOf;
    else if (parentId) body.parent_id = parentId;
    await c.turn.start((signal) => api.postMessage(c.id, body, signal), () => c.branchSelection === branchSelection);
  } catch (err) {
    if (fresh) {
      discardConversation(c.id);
      void remove(c.id).catch(() => {});
    }
    throw err;
  }
  return c.id;
}

const pendingAgentChats = new Set();

export const agentChatPending = (id) => pendingAgentChats.has(id);

export async function createAgentChat(id) {
  if (pendingAgentChats.has(id)) return null;
  pendingAgentChats.add(id);
  emit(`agent-chat:${id}`);
  try {
    return adopt(await api.createConversationWith(null, id)).id;
  } finally {
    pendingAgentChats.delete(id);
    emit(`agent-chat:${id}`);
  }
}

function adopt(info) {
  const c = conv(info.id);
  applyConversationInfo(c, info, ++metadataRevision);
  c.loaded = true;
  if (!state.gallery.archived && !state.gallery.items.some((item) => item.id === c.id)) {
    state.gallery.items.unshift({ ...info, image_count: 0, cover: null, turn_running: false });
    emit('gallery');
  }
  return c;
}

/** Retry a tool result and follow the new attempt while the original selection still owns it. */
export function retry(c, toolMessageId, canFollow = () => true) {
  const branchSelection = c.branchSelection;
  return c.turn.start((signal) => api.retry(c.id, toolMessageId, signal),
    () => c.branchSelection === branchSelection && canFollow());
}

/** Watch a turn started elsewhere (another tab, before a reload) for gallery progress. */
export function watchTurn(id) {
  conv(id).turn.watch();
}

/** The turn's stream is down and waiting for the connection to come back. */
export const stale = (id) => resumeQueue.has(id) && offline();

async function refreshTurn(c, isCurrent) {
  try {
    const observedJobs = c.jobState.observe();
    const [messages, artifacts, jobs] = await Promise.all([
      api.messages(c.id), api.artifacts(c.id), api.jobs(c.id),
    ]);
    if (!isCurrent()) return;
    for (const m of messages) c.messages.set(m.id, m);
    c.rev += 1;
    loadBranches(c);
    for (const a of artifacts) c.artifacts.set(a.id, a);
    c.jobState.applySnapshot(jobs, observedJobs);
    emit(`conv:${c.id}`);
  } catch {
    // A later reload can reconcile the snapshot if the server went away again.
  }
}

function finishTurn(c, terminal, isCurrent) {
  if (terminal) {
    if (terminal.type === 'error') c.error = terminal.data;
    loadBranches(c);
  } else {
    void refreshTurn(c, isCurrent);
  }
  // Its agent may have a new portrait, and has one more turn.
  if (!baseOf(c.id)) loadAgents();
  patchGalleryItem(c.id, (item) => { item.turn_running = false; });
  const revision = ++metadataRevision;
  api.conversation(c.id).then((info) => {
    if (isCurrent()) applyConversationInfo(c, info, revision);
  }, () => {});
}

function applyTurnEvent(c, type, data, selectBranch) {
  let selected = false;
  switch (type) {
    case 'message': {
      const m = { ...data.message };
      if (m.status === 'streaming' && m.role === 'assistant') {
        m.content_text ??= '';
        m.reasoning_text ??= '';
      }
      const isNew = !c.messages.has(m.id);
      c.messages.set(m.id, m);
      c.rev += 1;
      if (isNew && selectBranch) {
        c.sel = m.id;
        selected = true;
      }
      loadBranches(c);
      break;
    }
    case 'delta': {
      const m = c.messages.get(data.message_id);
      if (!m) break;
      if (data.content) m.content_text = (m.content_text ?? '') + data.content;
      if (data.reasoning) m.reasoning_text = (m.reasoning_text ?? '') + data.reasoning;
      break;
    }
    case 'job_update': {
      const before = c.jobs.get(data.job.id)?.status;
      if (!c.jobState.apply(data.job)) break;
      if (data.job.status === 'succeeded' && before && before !== 'succeeded') {
        announce(`${data.job.outputs.length === 1 ? 'Image' : `${data.job.outputs.length} images`} ready`);
      }
      emit('turns');
      break;
    }
    case 'artifact_created': {
      const a = data.artifact;
      const isNew = !c.artifacts.has(a.id);
      c.artifacts.set(a.id, a);
      if (isNew && a.kind === 'image') {
        patchGalleryItem(c.id, (item) => {
          item.image_count += 1;
          item.cover = a;
        });
      }
      loadBranches(c);
      break;
    }
    default:
      break;
  }
  emit(`conv:${c.id}`);
  return selected;
}

export async function stop(id) {
  await api.cancelTurn(id);
}

export const cancelJob = (c, jobId) => c.jobState.cancel(jobId);
export const isJobCancelling = (c, jobId) => c.jobState.isCancelling(jobId);

// --- drafts and quick options ---------------------------------------------------

const drafts = new Map(); // conversation id, or 'new' for the gallery bar

export function draft(key) {
  if (!drafts.has(key)) drafts.set(key, createPromptDraft(() => emit(`draft:${key}`)));
  return drafts.get(key);
}

const OPTIONS_KEY = 'imaginer.imageOptions';

/** {aspect_ratio, n, seedFixed, seed, backend, sizeExact, width, height, steps, cfg_scale,
 * negative, transparent, preset, loras, mode, qa}; null fields mean "let the model (or the
 * backend) decide". preset names one of the image backend's presets (its LoRAs and sampler
 * settings); loras ([{path, weight}], paths as the backend lists them) go on top of it;
 * mode is the prompt mode (chat, raw, interpret, curate) and qa the quality check. */
export const options = (() => {
  const base = {
    aspect_ratio: null, n: null, seedFixed: false, seed: 41207, backend: null,
    sizeExact: false, width: 1184, height: 888, steps: null, cfg_scale: null, negative: '', transparent: false,
    preset: null, loras: [], mode: 'chat', qa: true,
  };
  try {
    return { ...base, ...JSON.parse(localStorage.getItem(OPTIONS_KEY) || '{}') };
  } catch {
    return base;
  }
})();

/** quiet: store without re-rendering, e.g. while a text field is being typed in. */
export function setOption(patch, { quiet = false } = {}) {
  Object.assign(options, patch);
  try {
    localStorage.setItem(OPTIONS_KEY, JSON.stringify(options));
  } catch {
    // Not persisted in private mode; still applies to this page.
  }
  if (!quiet) emit('options');
}

/** The image_options body for a message: only what the user actually pinned. */
export function requestOptions() {
  const out = {};
  if (options.sizeExact && options.width && options.height) {
    out.width = options.width;
    out.height = options.height;
  } else if (options.aspect_ratio) out.aspect_ratio = options.aspect_ratio;
  if (options.n) out.n = options.n;
  if (options.seedFixed && Number.isInteger(options.seed)) out.seed = options.seed;
  if (options.steps) out.steps = options.steps;
  if (options.cfg_scale != null) out.cfg_scale = options.cfg_scale;
  if (options.negative.trim()) out.negative_prompt = options.negative.trim();
  if (options.transparent && imageEngine()?.capabilities.includes('rgba')) out.transparent = true;
  const preset = imagePreset();
  if (preset) out.preset = preset.name;
  const loras = imageLoras();
  if (loras.length) out.loras = loras.map(({ path, weight }) => ({ path, weight }));
  const backend = options.backend && imageBackends().find((b) => b.name === options.backend);
  if (backend && !backend.default_for.includes('t2i')) out.backend = backend.name;
  return out;
}

/** The image backend the next message will use. */
export const imageEngine = () =>
  (options.backend && imageBackends().find((b) => b.name === options.backend)) || defaultBackend('t2i') || null;

/** The image backend an edit in the next message will use (the edit route, unless a
 * backend is picked). */
export const editEngine = () =>
  (options.backend && imageBackends().find((b) => b.name === options.backend)) || defaultBackend('edit') || null;

/** How the next message's edits are made (BackendInfo.edit): the edit card's presets, how
 * many images an edit takes and whether it takes a mask. null when nothing edits. */
export const editInfo = () => editEngine()?.edit ?? null;

/** A Mask button's tooltip: which card a masked edit runs when the edit card takes no mask
 * (FLUX.1 Kontext) and the engine's model card does (Qwen-Image-2.1). */
export const maskHint = (edit, text) =>
  edit?.mask_card_name ? `${text} (masked edits run ${edit.mask_card_name})` : text;

/** "one image", "3 images". */
const imagesWord = (n) => (n === 1 ? 'one image' : `${n} images`);

/** A reference button's tooltip: which card an edit with more images than the edit card
 * takes runs (FLUX.1 Kontext takes one; Qwen-Image-2.1 on the model card up to ten). */
export const refsHint = (edit, text) =>
  edit?.refs_card_name
    ? `${text} (edits of more than ${imagesWord(edit.card_max_ref_images)} run ${edit.refs_card_name})`
    : text;

/** Whether an edit of ``inputs`` images (a mask counts as one) runs the engine's model card
 * rather than its edit card, which takes fewer. */
export const runsRefsCard = (edit, inputs) =>
  Boolean(edit?.refs_card_name) && inputs > (edit.card_max_ref_images ?? Infinity);

/** The picked preset, if the image backend the next message will use has it, for making
 * images or (an edit card's) for edits. */
export const imagePreset = () => {
  if (!options.preset) return null;
  const find = (list) => list?.find((p) => p.name === options.preset);
  const own = find(imageEngine()?.image_presets);
  if (own) return own;
  const edit = editInfo();
  const forEdits = edit?.card ? find(edit.image_presets) : null;
  return forEdits ? { ...forEdits, edits: edit.card_name ?? 'the edit card' } : null;
};

/** The picked LoRAs the image backend the next message will use lists (others wait, picked,
 * for a backend that has them). */
export function imageLoras() {
  const listed = new Set(imageEngine()?.available_loras ?? []);
  return (Array.isArray(options.loras) ? options.loras : []).filter((l) => listed.has(l.path));
}
