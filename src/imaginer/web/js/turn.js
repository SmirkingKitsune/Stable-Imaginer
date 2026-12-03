import { api, readEvents } from './api.js';

/** Own one conversation's stream, replay cursor and recovery. The store applies its events. */
export function createTurn(id, { onStart, onChange, onEvent, onReplay, onDisconnect, onFinish }) {
  let current = null;
  const pendingStarts = new Set();
  const isRunning = (stream) => current === stream && stream.running;

  function replace({
    controller = new AbortController(), lastEventId = 0, lastEventAt = Date.now(),
    shouldFollowBranch = null, counting = false,
  } = {}) {
    const previous = current;
    const stream = { controller, lastEventId, lastEventAt, shouldFollowBranch, counting, running: true, waiting: false };
    current = stream;
    previous?.controller.abort();
    onChange();
    return stream;
  }

  async function start(open, shouldFollowBranch = () => true) {
    // Keep the previous stream until the server accepts the new turn. A refused request
    // (for example, a concurrent turn) leaves it alone.
    const controller = new AbortController();
    pendingStarts.add(controller);
    try {
      const response = await open(controller.signal);
      if (controller.signal.aborted) return;
      onStart();
      const stream = replace({ controller, shouldFollowBranch });
      void consume(stream, response);
    } catch (error) {
      if (!controller.signal.aborted) throw error;
    } finally {
      pendingStarts.delete(controller);
    }
  }

  function watch() {
    if (!current?.running) void attach();
  }

  async function attach(options) {
    const stream = replace(options);
    try {
      const response = await api.attachTurn(id, stream.lastEventId, stream.controller.signal);
      if (isRunning(stream)) void consume(stream, response);
    } catch (error) {
      if (!isRunning(stream) || error.name === 'AbortError') return;
      if (error.status === 0) disconnect(stream);
      else finish(stream);
    }
  }

  async function consume(stream, response) {
    try {
      await readEvents(response, (type, eventId, data) => {
        if (!isRunning(stream)) return;
        if (Number.isFinite(eventId)) {
          if (eventId <= stream.lastEventId) return;
          stream.lastEventId = eventId;
          stream.lastEventAt = Date.now();
        }
        if (stream.counting) onReplay();
        if (type === 'done' || type === 'error') finish(stream, { type, data });
        else if (onEvent(type, data, stream.shouldFollowBranch?.())) stream.shouldFollowBranch = null;
      });
    } catch (error) {
      if (error.name === 'AbortError') return;
    }
    // EOF or a read error before the terminal event may leave the server turn running.
    if (isRunning(stream)) await recover(stream);
  }

  async function recover(stream, counting = stream.counting) {
    let status;
    try {
      status = await api.turn(id);
    } catch (error) {
      if (!isRunning(stream)) return;
      if (error.status === 0) {
        disconnect(stream);
        return;
      }
    }
    // Reload, removal or a newer stream may have taken ownership during the request.
    if (!isRunning(stream)) return;
    if (status?.running) {
      const { lastEventId, lastEventAt, shouldFollowBranch } = stream;
      void attach({ lastEventId, lastEventAt, shouldFollowBranch, counting });
    } else {
      finish(stream);
    }
  }

  function disconnect(stream) {
    stream.waiting = true;
    onDisconnect();
  }

  function finish(stream, terminal = null) {
    stream.running = false;
    stream.waiting = false;
    onFinish(terminal, () => current === stream);
    onChange();
  }

  function reset() {
    const previous = current;
    current = null;
    previous?.controller.abort();
    for (const controller of pendingStarts) controller.abort();
    pendingStarts.clear();
    onChange();
  }

  return {
    get running() { return current?.running ?? false; },
    get waiting() { return current?.waiting ?? false; },
    get lastEventId() { return current?.lastEventId; },
    get lastEventAt() { return current?.lastEventAt; },
    start, watch, reset,
    resume: () => current?.waiting ? recover(current, true) : undefined,
  };
}
