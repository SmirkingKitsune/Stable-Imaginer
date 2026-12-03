import { corners, h } from './dom.js';

/** The shared download step shown after an import has saved its record. */
export function importDownloadResult({ name, queuing, failures, openLabel, onOpen, onRetry, alternative }) {
  const status = queuing
    ? h('span.mi-copy', { role: 'status' }, 'Starting downloads…')
    : h('div.mi-copy', { role: 'alert' },
      h('b', 'Some downloads could not be started.'),
      h('ul', failures.map(({ name, message }) => h('li', `${name} · ${message}`))));
  return [
    h('div.mi-main', h('div.mi-files', h('b.mi-copy', `Saved ${name}`), status)),
    !queuing && h('div.mi-foot',
      h('button.btn.btn-ghost.mi-btn', { type: 'button', onclick: onOpen }, openLabel),
      alternative && h('button.btn.btn-secondary.mi-btn', { type: 'button', onclick: alternative.onClick }, alternative.label),
      h('span.spacer'),
      h('button.btn.btn-primary.blueprint.mi-btn.mi-go', { type: 'button', onclick: onRetry }, corners(), 'Retry failed downloads')),
  ];
}
