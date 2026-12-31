// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// Starts the pictures and opens the larger view of a task when the address ends in its name, so that every view can be shared.

import { gallery } from './gallery.js';
import { live, look } from './live.js';

const at = (id) => document.getElementById(id);
const problem = (text) => { const p = at('problem'); if (p) { p.textContent = text; p.hidden = false; } };

let shown = null, from = null, section = '';   // the task in view, the link and place it was opened from, and the section the address named before
const named = () => { try { return decodeURIComponent(location.hash.slice(1)); } catch { return ''; } };
const wide = () => import('./task.js');

async function enter(task) {
  if (task === shown) return;
  shown = task; from ??= { link: document.querySelector(`.gallery a[data-task="${task}"]`), y: scrollY };
  try {
    const view = await wide(); await Promise.all([view.ready, started]);
    if (shown === task) view.open(task, { onclose: closed, onmove: (next) => { shown = next; history.replaceState(history.state, '', `#${next}`); } });
  } catch (e) { shown = null; problem(`The larger view could not open: ${e.message}`); }
}
function closed() { // the view was closed by the reader, unless the address had already moved on
  if (!shown) return;
  shown = null;
  if (history.state?.task) history.back(); else { history.replaceState(null, '', location.pathname + location.search); settle(''); }
}
function settle(name) { // after closing: back to the place and link the reader came from, or on to the section the address names
  if (!from) return;
  const { link, y } = from, same = name === section; from = null; section = name;
  requestAnimationFrame(() => {
    if (same || !name) scrollTo({ top: y, behavior: 'instant' }); else document.getElementById(name)?.scrollIntoView({ behavior: 'instant' });
    if (same || !name) link?.focus({ preventScroll: true });
    history.scrollRestoration = 'auto';
  });
}
async function route() {
  const name = named(), task = await look(name).then((l) => l && name, () => null); if (name !== named()) return;
  if (task) { enter(task); return; }
  if (shown) { shown = null; (await wide()).close(); }
  if (from) settle(name); else section = name;
}
addEventListener('click', (e) => { // a link to a task adds one step to the history and leaves the page where it is
  const a = e.target.closest?.('a[data-task]'); if (!a || e.defaultPrevented || e.button || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  e.preventDefault(); from = { link: a, y: scrollY }; section = named(); history.scrollRestoration = 'manual';
  history.pushState({ task: true }, '', `#${a.dataset.task}`); enter(a.dataset.task);
});
addEventListener('popstate', route);

const started = gallery(at('gallery'), { key: at('key'), button: at('play') }).catch((e) => { problem(`The survey could not start: ${e.message}`); return null; });
const beside = live().catch(() => []);
window.survey = { gallery: null, live: [] };
started.then((g) => { window.survey.gallery = g; }); beside.then((l) => { window.survey.live = l; });
route();
