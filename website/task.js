// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// The larger view of one task: its trained policies running in the page, cells that the reader can remove or make unable to
// sense a ligand, and what the manuscript and Supplementary Note 3 say about it.

import { Painter } from './engine/draw.js';
import { Reward } from './engine/reward.js';
import { View } from './engine/view.js';
import { look, pack, pause, seed, survey } from './live.js';
import { Mechanism } from './mechanism.js';

const SECONDS = 20, HOLD = 2;       // time for a task to play the hours of Figure 4A at 1×, and to rest at the end
const BUDGET = 10;                  // milliseconds of simulation and drawing per picture before the clock slows down
const REACH = 0.7;                  // radius within which cells are perturbed, in world units (most cells are 0.5 across)
const LATE = 0.8;                   // where a paused simulation stands for readers who prefer less motion
const SPEEDS = [[0.5, '½×'], [1, '1×'], [2, '2×'], [4, '4×']];

const ONE = { A: 'Cells' };
const TASKS = { // in the order of Figure 4A, with a name for each cell type
  cued_aggregation: ONE, group_sizing: ONE, partner_sorting: { A: 'Type A cells', B: 'Type B cells' }, core_shell_assembly: { A: 'Core cells', B: 'Shell cells' },
  noisy_migration: { A: 'Cells', emitter: 'Emitter' }, axis_selection: ONE, spot_spacing: { A: 'Non-spot cells', B: 'Spots' }, organizer_election: { A: 'Non-organizers', B: 'Organizers' },
  immune_surveillance: { A: 'Healthy cells', B: 'Sentinels', C: 'Pathogens' }, scale_invariant_morphogen: ONE, scale_dependent_gradient: { A: 'Growing cells', S: 'Source cells' },
  positional_domains: { Tissue: 'Cells' }, stem_proportioning: { SC: 'Stem cells', A: 'Type A cells', B: 'Type B cells' }, population_control: ONE,
  developmental_zonation: { S: 'Base cells', SC1: 'Basal stem cells', SC2: 'Mobile stem cells', A: 'Far-fate cells', B: 'Near-fate cells' }, synchronized_oscillation: ONE, traveling_waves: ONE, signal_relay: ONE,
  protuberance_formation: { A: 'Type A cells', Base: 'Type B cells (base)' },
};
const SOFAR = new Set(['signal_relay']); // rewarded for all hours up to now together
const GIVEN = { spot_spacing: 'external gradient', signal_relay: 'external cue' }; // what the field that cells do not make is called
const loses = (p) => p.types.some((t) => t.death_probability || t.pulse?.change[0] < 0); // cells were taken away during training

const element = (tag, parent, className = '', text = '') => { const e = document.createElement(tag); if (className) e.className = className; if (text) e.textContent = text; parent?.append(e); return e; };
const button = (parent, text, does, className = '') => { const b = element('button', parent, className, text); b.type = 'button'; b.onclick = does; return b; };
const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

let ui, about, options = {};
export const state = { task: null, view: null, playing: true, speed: 1, pace: 1 };

export async function open(task, given = {}) {
  if (!TASKS[task]) return;
  options = given; ui ??= build(); pause(true);
  if (!ui.dialog.open) { state.focus = document.activeElement; ui.dialog.showModal(); document.documentElement.classList.add('task-open'); }
  await present(task);
}
async function present(task) {
  try { await show(task); } catch { if (state.task === task) { say('This task could not be loaded.'); button(ui.problem, 'Try again', () => present(task)); } }
}
function say(text) { ui.problem.textContent = text; ui.problem.hidden = !text; } // in place of the picture
export function close() { ui?.dialog.close(); }
export const ready = new Promise((ok) => { const l = document.createElement('link'); l.rel = 'stylesheet'; l.onload = l.onerror = ok; l.href = new URL('./task.css', import.meta.url); document.head.append(l); }); // the style of the view, to wait for before opening it

// The parts of the view ---------------------------------------------------------------------------------

function build() {
  const dialog = element('dialog', document.body); dialog.id = 'task'; dialog.setAttribute('aria-labelledby', 'task-name');
  const top = element('header', dialog), title = element('div', top, 'title'), name = element('h2', title), family = element('p', title); name.id = 'task-name'; name.tabIndex = -1; name.autofocus = true;
  const nav = element('nav', top); nav.setAttribute('aria-label', 'Tasks');
  const back = button(nav, '‹', () => move(-1)), on = button(nav, '›', () => move(1)), shut = button(nav, 'Close', close, 'close');

  const body = element('div', dialog, 'body'), upper = element('div', body, 'view'), left = element('div', upper, 'stage'), right = element('div', upper, 'words'), mechanism = new Mechanism(dialog, body); body.tabIndex = 0; body.setAttribute('role', 'region'); body.setAttribute('aria-label', 'About this task');
  const picture = element('div', left, 'picture'), canvas = element('canvas', picture), ring = element('div', picture, 'ring'), deed = element('span', ring), problem = element('p', picture, 'problem');
  picture.tabIndex = 0; picture.setAttribute('role', 'group'); picture.setAttribute('aria-describedby', 'task-hint'); canvas.setAttribute('aria-hidden', 'true'); problem.hidden = ring.hidden = true;
  const controls = element('div', left, 'controls'), clock = element('p', controls, 'clock'), play = button(controls, 'Pause', () => { state.playing = !state.playing; label(); }), fresh = button(controls, 'New start', () => { begin(); state.playing = !calm() || state.playing; label(); });
  const speeds = element('div', controls, 'speeds'); speeds.setAttribute('role', 'group'); speeds.setAttribute('aria-label', 'Speed');
  for (const [v, text] of SPEEDS) { const b = button(speeds, text, () => { state.speed = v; label(); }); b.value = v; b.setAttribute('aria-label', `${v} times speed`); }
  const key = element('div', left, 'key'), cells = element('ul', key, 'cells'), ligands = element('div', key, 'ligands'); cells.setAttribute('aria-label', 'Cells'); ligands.setAttribute('role', 'group'); ligands.setAttribute('aria-label', 'Ligands shown');
  const wound = element('div', left, 'wound'), pick = element('div', wound, 'pick'), choice = element('select', element('label', pick, '', 'Perturb ')), cut = button(pick, 'Remove cells', () => perturb(...state.spot, true));
  const every = button(pick, 'All cells', () => blindAll()), restore = button(pick, 'Restore sensing', () => sense()), blind = element('p', wound, 'blind'), hint = element('p', wound); hint.id = 'task-hint';
  choice.addEventListener('change', () => choose(state.ligands.find((q) => q.name === choice.value) ?? null));
  const said = element('p', left, 'said'); said.setAttribute('role', 'status');

  dialog.addEventListener('close', () => { cancelAnimationFrame(state.frame); state.frame = 0; state.view = state.next = null; state.task = null; document.documentElement.classList.remove('task-open'); pause(false); if (options.onclose) options.onclose(); else state.focus?.focus({ preventScroll: true }); });
  dialog.addEventListener('pointerdown', (e) => { state.outside = e.target === dialog; });
  dialog.addEventListener('click', (e) => { if (e.target === dialog && state.outside) close(); });
  dialog.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest('.picture, select, .wide, .formula')) return; // these use the arrow keys themselves
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); move(e.key === 'ArrowLeft' ? -1 : 1); }
  });

  const place = (e) => { const b = picture.getBoundingClientRect(); return [(e.clientX - b.left) / b.width, (e.clientY - b.top) / b.height]; };
  const aim = (u, v, shown = true) => { state.spot = [u, v]; circle(shown); };
  let drawing = null, tap = false; // a finger moving up or down scrolls the view, so a touch perturbs cells only once it has ended or moved sideways
  picture.addEventListener('pointerdown', (e) => { if (e.button) return; drawing = place(e); tap = e.pointerType === 'touch'; aim(...drawing); if (!tap) { picture.setPointerCapture(e.pointerId); perturb(...drawing); } });
  picture.addEventListener('pointerup', () => { if (drawing && tap) perturb(...drawing); });
  picture.addEventListener('pointermove', (e) => {
    const p = place(e); aim(...p);
    if (!drawing) return;
    if (tap) { const x = Math.abs(p[0] - drawing[0]), y = Math.abs(p[1] - drawing[1]); if (x < 0.02 || x < y) return; tap = false; perturb(...drawing); }
    const n = Math.ceil(Math.hypot(p[0] - drawing[0], p[1] - drawing[1]) / 0.04), from = drawing; drawing = p;
    for (let k = 1; k <= n; k++) perturb(from[0] + (p[0] - from[0]) * k / n, from[1] + (p[1] - from[1]) * k / n);
  });
  for (const type of ['pointerup', 'pointercancel']) picture.addEventListener(type, (e) => { drawing = null; if (e.pointerType !== 'mouse') aim(0.5, 0.5, false); });
  picture.addEventListener('pointerleave', () => { if (!drawing) aim(0.5, 0.5, false); });
  picture.addEventListener('keydown', (e) => {
    const step = e.shiftKey ? 0.1 : 0.03, way = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key];
    if (way) { e.preventDefault(); aim(...state.spot.map((v, d) => Math.min(Math.max(v + way[d], 0), 1))); } else if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); circle(true); perturb(...state.spot, true); }
  });
  picture.addEventListener('focus', () => circle(picture.matches(':focus-visible'))); picture.addEventListener('blur', () => circle(false));
  for (const type of ['focus', 'pointerenter']) cut.addEventListener(type, () => circle(true));
  for (const type of ['blur', 'pointerleave']) cut.addEventListener(type, () => circle(false));

  let painter = null;
  try { painter = new Painter(canvas); } catch { /* show() says so */ }
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); ui.painter = null; });
  canvas.addEventListener('webglcontextrestored', () => { ui.painter = new Painter(canvas); state.stale = true; });
  problem.addEventListener('pointerdown', (e) => e.stopPropagation());
  new IntersectionObserver((seen) => { state.away = !seen.at(-1).isIntersecting; }).observe(picture);
  new ResizeObserver(() => { const scale = Math.min(devicePixelRatio || 1, 2); canvas.width = Math.max(Math.round(picture.clientWidth * scale), 1); canvas.height = Math.max(Math.round(picture.clientHeight * scale), 1); if (state.view) paint(); }).observe(picture);
  return { dialog, top, name, family, back, on, shut, body, right, mechanism, picture, canvas, ring, deed, clock, play, fresh, speeds, key, cells, ligands, wound, choice, every, restore, blind, hint, cut, said, problem, painter };
}

// One task ------------------------------------------------------------------------------------------------

const names = Object.keys(TASKS), step = (by) => names[(names.indexOf(state.task) + by + names.length) % names.length];
function move(by) { const task = step(by); if (options.onmove) options.onmove(task); else history.replaceState(history.state, '', `#${task}`); present(task); }

async function show(task) {
  state.task = task; state.view = state.next = null; state.pack = null; state.hidden = new Set(); state.spot = [0.5, 0.5]; state.blindAll = 0; state.playing = !calm(); circle(false); ui.said.textContent = '';
  about ??= fetch(new URL('./about.json', import.meta.url)).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).catch(() => { about = null; return {}; });
  const spelled = (t) => t[0].toUpperCase() + t.slice(1).replaceAll('_', ' '), head = (title) => {
    ui.name.textContent = state.label = title(task);
    for (const [b, by, word] of [[ui.back, -1, 'Previous'], [ui.on, 1, 'Next']]) { b.setAttribute('aria-label', `${word} task: ${title(step(by))}`); b.title = title(step(by)); }
  };
  head(spelled); ui.family.textContent = ui.clock.textContent = ui.hint.textContent = ui.blind.textContent = ''; ui.wound.hidden = true; ui.mechanism.set(null); ui.canvas.style.visibility = 'hidden'; for (const e of [ui.right, ui.cells, ui.ligands]) e.replaceChildren();
  say('Loading…');
  const s = await survey(), l = await look(task); if (state.task !== task) return;
  head((t) => [...s.tasks, ...s.others].find((q) => q.task === t)?.label ?? spelled(t)); ui.family.textContent = l.family ?? '';
  ui.top.style.setProperty('--family', s.families.find((f) => f.name === l.family)?.color ?? '#24323a');
  state.surveyed = s.tasks.some((q) => q.task === task);
  const [p, words] = await Promise.all([pack(task), about]); if (state.task !== task) return;
  const text = words[task] ?? {}, more = l.more ?? [], order = p.fields.map((f) => f.name), fields = [...l.fields, ...more]; state.hidden = new Set(more.map((f) => f.name)); // the ligands that Figure 4A leaves out are off at first
  Object.assign(state, { look: { ...l, fields }, pack: p }); say(ui.painter ? '' : 'Live pictures need a browser with WebGL 2.');
  ui.picture.setAttribute('aria-label', `Live simulation of ${state.label.toLowerCase()}. Arrow keys move the circle, Enter perturbs the cells in it.`);
  state.trained = [text.perturbed, loses(p) ? '' : 'No cells were removed at random during training.'].filter(Boolean).join(' ');
  ui.ligands.replaceChildren(...[...fields].sort((a, b) => order.indexOf(a.name) - order.indexOf(b.name)).map((f) => {
    const b = button(null, called(f.name), () => { const off = !state.hidden.delete(f.name); if (off) state.hidden.add(f.name); b.setAttribute('aria-pressed', !off); paint(); });
    b.style.setProperty('--color', `rgb(${f.color})`); b.setAttribute('aria-pressed', !state.hidden.has(f.name)); b.title = 'Show or hide'; return b;
  }));
  state.counts = Object.fromEntries(p.types.map((t) => { const li = element('li', null, '', `${TASKS[task][t.name] ?? t.name} `), n = element('span', li, 'count'); li.style.setProperty('--color', `rgb(${l.cells[t.name]})`); return [t.name, { li, n }]; }));
  ui.cells.replaceChildren(...Object.keys(TASKS[task]).filter((n) => state.counts[n]).map((n) => state.counts[n].li));
  write(text); label(); begin(); offer();
  ui.dialog.scrollTop = ui.body.scrollTop = 0; if (state.surveyed) ui.mechanism.set(task);
  if (!state.frame) { state.last = performance.now(); state.frame = requestAnimationFrame(frame); }
}

function write(text) {
  const { right } = ui; right.replaceChildren();
  if (text.goal) { element('h3', right, '', 'Goal'); element('p', right, 'goal', text.goal); }
  state.plot = new Plot(right, SOFAR.has(state.task) ? 'Global reward so far' : 'Global reward', best(state.pack));
  if (text.senses?.length || text.acts?.length) {
    const can = element('div', right, 'can');
    for (const [head, list] of [['Cells sense', text.senses], ['Cells can', text.acts]]) if (list?.length) { const part = element('section', can), ul = (element('h3', part, '', head), element('ul', part)); list.forEach((v) => element('li', ul, '', v)); }
  }
  if (text.mechanism) { element('h3', right, '', 'Extracted mechanism'); element('p', right, '', text.mechanism); if (state.surveyed) { const p = element('p', right, 'on'); button(p, 'Evidence and mathematical treatment', () => ui.mechanism.reach(calm() ? 'auto' : 'smooth')); } }
  if (text.natural) {
    element('h3', right, '', 'Related design principle'); const refs = text.natural.refs ?? [], p = element('p', right, '', refs.length ? text.natural.text.replace(/\.$/, '') : text.natural.text);
    refs.forEach((r, i, all) => { p.append(i ? '; ' : ' ('); link(p, r.url, r.label); if (i === all.length - 1) p.append(').'); });
    if (text.natural.here) p.append(` ${text.natural.here}`);
  }
  const links = element('p', right, 'links');
  if (text.supplement) link(links, text.supplement, 'Supplementary Information'); if (text.folder) link(links, text.folder, 'Task, trained policy and symbolic policy on GitHub');
  if (text.command) {
    element('h3', right, '', 'Run it with Teloscope'); const row = element('div', right, 'command'); element('code', row, '', text.command);
    const b = button(row, 'Copy', async () => { try { await navigator.clipboard.writeText(text.command); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren(row.firstChild); b.textContent = 'Selected'; } setTimeout(() => { b.textContent = 'Copy'; }, 1500); });
  }
}
const link = (parent, url, text) => { const a = element('a', parent, '', text); a.href = url; a.target = '_blank'; a.rel = 'noopener'; return a; };

// Running -------------------------------------------------------------------------------------------------

function start() {
  const view = new View(state.pack, { ...state.look, window: [state.look.window[0], state.look.region ? state.look.window[1] : Math.max(state.look.window[1], state.pack.horizon)] }, seed());
  view.sim.blindAll = state.blindAll; return view.judge(new Reward(state.pack, view.sim));
}
function begin() { state.view = state.next ?? start(); state.next = null; state.rest = 0; state.seen = -1; state.skip = state.playing ? 0 : state.look.window[0] + LATE * (state.look.window[1] - state.look.window[0]); state.plot?.clear(); state.stale = true; }
function label() { ui.play.textContent = state.playing ? 'Pause' : 'Play'; for (const b of ui.speeds.children) b.setAttribute('aria-pressed', +b.value === state.speed); }

function frame(now) {
  state.frame = requestAnimationFrame(frame);
  const passed = Math.min((now - state.last) / 1000, 0.1), began = performance.now(), left = () => BUDGET - (performance.now() - began), { view } = state; state.last = now;
  if (!view || state.away) return;
  while (!view.ready && left() > 0) view.prepare(1);
  if (!view.ready) return;
  while (view.hour < state.skip && left() > 0) { view.step(); record(); state.stale = true; }
  if (view.hour < state.skip) return;
  if (state.playing) {
    if (view.over) {
      state.next ??= start(); while (!state.next.ready && left() > 0) state.next.prepare(1);
      state.rest += passed; if (state.rest > HOLD && state.next.ready) begin();
    } else {
      const hours = (state.look.window[1] - state.look.window[0]) / SECONDS * state.speed * passed * state.pace;
      for (let h = hours; h > 0; h -= 1) { view.advance(Math.min(h, 1)); record(); }
      state.stale = true;
    }
  }
  if (!state.stale) return;
  paint(); state.cost = performance.now() - began;
  if (state.playing) state.pace = Math.min(Math.max(state.pace * (state.cost > BUDGET ? 0.95 : 1.01), 0.05), 1);
}
function record() { const { view } = state, t = view.sim.t; if (t === state.seen) return; state.seen = t; state.plot?.add(t, view.reward.value); }

function paint() {
  const { view, look: l, hidden } = state; state.stale = false;
  if (!view?.ready || !ui.painter) return;
  view.compose();
  const shown = Object.create(view, { look: { value: { ...view.look, fields: l.fields.map((f) => (hidden.has(f.name) ? { ...f, range: [1e30, 2e30] } : f)) } } });
  if (ui.aspect !== (view.aspect)) { ui.aspect = view.aspect; ui.dialog.style.setProperty('--aspect', ui.aspect); }
  ui.painter.draw(shown, [0, 0, ui.canvas.width, ui.canvas.height]); ui.canvas.style.visibility = '';
  const h = Math.floor(view.hour), text = `t = ${h} h`; if (ui.clock.textContent !== text) ui.clock.textContent = text;
  ui.clock.title = h > state.pack.horizon ? `Training simulations ended at ${state.pack.horizon} h.` : '';
  for (const { name, count } of view.census()) { const c = state.counts[name]; if (c && c.is !== count) c.n.textContent = c.is = count; }
  state.plot?.draw(view.look.window); report();
}

function circle(on) {
  const { ring, picture } = ui, { view, spot } = state; ring.hidden = !on || !view;
  if (ring.hidden) return;
  const [top, , bottom] = view.region, side = 2 * REACH / (bottom - top) * picture.clientHeight;
  ring.style.cssText = `width: ${side}px; height: ${side}px; left: ${100 * spot[0]}%; top: ${100 * spot[1]}%`;
  const { deed } = ui, x = spot[0] * picture.clientWidth, y = spot[1] * picture.clientHeight; // the label is right of the circle, or left of it where the picture ends
  deed.classList.toggle('left', x + side / 2 + deed.offsetWidth + 10 > picture.clientWidth);
  deed.style.translate = `0 calc(-50% + ${Math.max(16 - y, 0) + Math.min(picture.clientHeight - 16 - y, 0)}px)`;
}

// Perturbations: cells taken out, or a ligand that cells no longer sense ----------------------------------

const called = (name) => (name === 'fieldX' ? GIVEN[state.task] : name), LETTERS = /^(sec|field)/; // ligands of the medium. The others are on cell surfaces
const cells = (n) => `${n} ${n === 1 ? 'cell' : 'cells'}`;
function offer() { // the menu of this task
  state.ligands = state.view.sim.ligands; const option = (parent, value, text) => { const o = element('option', parent, '', text); o.value = value; }, group = element('optgroup'); group.label = 'Knock out sensing of';
  state.ligands.forEach((q) => option(group, q.name, called(q.name))); ui.choice.replaceChildren(); option(ui.choice, '', 'Remove cells'); ui.choice.append(group); ui.choice.value = '';
  ui.wound.hidden = false; choose(null);
}
function choose(ligand) { // null: remove cells
  const act = matchMedia('(pointer: coarse)').matches ? 'Tap' : 'Click'; state.ligand = ligand; ui.cut.hidden = !!ligand; ui.every.hidden = !ligand;
  ui.hint.textContent = !ligand ? `${act} or drag across the picture to remove cells. ${state.trained}`
    : `${act} or drag across the picture to choose cells, which then have a white nucleus, or choose all cells. They and their daughters read zero ${LETTERS.test(ligand.name) ? '' : 'contact with '}${called(ligand.name)}. No sensing was knocked out during training.`;
  ui.deed.textContent = ligand ? `Knock out ${called(ligand.name)}` : 'Remove cells'; report();
}
function perturb(u, v, aloud = false) { // the cells in the circle
  const { view, ligand } = state; if (!view?.ready) return;
  const [y, x] = view.at(u, v), n = ligand ? view.blind(y, x, REACH, ligand) : view.remove(y, x, REACH);
  if (aloud) tell(!n ? `No ${ligand ? 'further cells that sense it' : 'cells'} in the circle.` : ligand ? `${cells(n)} no longer ${n === 1 ? 'senses' : 'sense'} ${called(ligand.name)}.` : `${cells(n)} removed at ${Math.floor(view.hour)} hours.`);
  if (n) follow();
}
function blindAll() { // every cell, also in new starts, until sensing is restored
  const { view, ligand } = state; if (!view?.ready || !ligand || state.blindAll >>> ligand.bit & 1) return;
  view.sim.blindAll = state.blindAll |= 1 << ligand.bit; state.next = null; tell(`No cell senses ${called(ligand.name)}.`); follow();
}
function sense() {
  const { view } = state; if (!view) return;
  view.sim.blind.fill(0); view.sim.blindAll = state.blindAll = 0; state.next = null; tell('Sensing restored.'); follow();
}
const tell = (text) => { ui.said.textContent = text; };
function follow() { // mark the time, and leave time to watch what comes after
  const { view } = state; state.rest = 0; state.stale = true; if (view.ready) state.plot?.mark(view.sim.t);
  view.look.window[1] = Math.max(view.look.window[1], Math.ceil(view.hour + (state.look.window[1] - state.look.window[0]) / 2));
  if (!state.playing) { state.playing = true; label(); }
}
function report() { // which ligands are not sensed, and by how many of the cells that could sense them
  const { view, ligands } = state; if (!view || !ligands) return;
  const { sim } = view, parts = [];
  for (const q of ligands) {
    if (sim.blindAll >>> q.bit & 1) { parts.push(`${called(q.name)} in all cells`); continue; }
    let n = 0, all = 0; for (let i = 0; i < sim.N; i++) if (sim.alive[i] && q.types.includes(sim.types[sim.type[i]].name)) { all++; n += sim.blind[i] >>> q.bit & 1; }
    if (n) parts.push(`${called(q.name)} in ${n} of ${cells(all)}`);
  }
  const text = parts.length ? `Not sensed: ${parts.join(', ')}` : ''; if (ui.blind.textContent !== text) ui.blind.textContent = text;
  ui.blind.hidden = ui.restore.hidden = !text; ui.every.disabled = !!state.ligand && !!(sim.blindAll >>> state.ligand.bit & 1);
}

// The global reward over time, drawn as the plots of the manuscript are -------------------------------------

const SVG = 'http://www.w3.org/2000/svg', W = 460, H = 158, BOX = { l: 46, r: 450, t: 10, b: 122 };
const HIGHEST = { spot_spacing: 0.4 }; // isolated spots per cell, of which each needs neighbors of its own. The other rewards are scores with a highest value
const best = (p) => HIGHEST[p.task] ?? p.reward.terms.reduce((s, q) => s + (/penalty|energy/.test(q.kind) ? 0 : q.weight), 0);
class Plot {
  constructor(parent, name, high) {
    this.high = high; const s = this.svg = parent.appendChild(document.createElementNS(SVG, 'svg'));
    s.setAttribute('viewBox', `0 0 ${W} ${H}`); s.setAttribute('class', 'plot'); s.setAttribute('role', 'img'); s.setAttribute('aria-label', `${name} over time`);
    const add = (tag, attributes, text = '') => { const e = s.appendChild(document.createElementNS(SVG, tag)); for (const k in attributes) e.setAttribute(k, attributes[k]); e.textContent = text; return e; };
    this.marks = add('path', { class: 'mark' }); this.zero = add('path', { class: 'zero' }); this.line = add('path', { class: 'line' });
    add('path', { class: 'axis', d: `M${BOX.l} ${BOX.t}V${BOX.b}H${BOX.r}` });
    this.ticks = add('path', { class: 'axis' }); this.numbers = s.appendChild(document.createElementNS(SVG, 'g'));
    add('text', { x: (BOX.l + BOX.r) / 2, y: H - 4, 'text-anchor': 'middle' }, 'Time (h)'); add('text', { transform: `translate(11 ${(BOX.t + BOX.b) / 2}) rotate(-90)`, 'text-anchor': 'middle' }, name);
    this.clear();
  }
  clear() { this.t = []; this.v = []; this.cuts = []; this.drawn = -1; this.axes = ''; }
  add(t, value) { this.t.push(t); this.v.push(value); }
  mark(t) { if (this.cuts.at(-1) !== t) this.cuts.push(t); this.drawn = -1; }
  draw([first, last]) {
    const now = performance.now(); if (this.drawn === this.t.length || !this.t.length || (now - (this.at ?? 0) < 60 && this.t.at(-1) < last)) return;
    this.drawn = this.t.length; this.at = now;
    const from = Math.min(first, this.t[0]), { high } = this, dy = [0.1, 0.2, 0.5, 1].find((d) => high / d <= 4.01), low = Math.min(Math.floor(Math.min(...this.v) / dy + 1e-6) * dy, 0), dx = [8, 16, 32, 64, 128, 256].find((d) => (last - from) / d <= 6) ?? 256;
    const X = (t) => BOX.l + (t - from) / (last - from) * (BOX.r - BOX.l), Y = (v) => BOX.b - (v - low) / (high - low) * (BOX.b - BOX.t), key = `${from} ${last} ${low}`;
    if (key !== this.axes) {
      this.axes = key; let d = ''; this.numbers.replaceChildren();
      const text = (x, y, anchor, v) => { const e = this.numbers.appendChild(document.createElementNS(SVG, 'text')); e.setAttribute('x', x); e.setAttribute('y', y); e.setAttribute('text-anchor', anchor); e.textContent = v; };
      for (let t = Math.ceil(from / dx) * dx; t <= last; t += dx) { d += `M${X(t)} ${BOX.b}v4`; text(X(t), BOX.b + 16, 'middle', t); }
      const n = Math.round((high - low) / dy), every = n > 5 ? 2 : 1; for (let k = 0; k <= n; k++) { const v = low + k * dy; d += `M${BOX.l} ${Y(v)}h-4`; if (Math.round(v / dy) % every === 0) text(BOX.l - 7, Y(v) + 4, 'end', String(+v.toFixed(1)).replace('-', '−')); }
      this.ticks.setAttribute('d', d); this.zero.setAttribute('d', low < 0 ? `M${BOX.l} ${Y(0)}H${BOX.r}` : '');
    }
    this.line.setAttribute('d', this.t.map((t, k) => `${k ? 'L' : 'M'}${X(t).toFixed(1)} ${Y(Math.min(this.v[k], high)).toFixed(1)}`).join(''));
    this.marks.setAttribute('d', this.cuts.map((t) => `M${X(t).toFixed(1)} ${BOX.t}v7`).join(''));
  }
}
