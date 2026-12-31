// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// Live pictures. Each is a new rollout of a task's trained policies, computed in the page. All pictures of the page share
// one clock, one allowance of computing time and one Play or Pause. Nothing runs that is off the screen.

import { Painter } from './engine/draw.js';
import { View } from './engine/view.js';

const SECONDS = 14, HOLD = 1.5, CHANGE = 0.4;  // time for a task to play its hours, to rest on the last one, and to fade to the next rollout
const BUDGET = 8, UNSEEN = 30;                  // milliseconds of simulation per picture before every clock slows down, and while nothing moves
const LATE = 0.85;                              // the part of the hours shown at which a picture stands when motion is not wanted
const LOADING = 3, AHEAD = '300px 0px';         // files loaded at a time, and how far from the screen loading starts
const SCALE = 2, LARGEST = 4096;                // most canvas pixels per page pixel, and along a side

const wait = (ms) => new Promise((ok) => { setTimeout(ok, ms); });
const files = new Map();
function json(path) { // a file of this folder, tried twice; after a failure the next request starts over
  if (!files.has(path)) {
    const read = async () => { const r = await fetch(new URL(path, import.meta.url)); if (!r.ok) throw new Error(`${path}: ${r.status}`); return r.json(); };
    const file = read().catch(() => wait(1500).then(read)); file.catch(() => files.delete(path)); files.set(path, file);
  }
  return files.get(path);
}
export const survey = () => json('./survey.json');
export const pack = (task) => json(`./tasks/${task}.json`);
export const seed = () => crypto.getRandomValues(new Uint32Array(1))[0];
export const look = async (task) => { const s = await survey(); return [...s.tasks, ...s.others ?? []].find((t) => t.task === task); };
export const aspect = ({ region: r }) => (r ? (r[3] - r[1]) / (r[2] - r[0]) : 1);
export const element = (tag, parent, className = '', text = '') => { const e = parent.appendChild(document.createElement(tag)); e.className = className; e.textContent = text; return e; };
export const drawable = () => { try { return !!document.createElement('canvas').getContext('webgl2'); } catch { return false; } };

export const stats = { pictures: 0, simulate: 0, draw: 0, pace: 1, since: performance.now() };
const still = matchMedia('(prefers-reduced-motion: reduce)').matches, thrifty = !!navigator.connection?.saveData;
const sheets = [], tiles = [], buttons = [];
let playing = !still && !thrifty, loading = !thrifty, held = false, busy = 0, last = 0, asked = 0;

export function control(button) { // a Play or Pause button for every picture of the page
  buttons.push(button); button.addEventListener('click', () => play(!playing)); label();
}
const label = () => buttons.forEach((b) => { b.textContent = playing ? 'Pause' : 'Play'; });
export function play(on) { playing = on; loading ||= on; label(); load(); wake(); }
export function pause(on) { held = on; wake(); }

// One canvas behind any number of pictures: list = [{ look, box, clock }], each `box` an element the picture fills.
export function sheet(root, list) {
  const canvas = document.createElement('canvas'), s = { root, canvas, painter: null, tiles: list }; canvas.className = 'live-canvas'; canvas.setAttribute('aria-hidden', 'true'); root.append(canvas);
  for (const t of list) { Object.assign(t, { sheet: s, rate: (t.look.window[1] - t.look.window[0]) / SECONDS, rest: 0, near: false, visible: false, stale: true, pack: null, view: null, next: null, at: null }); tiles.push(t); near.observe(t.box); seen.observe(t.box); }
  canvas.addEventListener('webglcontextlost', (e) => { e.preventDefault(); s.painter = null; s.lost = true; list.forEach((t) => t.box.classList.remove('on')); });
  canvas.addEventListener('webglcontextrestored', () => { s.lost = false; list.forEach((t) => { t.stale = true; }); wake(); });
  sheets.push(s); size.observe(root); fit(s);
  return s;
}
function fit(s) {
  const page = s.root.getBoundingClientRect(); if (!page.width || !page.height) return;
  const scale = Math.min(devicePixelRatio || 1, SCALE, LARGEST / page.height, LARGEST / page.width), w = Math.round(page.width * scale), h = Math.round(page.height * scale);
  if (s.canvas.width !== w || s.canvas.height !== h) { s.canvas.width = w; s.canvas.height = h; }
  for (const t of s.tiles) {
    const b = t.box.getBoundingClientRect(), left = Math.round((b.left - page.left) * scale), top = Math.round((b.top - page.top) * scale), right = Math.round((b.right - page.left) * scale), bottom = Math.round((b.bottom - page.top) * scale);
    t.at = [left, h - bottom, right - left, bottom - top]; t.stale = true;
  }
  wake();
}
const size = new ResizeObserver((entries) => entries.forEach((e) => fit(sheets.find((s) => s.root === e.target))));
addEventListener('resize', () => sheets.forEach(fit)); // a change of zoom alone changes the pixels, not the layout
const watch = (key, margin, then) => new IntersectionObserver((entries) => { for (const e of entries) for (const t of tiles) if (t.box === e.target) { t[key] = e.isIntersecting; then(t); } }, { rootMargin: margin });
const near = watch('near', AHEAD, () => load()), seen = watch('visible', '60px', (t) => { t.stale = true; wake(); });

function load() { // the files of the pictures near the screen, first picture first, a few at a time
  if (!loading) return;
  for (const t of tiles) {
    if (busy >= LOADING) return;
    if (!t.near || t.pack || t.asked) continue;
    t.asked = true; busy++;
    (t.file ? json(t.file) : pack(t.look.task)).then((p) => { t.pack = p; wake(); }, () => { t.box.classList.add('failed'); t.box.dataset.problem = 'This task could not be loaded.'; }).finally(() => { busy--; load(); });
  }
}

function fresh(t) { // a new rollout, in which no cell senses the ligand that the picture names
  const view = new View(t.pack, t.still ? { ...t.look, still: true } : t.look, seed()), ligand = t.blind && view.sim.ligands.find((q) => q.name === t.blind);
  if (ligand) view.sim.blindAll = 1 << ligand.bit;
  return view;
}

function show(t, from, limit) { // bring a new rollout to its first picture, a little per frame; true once a view is ready to draw
  if (t.next && !t.next.ready) t.next.prepare(performance.now() - from < limit ? 2 : 0);
  if (t.view && t.rest <= HOLD) return true;
  if (!t.next) { if (performance.now() - from >= limit) return !!t.view; t.next = fresh(t); }
  if (!t.next.ready) return !!t.view;
  if (!t.view && !playing) { // standing still: a late picture says more than the first one
    const { window: [a, b] } = t.look; while (t.next.hour < a + LATE * (b - a)) { if (performance.now() - from >= limit) return false; t.next.step(); }
  }
  t.view = t.next; t.next = null; t.rest = 0; t.stale = true;
  return true;
}

function frame(now) {
  asked = 0;
  const passed = Math.min(Math.max((now - last) / 1000, 0), 0.1) * stats.pace, start = performance.now(); let more = false; last = now;
  for (const t of tiles) {
    if (!t.visible || !t.pack || !t.sheet.root.isConnected) continue;
    if (held && t.view) continue;
    if (!show(t, start, held ? 0 : playing ? BUDGET : UNSEEN)) { more ||= !held; continue; }
    if (!playing || held) continue;
    more = true;
    if (t.view.over) { t.rest += passed; t.next ??= fresh(t); if (t.rest > HOLD - CHANGE) t.box.classList.remove('on'); } else { t.view.advance(t.rate * passed); t.stale = true; }
  }
  const simulated = performance.now(), cost = simulated - start;
  for (const t of tiles) if (t.visible && t.stale && t.view && t.at && !t.sheet.lost) {
    t.sheet.painter ??= new Painter(t.sheet.canvas);
    t.sheet.painter.draw(t.view.compose(), t.at); t.stale = false;
    if (t.rest <= HOLD - CHANGE) t.box.classList.add('on');
    const text = `t = ${Math.min(Math.floor(t.view.hour), t.look.window[1])} h`; if (t.clock.textContent !== text) t.clock.textContent = text;
    if (t.count) { const n = t.view.census().reduce((s, c) => s + c.count, 0), cells = `${n} ${n === 1 ? 'cell' : 'cells'}`; if (t.count.textContent !== cells) t.count.textContent = cells; }
  }
  if (playing) stats.pace = Math.min(Math.max(stats.pace * (cost > BUDGET ? 0.97 : 1.01), 0.1), 1);
  stats.pictures++; stats.simulate += cost; stats.draw += performance.now() - simulated;
  if (more) wake();
}
function wake() { if (!asked) asked = requestAnimationFrame(frame); }

// The pictures beside the text: every <figure class="live" data-task="…">. data-pack names another file of policies for the task,
// data-blind a ligand that no cell senses, data-still keeps the view fixed on the world, and data-count asks for the number of living cells under the picture.
export async function live(root = document) {
  const figures = [...root.querySelectorAll('figure.live[data-task]')], made = [];
  if (!drawable()) { figures.forEach((f) => { f.hidden = true; }); return made; }
  for (const figure of figures) {
    const l = await look(figure.dataset.task).catch(() => null); if (!l) { figure.hidden = true; continue; }
    const box = figure.querySelector('.picture'), under = figure.querySelector('.live-under'); // in the page from the start, so that nothing moves when they fill
    const clock = element('span', under, 'clock', '\u00a0'), count = 'count' in figure.dataset ? element('span', under, 'count', '\u00a0') : null, button = element('button', under); button.type = 'button'; control(button);
    made.push(...sheet(box, [{ look: l, box, clock, count, file: figure.dataset.pack && `./${figure.dataset.pack}`, blind: figure.dataset.blind, still: 'still' in figure.dataset }]).tiles);
  }
  return made;
}
