// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// One task as it is shown: a running simulation, drawn between its steps. Colors, brightness and the marks for
// births and deaths follow framework/biomarl/viz/renderer.py with the settings of Figure 4A.

import { Sim } from './sim.js';

const NUCLEUS = 0.52, REFERENCE = 0.8;          // nucleus radius over cell radius, and the renderer's own cell opacity
const FADE = 3, BURST = [0, 0.5, 0.22, 0];      // hours for a new cell to settle, and opacity of a death over three hours
const BLIND = [255, 255, 255];                  // nucleus of a cell that the reader has made unable to sense a ligand
const FOLLOW = 12;                              // how many times over the picture could catch up with its cells in one showing
const mod = (a, b) => ((a % b) + b) % b;

export class View {
  constructor(pack, look, seed) {
    this.sim = new Sim(pack, seed); this.look = look; this.due = 0; this.deaths = []; this.shown = look.fields.map((f) => this.sim.fieldNames.indexOf(f.name));
    const { sim } = this;
    this.was = { pos: sim.pos.slice(), alive: sim.alive.slice(), made: sim.made.slice(), fields: this.shown.map((f) => sim.fields[f].slice()) };
    this.levels = new Float32Array(sim.H * sim.W * this.shown.length); this.discs = []; this.middle = sim.size.map((v) => v / 2); this.center = this.from = [...this.middle]; this.ready = false;
    this.region = look.region ?? [0, 0, ...sim.size]; this.marked = new Set();
  }
  judge(reward) { this.reward = reward; return this; } // keep the reward of every hour, from before the first step
  prepare(steps) { // run toward the hour at which the picture starts; true once there
    while (!this.ready && steps-- > 0) {
      if (this.sim.t <= this.look.window[0]) this.step();
      if (this.sim.t > this.look.window[0]) { this.ready = true; if (this.sim.wrap) { this.aim(0); this.from = [...this.middle]; } }
    }
    return this.ready;
  }
  get hour() { return this.sim.t - 1 + this.due; } // the picture lies between the last two steps of the simulation
  get aspect() { return (this.region[3] - this.region[1]) / (this.region[2] - this.region[0]); } // width over height of the picture
  at(u, v) { // the world position (y, x) at these fractions of the picture, from its top left corner
    const { sim: { size, wrap }, region: [y0, x0, y1, x1], look, center } = this;
    return [y0 + (look.flip ? 1 - v : v) * (y1 - y0), x0 + u * (x1 - x0)].map((q, d) => { const w = q + center[d] - size[d] / 2; return wrap ? mod(w, size[d]) : w; });
  }
  shift(i, d) { let g = this.sim.pos[2 * i + d] - this.was.pos[2 * i + d]; const L = this.sim.size[d]; if (this.sim.wrap) g -= L * Math.round(g / L); return g; } // movement of a cell during the last step
  within(y, x, radius) { // the living cells centered within this distance
    const { sim, was } = this, out = [];
    for (let i = 0; i < sim.N; i++) {
      if (!sim.alive[i]) continue;
      const stayed = was.alive[i] && was.made[i] === sim.made[i];
      const far = [y, x].map((q, d) => { let g = sim.pos[2 * i + d] - (stayed ? (1 - this.due) * this.shift(i, d) : 0) - q; const L = sim.size[d]; if (sim.wrap) g -= L * Math.round(g / L); return g; });
      if (Math.hypot(...far) <= radius) out.push(i);
    }
    return out;
  }
  remove(y, x, radius) { // mark cells to be taken out at the next step; returns how many are newly marked
    const { marked } = this, before = marked.size;
    for (const i of this.within(y, x, radius)) marked.add(i);
    return marked.size - before;
  }
  blind(y, x, radius, ligand) { // cells here stop sensing a ligand (an entry of sim.ligands); returns how many are newly affected
    const { sim } = this, bit = 1 << ligand.bit, found = this.within(y, x, radius).filter((i) => ligand.types.includes(sim.types[sim.type[i]].name) && !((sim.blind[i] | sim.blindAll) & bit));
    for (const i of found) sim.blind[i] |= bit;
    return found.length;
  }
  census() { return this.sim.types.map((t) => ({ name: t.name, count: t.count, color: this.look.cells[t.name] })); } // living cells of each type
  get over() { return this.hour >= this.look.window[1]; }
  aim(share) { // a periodic world has no edge, so keep the cells near the middle: move this share of the way to their center
    if (this.look.still) return; // the same view throughout
    const { sim } = this, { follow } = this.look; // follow: move sideways only, with the cells of one type above a height, weighted by how far above
    const weight = Float64Array.from(sim.alive, (a, i) => (!a ? 0 : !follow ? 1 : sim.types[sim.type[i]].name === follow.type ? Math.max(follow.above - sim.pos[2 * i], 0) : 0)), n = weight.reduce((a, b) => a + b, 0);
    this.from = [...this.middle];
    for (let d = follow ? 1 : 0; d < 2; d++) {
      let c = 0, s = 0; const k = 2 * Math.PI / sim.size[d];
      for (let i = 0; i < sim.N; i++) if (weight[i]) { c += weight[i] * Math.cos(k * sim.pos[2 * i + d]); s += weight[i] * Math.sin(k * sim.pos[2 * i + d]); }
      const gathered = n ? Math.hypot(c, s) / n : 0, L = sim.size[d], gap = mod(Math.atan2(s, c), 2 * Math.PI) / k - this.middle[d]; // 1 if all in one place, 0 if spread evenly
      if (gathered > 1e-6) this.middle[d] += (gap - L * Math.round(gap / L)) * (share ? share * gathered ** 2 : 1);
    }
  }
  step() {
    const { sim, was } = this;
    was.pos.set(sim.pos); was.alive.set(sim.alive); was.made.set(sim.made); this.shown.forEach((f, k) => was.fields[k].set(sim.fields[f]));
    if (this.marked.size) { for (const t of sim.types) sim.remove(t, (i) => this.marked.has(i)); this.marked.clear(); }
    sim.step();
    if (this.ready && sim.wrap) this.aim(FOLLOW / (this.look.window[1] - this.look.window[0]));
    this.reward?.observe(sim);
    const parents = new Set(), now = sim.t - 1;
    for (let i = 0; i < sim.N; i++) if (sim.alive[i] && sim.made[i] === now) parents.add(sim.from[i]);
    this.deaths = this.deaths.filter((d) => now - d.t < 3);
    for (let i = 0; i < sim.N; i++) if (was.alive[i] && !(sim.alive[i] && sim.made[i] === was.made[i])) this.deaths.push({ t: now, y: was.pos[2 * i], x: was.pos[2 * i + 1], i, becomes: parents.has(i) });
  }
  advance(hours) { for (this.due += hours; this.due >= 1; this.due--) this.step(); }
  compose() { // ligand levels and discs at this.due between the last two steps
    const { sim, was, due: u, look, levels } = this, n = sim.H * sim.W, discs = this.discs = [], bursts = [], now = sim.t - 1, scale = look.body / REFERENCE;
    this.center = this.middle.map((v, d) => this.from[d] + (v - this.from[d]) * u);
    this.shown.forEach((f, k) => { for (let i = 0, a = was.fields[k], b = sim.fields[f], o = k * n; i < n; i++) levels[o + i] = a[i] + (b[i] - a[i]) * u; });
    const place = (i, y0, x0, d) => { const v0 = d ? x0 : y0, L = sim.size[d]; let g = sim.pos[2 * i + d] - v0; if (sim.wrap) g -= L * Math.round(g / L); return v0 + g * u; };
    for (const t of sim.types) {
      const color = look.cells[t.name], body = [], nuclei = [];
      const dark = color.map((c) => c / 2), cell = (y, x, r, a, core = dark) => { body.push([y, x, r, a, ...color]); nuclei.push([y, x, r * NUCLEUS, a, ...core]); };
      for (let i = t.start; i < t.start + t.slots; i++) {
        if (!sim.alive[i]) continue;
        const fresh = sim.made[i] === now && now >= 0, p = fresh ? sim.from[i] : i;
        const age = now + u - sim.made[i] - 1, glow = sim.made[i] < 0 ? 0 : Math.min(Math.max(1 - age / FADE, 0), 1);
        const a = (REFERENCE + (1 - REFERENCE) * glow) * scale * (fresh ? u : 1);
        cell(p < 0 ? sim.pos[2 * i] : place(i, was.pos[2 * p], was.pos[2 * p + 1], 0), p < 0 ? sim.pos[2 * i + 1] : place(i, was.pos[2 * p], was.pos[2 * p + 1], 1), sim.radius[i], a, sim.blind[i] ? BLIND : dark);
      }
      for (const d of this.deaths) {
        if (sim.type[d.i] !== t.i) continue;
        const age = now - d.t + u, r = sim.radius[d.i], k = Math.min(Math.floor(age), 2);
        if (age < 1) cell(d.y, d.x, r, look.body * (1 - age));
        if (!d.becomes && age < 3) bursts.push([d.y, d.x, r * (1 + 0.1 * age), (BURST[k] + (BURST[k + 1] - BURST[k]) * (age - k)) * scale, ...color]);
      }
      discs.push(...body, ...nuclei);
    }
    discs.push(...bursts);
    return this;
  }
}
