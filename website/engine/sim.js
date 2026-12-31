// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// Runs a trained policy in the browser. One step follows BioMAREnv._step_core_impl in
// framework/biomarl/envs/adapter/marl_env.py, for the parts of the simulator that the tasks of the paper use:
// sense, act, move, exchange ligands, die, divide, differentiate, diffuse, then chance events and cues.
// Positions and fields are (y, x), as in the simulator. Files come from tools/export.py.

export function rng(seed) {
  // sfc32 (Doty-Humphrey), whose 128-bit state keeps the sequences of different seeds apart; the seed is spread over it by splitmix32.
  let h = seed >>> 0, spare = null;
  const spread = () => { h = (h + 0x9E3779B9) | 0; let t = h ^ (h >>> 16); t = Math.imul(t, 0x21F0AAAD); t ^= t >>> 15; t = Math.imul(t, 0x735A2D97); return t ^ (t >>> 15); };
  let a = spread(), b = spread(), c = spread(), d = 1;
  const u = () => {
    const t = (a + b + d) | 0;
    d = (d + 1) | 0; a = b ^ (b >>> 9); b = (c + (c << 3)) | 0; c = (c << 21) | (c >>> 11); c = (c + t) | 0;
    return (t >>> 0) / 4294967296;
  };
  for (let k = 0; k < 12; k++) u();
  const normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    const r = Math.sqrt(-2 * Math.log(1 - u())), th = 2 * Math.PI * u();
    spare = r * Math.sin(th);
    return r * Math.cos(th);
  };
  const gamma = (shape) => { // Marsaglia and Tsang (2000)
    if (shape < 1) return gamma(shape + 1) * (1 - u()) ** (1 / shape);
    const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) {
      const x = normal(), v = (1 + c * x) ** 3;
      if (v > 0 && Math.log(1 - u()) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v;
    }
  };
  const integer = (lo, hi) => lo + Math.floor(u() * (hi - lo + 1));
  return { u, normal, gamma, integer };
}

// Every random event outside the policy. The parity check replaces these with the simulator's own draws.
const chance = (r) => ({
  velocity: () => 2 * r.u() - 1,
  direction: () => [r.normal(), r.normal()],
  gumbel: () => -Math.log(-Math.log(1 - r.u() * (1 - 1e-12))),
  killed: () => r.u(), died: () => r.u(), divides: () => r.u(),
  pulse: (p) => ({ change: r.integer(...p.change), interval: r.integer(...p.interval), rank: () => r.u(), position: () => r.u() }),
  noise: () => r.normal(),
});

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const softplus = (x) => (x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x)));
const mod = (a, n) => ((a % n) + n) % n;

class Network { // Dense, LayerNorm and tanh in each hidden layer, then one linear map per kind of action
  constructor({ format, layers, heads, weights }) {
    const count = { float24: 3, float32: 4 }[format];
    if (!count) throw new Error(`unknown format of the policy weights: ${format}`);
    const s = atob(weights), n = s.length / count, bits = new Uint32Array(n); // the highest bytes of each float32, grouped by position
    for (let k = 0; k < count; k++) for (let i = 0; i < n; i++) bits[i] |= s.charCodeAt(k * n + i) << (24 - 8 * k);
    const all = new Float32Array(bits.buffer); let at = 0;
    const take = (n) => all.subarray(at, at += n);
    this.layers = layers.map(([I, O]) => ({ I, O, k: take(I * O), b: take(O), s: take(O), o: take(O), y: new Float64Array(O) }));
    this.heads = {}; this.sd = {}; this.out = {};
    for (const [h, [I, O]] of Object.entries(heads)) {
      this.heads[h] = { I, O, k: take(I * O), b: take(O) };
      this.out[h] = new Float64Array(O);
      if (h !== 'bd' && h !== 'differentiate') {
        this.sd[h] = Float64Array.from(take(O), (v) => Math.exp(h === 'move' ? Math.min(Math.max(v, -10), 6) : v));
      }
    }
    if (at !== all.length) throw new Error(`read ${at} of ${all.length} weights`);
  }
  run(x) {
    let v = x;
    for (const { I, O, k, b, s, o: shift, y } of this.layers) {
      y.set(b);
      for (let i = 0; i < I; i++) { const xi = v[i]; if (xi !== 0) for (let o = 0, p = i * O; o < O; o++) y[o] += xi * k[p + o]; }
      let m = 0, q = 0;
      for (let o = 0; o < O; o++) { m += y[o]; q += y[o] * y[o]; }
      m /= O;
      const inv = 1 / Math.sqrt(q / O - m * m + 1e-6);
      for (let o = 0; o < O; o++) y[o] = Math.tanh((y[o] - m) * inv * s[o] + shift[o]);
      v = y;
    }
    for (const h in this.heads) {
      const { I, O, k, b } = this.heads[h], y = this.out[h];
      y.set(b);
      for (let i = 0; i < I; i++) { const vi = v[i]; for (let o = 0, p = i * O; o < O; o++) y[o] += vi * k[p + o]; }
    }
    return this.out;
  }
}

export class Sim {
  constructor(pack, seed = 1) {
    const p = this.pack = pack, r = this.r = rng(seed);
    this.chance = chance(r);
    [this.H, this.W] = p.grid; this.size = p.size; this.wrap = p.boundary === 'wrap';
    this.h = [p.size[0] / this.H, p.size[1] / this.W]; this.voxel = this.h[0] * this.h[1];
    this.fieldNames = p.fields.map((f) => f.name); this.F = p.fields.length;
    const grid = () => new Float32Array(this.H * this.W);
    this.fields = p.fields.map(grid); this.gx = p.fields.map(grid); this.gy = p.fields.map(grid);
    this.tmp = grid(); this.demand = grid();
    this.line = new Float64Array(3 * Math.max(this.H, this.W)); this.acc = new Float64Array(this.W);
    this.kernels = p.fields.map((f) => ({ y: this.kernel(this.H, f.diffusion / this.h[0] ** 2), x: this.kernel(this.W, f.diffusion / this.h[1] ** 2),
      decay: Math.exp(-f.decay), on: f.diffusion > 0 }));
    this.S = p.surface.length;
    this.secreted = [...new Set(p.types.flatMap((t) => t.secreted))]; this.P = this.secreted.length;

    this.N = 0;
    this.types = p.types.map((t, i) => { const start = this.N; this.N += t.slots; return this.makeType(t, i, start); });
    const N = this.N;
    this.pos = new Float32Array(2 * N); this.vel = new Float32Array(2 * N); this.type = new Uint8Array(N); this.radius = new Float32Array(N);
    this.alive = new Uint8Array(N); this.before = new Uint8Array(N);
    this.sinceDivision = new Float32Array(N); this.sinceBirth = new Float32Array(N);
    this.made = new Int32Array(N).fill(-1); this.from = new Int32Array(N).fill(-1); // for drawing: the step that made each cell, and the cell it came from
    this.blind = new Uint32Array(N); this.blindAll = 0; // ligands that one cell, or every cell, cannot sense: one bit each, as numbered by `ligands`
    this.began = new Uint8Array(N); this.active = new Float32Array(2 * N); this.out = new Float32Array(N * this.P); // of the last step, for the reward: cells alive at its start, the movement they chose, and the ligand they released
    this.touching = new Uint8Array(N); this.heading = new Float64Array(2 * N); // whether a cell touches another, and the direction (x, y) that a steering cell moves relative to
    this.surf = new Float32Array(N * this.S); this.sec = new Float32Array(N * this.P);
    this.exposure = new Float32Array(N * this.S); this.dir = new Float32Array(2 * N * this.S);
    this.force = new Float64Array(2 * N); this.live = new Int32Array(N); this.n = 0;
    if (p.adhesion) { const at = p.adhesion.ligands.map((s) => p.surface.indexOf(s)); this.bonds = p.adhesion.affinity.flatMap((row, a) => row.map((v, b) => [at[a], at[b], v * p.adhesion.scale])).filter((q) => q[2]); this.strongest = p.adhesion.strongest ?? Infinity; }
    this.near = { n: 0, i: new Int32Array(8 * N), j: new Int32Array(8 * N), v: new Float64Array(32 * N) };
    this.at = { a: 0, b: 0, c: 0, d: 0, wa: 0, wb: 0, wc: 0, wd: 0 };
    this.t = 0;
    this.mirror = [0, 1].map((d) => p.mirror.includes(d) && r.u() < 0.5);
    for (const t of this.types) this.populate(t);
    this.texture = p.fields.map((f) => (f.texture ? this.makeTexture(f.texture) : null));
    this.schedules = p.cues.map((c) => this.schedule(c));
    this.cues(); this.fieldNoise();
  }

  // Setup -------------------------------------------------------------------------------------------

  makeType(cfg, i, start) {
    const p = this.pack, a = cfg.actions, surf = cfg.surface.map((s) => p.surface.indexOf(s)), sec = cfg.secreted.map((s) => this.secreted.indexOf(s));
    const t = { name: cfg.name, i, cfg, start, slots: cfg.slots, surf, sec, secField: cfg.secreted.map((s) => this.fieldNames.indexOf(s)),
      stack: new Int32Array(cfg.slots), top: 0, order: new Int32Array(cfg.slots), count: 0, endo: [], nact: 0, act: new Float32Array(0) };
    // Action columns, in the simulator's order.
    let k = 0; const where = {};
    if (a) {
      for (const h of ['surf_prod', 'surf_decay', 'sec_prod', 'sec_decay', 'sec_release']) { where[h] = [k, a[h]]; k += a[h].length; }
      t.rates = k;
      t.endo = a.endo.map((s) => this.fieldNames.indexOf(s)); t.endoAt = k; k += a.endo.length;
      if (a.divide) t.divideAt = k++;
      if (cfg.differentiate) { t.into = cfg.differentiate.into.map((s) => p.types.findIndex((q) => q.name === s)); t.intoAt = k; k += t.into.length; }
      if (a.die) t.dieAt = k++;
      if (a.move) { t.moveAt = k; k += 2; }
      t.nact = k; t.act = new Float32Array(cfg.slots * k);
      t.net = new Network(cfg.network);
      const cap = { surf_prod: 'prod', surf_decay: 'decay', sec_prod: 'prod', sec_decay: 'decay', sec_release: 'release' };
      t.rateCaps = Object.keys(cap).flatMap((h) => a[h].map(() => cfg.caps[cap[h]]));
      const read = (f) => { const [kind, name, end] = f.split(':'); const near = kind === 'field' || kind === 'grad', ch = (near ? this.fieldNames : p.surface).indexOf(name); return { kind, ch, bit: near ? ch : this.fieldNames.length + ch, axis: end }; };
      t.obs = cfg.observes.map(read);
      if (cfg.invariant) { // scalars, then vector lengths, dot products and cross products
        t.scalars = t.obs.filter((o) => o.kind === 'field' || o.kind === 'contact'); t.vectors = t.obs.filter((o) => o.kind === 'grad' || o.kind === 'contactdir');
        t.vec = new Float64Array(2 * t.vectors.length);
      }
      const V = t.vectors?.length ?? 0;
      t.x = new Float64Array((cfg.invariant ? t.scalars.length + V * V : t.obs.length) + cfg.tf.length);
      if (t.x.length !== cfg.network.layers[0][0]) throw new Error(`${cfg.name} senses ${t.x.length} inputs, its network takes ${cfg.network.layers[0][0]}`);
    }
    // Where each rate comes from: a fixed value, an action column, or nothing.
    const source = (h, name, cap) => {
      if (name in cfg.static[h]) return { at: -1, value: Math.min(cfg.static[h][name], cap) };
      const q = where[h] ? where[h][1].indexOf(name) : -1;
      return { at: q < 0 ? -1 : where[h][0] + q, value: 0 };
    };
    t.rate = { surf_prod: cfg.surface.map((s) => source('surf_prod', s, cfg.caps.prod)), surf_decay: cfg.surface.map((s) => source('surf_decay', s, cfg.caps.decay)),
      sec_prod: cfg.secreted.map((s) => source('sec_prod', s, cfg.caps.prod)), sec_decay: cfg.secreted.map((s) => source('sec_decay', s, cfg.caps.decay)),
      sec_release: cfg.secreted.map((s) => source('sec_release', s, cfg.caps.release)) };
    t.pinned = Object.entries(cfg.pinned ?? {}).map(([s, v]) => [p.surface.indexOf(s), v]);
    if (cfg.killed_by) t.killedBy = cfg.killed_by.map((k) => ({ ...k, ch: p.surface.indexOf(k.ligand) }));
    return t;
  }
  populate(t) {
    const { r, pos } = this, c = t.cfg, n = r.integer(...c.initial), P = c.placements;
    // Shares of the starting cells, rounded by largest remainder.
    const raw = P.map((p) => (p.fraction ?? 1 / P.length) * n), share = raw.map(Math.floor);
    const rank = raw.map((v, i) => [v - share[i], i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]);
    for (let k = 0, left = n - share.reduce((a, b) => a + b, 0); k < left; k++) share[rank[k][1]]++;
    let s = t.start;
    P.forEach((p, i) => { for (const yx of this.layout(p, share[i], c)) { for (let d = 0; d < 2; d++) pos[2 * s + d] = this.mirror[d] ? this.size[d] - yx[d] : yx[d]; this.confineCell(s++, t); } });
    for (let k = 0; k < t.slots; k++) {
      const i = t.start + k;
      this.type[i] = t.i; this.radius[i] = c.radius;
      if (k < n) { this.alive[i] = 1; for (const [q, v] of t.pinned) this.surf[i * this.S + q] = v; t.order[k] = i; this.sinceDivision[i] = r.u() * c.min_division_time; this.sinceBirth[i] = r.u() * c.min_death_time; }
      t.stack[k] = t.start + (n + k) % t.slots;
    }
    t.count = n; t.top = t.slots - n;
    if (c.pulse) t.nextPulse = r.integer(...c.pulse.interval);
  }
  layout(p, n, c) {
    const { r, size } = this, center = p.center ?? size.map((v) => v / 2), out = [];
    const around = (radius, th) => [mod(center[0] + radius * Math.sin(th), size[0]), mod(center[1] + radius * Math.cos(th), size[1])];
    if (p.mode === 'annulus' && p.spacing === 'hex') return this.hexagon(p, n, c.slots, center);
    if (p.mode === 'annulus') {
      const a = p.radius_min ?? 0, b = p.radius_max;
      for (let i = 0; i < n; i++) out.push(p.spacing === 'equal' ? around((a + b) / 2, 2 * Math.PI * i / n) : around(Math.sqrt(a * a + r.u() * (b * b - a * a)), 2 * Math.PI * r.u()));
      return out;
    }
    const lo = p.mode === 'box' ? p.min : [0, 0], hi = p.mode === 'box' ? p.max : size, span = [hi[0] - lo[0], hi[1] - lo[1]];
    if (p.mode === 'box' && p.spacing === 'equal') {
      const flat = span.map((v) => Math.abs(v) <= 1e-8), rows = flat[0] ? 1 : flat[1] ? n : Math.min(Math.max(Math.ceil(Math.fround(Math.sqrt(Math.fround(n * span[0] / span[1])))), 1), n);
      const cols = flat[1] ? 1 : flat[0] ? n : Math.max(Math.ceil(n / rows), 1);
      for (let i = 0; i < n; i++) out.push([lo[0] + (Math.floor(i / cols) + 0.5) * span[0] / rows, lo[1] + (i % cols + 0.5) * span[1] / cols]);
      return out;
    }
    const inset = p.mode === 'uniform' && !this.wrap && !c.stationary ? c.radius : 0;
    for (let i = 0; i < n; i++) out.push([0, 1].map((d) => lo[d] + inset + r.u() * (span[d] - 2 * inset)));
    return out;
  }
  hexagon(p, n, slots, center) { // closed hexagonal shells from the center outward, at a random angle
    let shell = 0; while (1 + 3 * shell * (shell + 1) < slots) shell++;
    const cells = [];
    for (let q = -shell; q <= shell; q++) for (let s = -shell; s <= shell; s++) {
      const ring = Math.max(Math.abs(q), Math.abs(s), Math.abs(q + s)), y = q + 0.5 * s, x = Math.sqrt(3) * 0.5 * s;
      if (ring <= shell) cells.push([ring, Math.atan2(x, y), y, x]);
    }
    cells.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    cells.length = slots;
    const scale = p.radius_max / Math.max(...cells.map((c) => Math.hypot(c[2], c[3])), 1), th = 2 * Math.PI * this.r.u(), C = Math.cos(th), S = Math.sin(th);
    return cells.slice(0, n).map(([, , y, x]) => [mod(center[0] + scale * (C * y - S * x), this.size[0]), mod(center[1] + scale * (S * y + C * x), this.size[1])]);
  }
  makeTexture({ scale, kernel }) { // a smoothed random multiplier, fixed for the run
    const { H, W } = this, sigma = kernel <= 1 ? 0 : (kernel - 1) / 6, R = Math.ceil(3 * sigma), k = [];
    for (let q = -R; q <= R; q++) k.push(sigma ? Math.exp(-0.5 * (q / sigma) ** 2) : 1);
    const total = k.reduce((a, b) => a + b);
    let a = Float64Array.from({ length: H * W }, () => this.r.normal());
    for (const [dy, dx] of [[1, 0], [0, 1]]) {
      const b = new Float64Array(H * W);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) for (let q = -R; q <= R; q++) b[y * W + x] += k[q + R] / total * a[mod(y + q * dy, H) * W + mod(x + q * dx, W)];
      a = b;
    }
    const mean = (v) => v.reduce((x, y) => x + y) / v.length, m = mean(a), sd = Math.sqrt(mean(a.map((v) => (v - m) ** 2)));
    const f = a.map((v) => Math.max(1 + scale * (v - m) / sd, 1e-6)), level = mean(f);
    return Float32Array.from(f, (v) => v / level);
  }
  schedule(c) {
    const { r } = this;
    if (c.kind === 'steps') {
      let end = 0;
      return Array.from({ length: c.count }, () => ({ value: c.value[0] + r.u() * (c.value[1] - c.value[0]), end: end += r.integer(...c.interval) }));
    }
    if (c.kind === 'pulses') { // distinct starting times, so at least one hour separates pulses
      const slots = Array.from({ length: c.horizon - c.tail - c.count * c.width + 1 }, (_, i) => i), picked = [];
      for (let i = 0; i < c.count; i++) picked.push(...slots.splice(r.integer(0, slots.length - 1), 1));
      return picked.sort((a, b) => a - b).map((s, i) => s + i * c.width);
    }
    return null;
  }

  // External fields ---------------------------------------------------------------------------------

  cues() {
    const { H, W, t } = this;
    this.pack.cues.forEach((c, i) => {
      const F = this.fields[this.fieldNames.indexOf(c.field)], s = this.schedules[i];
      if (c.kind === 'steps') F.fill((s.find((q) => t < q.end) ?? s[s.length - 1]).value);
      else if (c.kind === 'ramp') {
        const n = c.axis ? W : H, on = c.until === null || t < c.until;
        for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const g = ((c.axis ? x : y) + 0.5) / n; F[y * W + x] = on ? c.amplitude * (c.descending ? 1 - g : g) : 0; }
      } else {
        const on = s.some((q) => t >= q && t < q + c.width) ? 1 : 0;
        for (let y = 0; y < H; y++) F.fill(y * this.h[0] < c.edge ? on : 0, y * W, (y + 1) * W);
      }
    });
  }
  fieldNoise() {
    this.pack.fields.forEach((f, i) => {
      const F = this.fields[i], T = this.texture[i];
      if (f.noise) for (let k = 0; k < F.length; k++) F[k] *= Math.max(1 + f.noise.sigma * this.chance.noise(i, k), 0) / f.noise.mean;
      if (T) for (let k = 0; k < F.length; k++) F[k] *= T[k];
    });
  }

  // Diffusion ---------------------------------------------------------------------------------------

  kernel(n, D) { // lattice heat kernel: what the simulator's spectral solvers apply, as a symmetric convolution
    const L = this.wrap ? n : 2 * n, k = []; let top = 0;
    for (let x = 0; x <= L / 2; x++) {
      let s = 0;
      for (let q = 0; q < L; q++) s += Math.exp(-D * (2 - 2 * Math.cos(2 * Math.PI * q / L))) * Math.cos(2 * Math.PI * q * x / L);
      s /= L; if (x === 0) top = s;
      if (s < 1e-8 * top) break;
      k.push(s);
    }
    if (k.length - 1 === L / 2) k[L / 2] *= 0.5; // the antipode is reached from both sides
    return Float64Array.from(k);
  }
  diffuse(f) {
    const { H, W, wrap, line, acc, tmp: T } = this, F = this.fields[f], { y: ky, x: kx, decay, on } = this.kernels[f];
    if (!on) { if (decay !== 1) for (let i = 0; i < F.length; i++) F[i] *= decay; return; }
    const at = (i, n) => (wrap ? mod(i, n) : i < 0 ? -1 - i : i >= n ? 2 * n - 1 - i : i);
    const Rx = kx.length - 1, Ry = ky.length - 1;
    for (let y = 0; y < H; y++) {
      const b = y * W;
      for (let x = -Rx; x < W + Rx; x++) line[x + Rx] = F[b + (x >= 0 && x < W ? x : at(x, W))];
      for (let x = 0; x < W; x++) { const c = x + Rx; let s = kx[0] * line[c]; for (let q = 1; q <= Rx; q++) s += kx[q] * (line[c - q] + line[c + q]); T[b + x] = s; }
    }
    for (let y = 0; y < H; y++) {
      const b = y * W;
      for (let x = 0; x < W; x++) acc[x] = ky[0] * T[b + x];
      for (let q = 1; q <= Ry; q++) { const u = at(y - q, H) * W, d = at(y + q, H) * W, k = ky[q]; for (let x = 0; x < W; x++) acc[x] += k * (T[u + x] + T[d + x]); }
      for (let x = 0; x < W; x++) F[b + x] = Math.max(acc[x] * decay, 0);
    }
  }

  // Sensing -----------------------------------------------------------------------------------------

  axis(p, n, h) {
    let g = p / h - 0.5, lo, up;
    if (this.wrap) { const f = Math.floor(g); g -= f; lo = mod(f, n); up = (lo + 1) % n; }
    else { g = Math.min(Math.max(g, 0), n - 1); lo = Math.floor(g); up = Math.min(lo + 1, n - 1); g -= lo; }
    this.lo = lo; this.up = up; return g;
  }
  stencil(i) { // the four voxels around a cell and their weights
    const s = this.at, fy = this.axis(this.pos[2 * i], this.H, this.h[0]), y0 = this.lo * this.W, y1 = this.up * this.W;
    const fx = this.axis(this.pos[2 * i + 1], this.W, this.h[1]), x0 = this.lo, x1 = this.up;
    s.a = y0 + x0; s.b = y0 + x1; s.c = y1 + x0; s.d = y1 + x1;
    s.wa = (1 - fy) * (1 - fx); s.wb = (1 - fy) * fx; s.wc = fy * (1 - fx); s.wd = fy * fx;
    return s;
  }
  gradients() {
    const { H, W, wrap } = this, ix = 0.5 / this.h[1], iy = 0.5 / this.h[0];
    for (let f = 0; f < this.F; f++) {
      const F = this.fields[f], X = this.gx[f], Y = this.gy[f];
      for (let y = 0; y < H; y++) {
        const b = y * W, u = (y + 1 < H ? y + 1 : wrap ? 0 : y) * W, d = (y > 0 ? y - 1 : wrap ? H - 1 : y) * W;
        for (let x = 0; x < W; x++) {
          const l = x > 0 ? x - 1 : wrap ? W - 1 : x, r = x + 1 < W ? x + 1 : wrap ? 0 : x;
          X[b + x] = (F[b + r] - F[b + l]) * ix; Y[b + x] = (F[u + x] - F[d + x]) * iy;
        }
      }
    }
  }
  // Every pair of living cells within contact reach, once: unit vector, weight, overlap. Repulsion leaves
  // many pairs exactly at contact distance, where the weight is rounding error that the policies still
  // sense as a direction. The arithmetic therefore rounds to single precision wherever the simulator does.
  neighbors() {
    const { pos, radius, wrap, live, near } = this, [sy, sx] = this.size, pad = this.pack.adhesion_pad, f = Math.fround;
    const nearest = (v, L) => { const q = f(v + 0.5 * L); return f((q < 0 ? f(q + L) : q >= L ? q - L : q) - 0.5 * L); };
    let n = 0, k = 0;
    for (const t of this.types) for (let c = 0; c < t.count; c++) live[n++] = t.order[c];
    this.n = n; this.touching.fill(0);
    for (let a = 0; a < n; a++) {
      const i = live[a], yi = pos[2 * i], xi = pos[2 * i + 1], ri = f(radius[i] + pad);
      for (let b = a + 1; b < n; b++) {
        const j = live[b]; let dy = pos[2 * j] - yi, dx = pos[2 * j + 1] - xi;
        if (wrap) { dy -= sy * Math.round(dy / sy); dx -= sx * Math.round(dx / sx); }
        const reach = f(ri + radius[j]);
        if (dy * dy + dx * dx > reach * reach + 1e-4) continue;
        dy = f(pos[2 * j] - yi); dx = f(pos[2 * j + 1] - xi);
        if (wrap) { dy = nearest(dy, sy); dx = nearest(dx, sx); }
        const d = f(Math.sqrt(f(f(dy * dy) + f(dx * dx))));
        if (d > reach) continue;
        if (d <= f(radius[i] + radius[j])) this.touching[i] = this.touching[j] = 1;
        if (k === near.i.length) for (const q of ['i', 'j', 'v']) { const old = near[q]; near[q] = new old.constructor(2 * old.length); near[q].set(old); }
        const q = 1 / Math.max(d, 1e-6), v = near.v, p = 4 * k;
        near.i[k] = i; near.j[k] = j; v[p] = dy * q; v[p + 1] = dx * q; v[p + 2] = f(1 - f(d / reach)); v[p + 3] = Math.max(radius[i] + radius[j] - d, 0);
        k++;
      }
    }
    near.n = k;
  }
  contacts(direction) { // surface ligand on neighbors, weighted by contact, and where it lies
    const { S, exposure: E, dir: D, surf, near } = this;
    E.fill(0); if (direction) D.fill(0);
    for (let k = 0; k < near.n; k++) {
      const i = near.i[k] * S, j = near.j[k] * S, uy = near.v[4 * k], ux = near.v[4 * k + 1], w = near.v[4 * k + 2];
      for (let s = 0; s < S; s++) {
        const a = w * surf[j + s], b = w * surf[i + s];
        E[i + s] += a; E[j + s] += b;
        if (direction) { const p = 2 * (i + s), r = 2 * (j + s); D[p] += a * uy; D[p + 1] += a * ux; D[r] -= b * uy; D[r + 1] -= b * ux; }
      }
    }
    if (direction) for (let k = 0; k < E.length; k++) if (E[k] !== 0) { const q = 1 / Math.max(E[k], 1e-6); D[2 * k] *= q; D[2 * k + 1] *= q; }
  }
  get ligands() { // what policies sense, with the types of cell that sense it: levels and gradients of secreted ligands, amounts and directions of surface ligands
    return [...this.fieldNames, ...this.pack.surface].map((name, bit) => ({ name, bit, types: this.types.filter((t) => t.obs?.some((o) => o.bit === bit)).map((t) => t.name) })).filter((l) => l.types.length);
  }
  sense() { this.gradients(); this.neighbors(); if (this.S) this.contacts(true); }
  sensed(o, i, y) { // one entry of a cell's inputs; `y` picks the component of a vector
    const s = this.at;
    // Loss of sensing: the level and the gradient of the ligand read zero. Daughters inherit it, as they do a mutation in the simulator.
    if ((this.blind[i] | this.blindAll) >>> o.bit & 1) return 0;
    if (o.kind === 'contact') return this.exposure[i * this.S + o.ch];
    if (o.kind === 'contactdir') return this.dir[2 * (i * this.S + o.ch) + (y ? 0 : 1)];
    const G = o.kind === 'field' ? this.fields[o.ch] : y ? this.gy[o.ch] : this.gx[o.ch];
    return G[s.a] * s.wa + G[s.b] * s.wb + G[s.c] * s.wc + G[s.d] * s.wd;
  }
  face(i, t, m) { const x = t.vec[2 * m], y = t.vec[2 * m + 1], L = Math.hypot(x, y); this.heading[2 * i] = L ? x / L : 0; this.heading[2 * i + 1] = L ? y / L : 0; return m; }
  observe(i, t) {
    const x = t.x; let k = 0;
    this.stencil(i);
    if (t.scalars) {
      const v = t.vec, V = t.vectors.length;
      for (const o of t.scalars) x[k++] = this.sensed(o, i, false);
      for (let a = 0; a < V; a++) { v[2 * a] = this.sensed(t.vectors[a], i, false); v[2 * a + 1] = this.sensed(t.vectors[a], i, true); x[k++] = Math.hypot(v[2 * a], v[2 * a + 1]); }
      const pairs = V * (V - 1) / 2;
      for (let a = 0; a < V; a++) for (let b = a + 1; b < V; b++, k++) {
        x[k] = v[2 * a] * v[2 * b] + v[2 * a + 1] * v[2 * b + 1];
        x[k + pairs] = v[2 * a] * v[2 * b + 1] - v[2 * a + 1] * v[2 * b];
      }
      k += pairs;
      if (t.moveAt !== undefined) { // the strongest cue sets the direction
        let top = 0, m = 0;
        for (let a = 0; a < V; a++) { const q = Math.hypot(v[2 * a], v[2 * a + 1]); if (q > top) { top = q; m = a; } }
        this.face(i, t, m);
      }
    } else for (const o of t.obs) x[k++] = this.sensed(o, i, o.axis === 'y');
    for (const v of t.cfg.tf) x[k++] = v;
    return x;
  }

  // Acting ------------------------------------------------------------------------------------------

  decide() {
    const { r } = this, eps = 1e-6, squash = (mu, sd, cap) => cap * Math.min(Math.max(sigmoid(mu + sd * r.normal()), eps), 1 - eps);
    for (const t of this.types) {
      if (!t.net) continue;
      const { act: A, rateCaps } = t, sd = t.net.sd, caps = t.cfg.caps;
      for (let c = 0; c < t.count; c++) {
        const i = t.order[c], b = (i - t.start) * t.nact, o = t.net.run(this.observe(i, t));
        for (let q = 0; q < t.rates; q++) A[b + q] = squash(o.rates[q], sd.rates[q], rateCaps[q]);
        for (let q = 0; q < t.endo.length; q++) A[b + t.endoAt + q] = squash(o.endo[q], sd.endo[q], caps.endo);
        let q = 0;
        if (t.divideAt !== undefined) A[b + t.divideAt] = r.u() < sigmoid(o.bd[q++]) ? 1 : 0;
        if (t.dieAt !== undefined) A[b + t.dieAt] = r.u() < sigmoid(o.bd[q]) ? 1 : 0;
        if (t.into) {
          let sum = 0; const g = t.into.map((_, m) => { const v = Math.max(r.gamma(softplus(o.differentiate[m]) + 1e-3), 1e-12); sum += v; return v; });
          g.forEach((v, m) => { A[b + t.intoAt + m] = v / sum; });
        }
        if (t.moveAt !== undefined && t.vectors) { // a weighted sum of the sensed gradients, kept below the largest speed, along and across the heading
          let x = 0, y = 0; const X = this.heading[2 * i], Y = this.heading[2 * i + 1];
          for (let a = 0; a < t.vectors.length; a++) { const w = o.move[a] + sd.move[a] * r.normal(); x += w * t.vec[2 * a]; y += w * t.vec[2 * a + 1]; }
          const q = 1 / (1 + Math.hypot(x, y) / t.cfg.vmax);
          A[b + t.moveAt] = q * (x * X + y * Y); A[b + t.moveAt + 1] = q * (y * X - x * Y);
        } else if (t.moveAt !== undefined) for (let d = 0; d < 2; d++) A[b + t.moveAt + d] = t.cfg.vmax * Math.min(Math.max(Math.tanh(o.move[d] + sd.move[d] * r.normal()), -0.999), 0.999);
      }
    }
  }

  // Cells -------------------------------------------------------------------------------------------

  mechanics() {
    const { pos, vel, force: F, near } = this, { k_repulsion: kR, k_adhesion: kA } = this.pack;
    F.fill(0);
    for (const t of this.types) for (let c = 0; c < t.count; c++) {
      const i = t.order[c], b = (i - t.start) * t.nact + t.moveAt, v = t.cfg.vmax, random = t.cfg.random_velocity;
      if (t.vectors && t.moveAt !== undefined) {
        const go = t.cfg.moves_in_contact && !this.touching[i] ? 0 : 1, along = go * t.act[b], across = go * t.act[b + 1], q = Math.min(1, v / (Math.hypot(along, across) || 1)), X = this.heading[2 * i], Y = this.heading[2 * i + 1];
        vel[2 * i] = q * (along * Y + across * X); vel[2 * i + 1] = q * (along * X - across * Y);
      } else for (let d = 0; d < 2; d++) {
        const want = t.cfg.stationary ? 0 : random ? random * this.chance.velocity(t, i - t.start, d) : t.moveAt !== undefined ? t.act[b + d] : 0;
        vel[2 * i + d] = t.cfg.moves_in_contact && !this.touching[i] ? 0 : Math.min(Math.max(want, -v), v);
      }
    }
    this.active.set(vel);
    if (kR || kA || this.bonds) for (let k = 0; k < near.n; k++) {
      const i = near.i[k], j = near.j[k];
      if (!this.types[this.type[i]].cfg.contact_forces || !this.types[this.type[j]].cfg.contact_forces) continue;
      const p = 4 * k, uy = near.v[p], ux = near.v[p + 1], overlap = near.v[p + 3];
      let a = kA * near.v[p + 2] - kR * overlap, b = a;
      if (this.bonds && !(kR && overlap > 0)) { // adhesion between surface ligands, which never pulls cells that already touch
        const I = i * this.S, J = j * this.S, s = this.surf; let there = 0, back = 0;
        for (const [m, n, v] of this.bonds) { there += v * s[I + m] * s[J + n]; back += v * s[J + m] * s[I + n]; }
        a += Math.min(there, this.strongest) * near.v[p + 2]; b += Math.min(back, this.strongest) * near.v[p + 2];
      }
      if (kR && overlap > 0) { a -= Math.max(vel[2 * i] * uy + vel[2 * i + 1] * ux, 0); b -= Math.max(-(vel[2 * j] * uy + vel[2 * j + 1] * ux), 0); }
      F[2 * i] += a * uy; F[2 * i + 1] += a * ux; F[2 * j] -= b * uy; F[2 * j + 1] -= b * ux;
    }
    for (const t of this.types) {
      if (t.cfg.stationary) continue;
      for (let c = 0; c < t.count; c++) for (let d = 0, i = t.order[c]; d < 2; d++) {
        const L = this.size[d], k = 2 * i + d, v = vel[k] += F[k];
        if (this.wrap) pos[k] = mod(pos[k] + v, L);
        else { const lo = Math.min(this.radius[i], L / 2); pos[k] = Math.min(Math.max(Math.min(Math.max(pos[k], lo), L - lo) + v, lo), L - lo); }
      }
    }
  }
  exchange(t) { // surface ligand, internal ligand, secretion, then uptake, for one cell type
    const { S, P, surf, sec } = this, A = t.act, get = (r, b) => (r.at < 0 ? r.value : A[b + r.at]);
    const { surf_prod: sp, surf_decay: sd, sec_prod: cp, sec_decay: cd, sec_release: cr } = t.rate;
    for (let c = 0; c < t.count; c++) {
      const i = t.order[c], b = (i - t.start) * t.nact;
      for (let q = 0; q < t.surf.length; q++) {
        const k = i * S + t.surf[q], rate = Math.max(get(sd[q], b), 0.01), e = Math.exp(-rate);
        surf[k] = surf[k] * e + get(sp[q], b) / rate * (1 - e);
      }
      for (const [q, v] of t.pinned) surf[i * S + q] = v;
      if (!t.sec.length) continue;
      const w = this.stencil(i);
      for (let q = 0; q < t.sec.length; q++) {
        const at = i * P + t.sec[q], r = get(cr[q], b), k = Math.max(get(cd[q], b) + r, 0.01), e = Math.exp(-k), f = (1 - e) / k;
        const steady = get(cp[q], b) / k, c0 = sec[at], out = r * (c0 * f + steady * (1 - f)) / this.voxel, G = this.fields[t.secField[q]];
        this.out[at] = out * this.voxel;
        sec[at] = c0 * e + steady * (1 - e);
        G[w.a] += out * w.wa; G[w.b] += out * w.wb; G[w.c] += out * w.wc; G[w.d] += out * w.wd;
      }
    }
    for (let q = 0; q < t.endo.length; q++) {
      const G = this.fields[t.endo[q]], D = this.demand; D.fill(0);
      for (let c = 0; c < t.count; c++) {
        const i = t.order[c], w = this.stencil(i), u = A[(i - t.start) * t.nact + t.endoAt + q] * (G[w.a] * w.wa + G[w.b] * w.wb + G[w.c] * w.wc + G[w.d] * w.wd);
        D[w.a] += u * w.wa; D[w.b] += u * w.wb; D[w.c] += u * w.wc; D[w.d] += u * w.wd;
      }
      for (let k = 0; k < G.length; k++) if (D[k] > 0) G[k] = Math.max(G[k] - D[k] / this.voxel, 0);
    }
  }
  confineCell(i, t) {
    if (this.wrap || t.cfg.stationary) return;
    for (let d = 0; d < 2; d++) { const L = this.size[d], lo = Math.min(t.cfg.radius, L / 2); this.pos[2 * i + d] = Math.min(Math.max(this.pos[2 * i + d], lo), L - lo); }
  }
  remove(t, dies) { // free the slots of the cells that `dies(slot)` picks, lowest slot first
    let gone = 0, kept = 0;
    for (let k = 0; k < t.slots; k++) {
      const i = t.start + k;
      if (!this.alive[i] || !dies(i, k)) continue;
      this.alive[i] = 0; t.stack[t.top + gone++] = i;
      this.surf.fill(0, i * this.S, (i + 1) * this.S); this.sec.fill(0, i * this.P, (i + 1) * this.P);
      this.sinceDivision[i] = this.sinceBirth[i] = 0;
    }
    if (!gone) return 0;
    t.top += gone;
    for (let c = 0; c < t.count; c++) if (this.alive[t.order[c]]) t.order[kept++] = t.order[c];
    t.count = kept;
    return gone;
  }
  add(t, n) { // take n free slots, in the simulator's order
    const from = t.top -= n, slots = t.stack.slice(from, from + n);
    for (const i of slots) { this.alive[i] = 1; t.order[t.count++] = i; this.sinceDivision[i] = this.sinceBirth[i] = 0; this.made[i] = this.t; this.from[i] = -1; this.blind[i] = 0; }
    return slots;
  }
  choose(t, i, stage, event) { // which type a differentiating cell becomes: a draw weighted by its action
    const b = (i - t.start) * t.nact + t.intoAt; let sum = 0, best = -Infinity, to = 0;
    for (let m = 0; m < t.into.length; m++) sum += Math.max(t.act[b + m], 0);
    t.into.forEach((c, m) => {
      const p = sum > 0 ? Math.max(t.act[b + m], 0) / sum : +(c === t.i), g = Math.log(Math.min(Math.max(p, 1e-12), 1)) + this.chance.gumbel(stage, t, event, m);
      if (g > best) { best = g; to = c; }
    });
    return to;
  }
  divide(t, parents, stage) { // place a daughter one radius away and halve what both can hold; returns the cells that divided
    const { pos, surf, sec, S, P } = this, divided = [], stem = t.into && t.cfg.differentiate.stem;
    const fate = parents.map((i, e) => (stem ? this.choose(t, i, stage, e) : t.i));
    for (const c of stem ? t.into : [t.i]) {
      const child = this.types[c], mine = parents.filter((_, e) => fate[e] === c), n = Math.min(child.top, mine.length), slots = this.add(child, n);
      for (let e = 0; e < n; e++) {
        const i = mine[e], j = slots[e], v = this.chance.direction(stage, t, child, e), L = Math.hypot(v[0], v[1]);
        this.from[j] = i; this.blind[j] = this.blind[i];
        for (let d = 0; d < 2; d++) {
          const q = pos[2 * i + d] + (L > 0 ? v[d] / L : d ? 0 : 1) * this.radius[i];
          pos[2 * j + d] = this.wrap ? mod(q, this.size[d]) : Math.min(Math.max(q, 0), this.size[d]);
        }
        for (const s of t.surf) if (child.surf.includes(s)) surf[j * S + s] = surf[i * S + s] *= 0.5;
        for (const s of t.sec) if (child.sec.includes(s)) sec[j * P + s] = sec[i * P + s] *= 0.5;
        this.sinceDivision[i] = 0; divided.push(i);
        this.confineCell(j, child);
      }
    }
    return divided;
  }
  lineage() { // policy-driven division, then differentiation in place of cells that were already there
    const dividing = [], chosen = new Set();
    for (const t of this.types) {
      if (t.divideAt === undefined) continue;
      const room = t.top > 0 || (t.into && t.cfg.differentiate.stem && t.into.some((c) => this.types[c].top > 0));
      const parents = room ? Array.from(t.order.subarray(0, t.count)).filter((i) => this.sinceDivision[i] >= t.cfg.min_division_time && t.act[(i - t.start) * t.nact + t.divideAt] > 0.5) : [];
      parents.forEach((i) => chosen.add(i)); dividing.push([t, parents]);
    }
    const divided = new Set(dividing.flatMap(([t, parents]) => this.divide(t, parents, 'policy')));
    for (const t of this.types) {
      if (!t.into || t.cfg.differentiate.stem) continue;
      const fate = new Map();
      for (let k = 0; k < t.slots; k++) { const i = t.start + k; if (this.before[i] && this.alive[i] && !chosen.has(i)) { const to = this.choose(t, i, 'differentiate', k); if (to !== t.i) fate.set(i, to); } }
      const left = new Set();
      for (const c of t.into) {
        if (c === t.i) continue;
        const child = this.types[c], mine = [...fate].filter(([, to]) => to === c).map(([i]) => i), n = Math.min(child.top, mine.length), slots = this.add(child, n);
        for (let e = 0; e < n; e++) { const i = mine[e], j = slots[e]; this.pos[2 * j] = this.pos[2 * i]; this.pos[2 * j + 1] = this.pos[2 * i + 1]; this.from[j] = i; this.blind[j] = this.blind[i]; left.add(i); }
      }
      if (left.size) this.remove(t, (i) => left.has(i));
    }
    for (let i = 0; i < this.N; i++) if (this.alive[i]) {
      const fresh = !this.before[i];
      this.sinceDivision[i] = fresh || divided.has(i) ? 0 : this.sinceDivision[i] + 1; this.sinceBirth[i] = fresh ? 0 : this.sinceBirth[i] + 1;
    }
  }
  events() { // killing by ligand, chance death, chance division, then sudden changes in population size
    const { types } = this, growing = [];
    if (types.some((t) => t.killedBy)) { this.neighbors(); this.contacts(false); }
    for (const t of types) {
      const c = t.cfg;
      if (t.killedBy) this.remove(t, (i, k) => {
        let survive = 1;
        for (const q of t.killedBy) survive *= 1 - sigmoid(q.steepness * (this.exposure[i * this.S + q.ch] - q.midpoint));
        return this.chance.killed(t, k) < 1 - survive;
      });
      if (c.death_probability) this.remove(t, (i, k) => this.sinceBirth[i] >= c.min_death_time && this.chance.died(t, k) < c.death_probability);
      if (c.divide_probability) growing.push([t, Array.from(t.order.subarray(0, t.count)).filter((i) => this.sinceDivision[i] >= c.min_division_time && this.chance.divides(t, i - t.start) < c.divide_probability)]);
    }
    for (const [t, parents] of growing) this.divide(t, parents, 'growth');
    for (const t of types) if (t.cfg.pulse && this.t === t.nextPulse) this.pulse(t);
  }
  pulse(t) {
    const p = t.cfg.pulse, draw = this.chance.pulse(p, t), goal = Math.min(Math.max(t.count + draw.change, p.alive[0]), p.alive[1]);
    if (goal < t.count) {
      const rank = Array.from(t.order.subarray(0, t.count), (i) => [draw.rank(i - t.start), i]).sort((a, b) => a[0] - b[0]);
      const gone = new Set(rank.slice(0, t.count - goal).map((q) => q[1]));
      this.remove(t, (i) => gone.has(i));
    } else {
      const inset = this.wrap || t.cfg.stationary ? 0 : t.cfg.radius;
      this.add(t, Math.min(goal - t.count, t.top)).forEach((i, e) => { for (let d = 0; d < 2; d++) this.pos[2 * i + d] = inset + draw.position(e, d) * (this.size[d] - 2 * inset); });
    }
    t.nextPulse = p.repeat ? this.t + draw.interval : -1;
  }

  // One step ----------------------------------------------------------------------------------------

  apply() {
    this.began.set(this.alive); this.out.fill(0);
    this.texture.forEach((T, i) => { if (T) for (let k = 0, F = this.fields[i]; k < F.length; k++) F[k] /= Math.max(T[k], 1e-6); });
    this.mechanics();
    for (const t of this.types) {
      this.exchange(t);
      if (t.dieAt !== undefined) this.remove(t, (i, k) => this.sinceBirth[i] >= t.cfg.min_death_time && t.act[k * t.nact + t.dieAt] > 0.5);
      this.before.set(this.alive.subarray(t.start, t.start + t.slots), t.start);
    }
    this.lineage();
    for (let f = 0; f < this.F; f++) this.diffuse(f);
    this.events();
    this.t++;
    this.cues(); this.fieldNoise();
  }
  step() { this.sense(); this.decide(); this.apply(); }
}
