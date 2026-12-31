// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// Compare the browser engine with the simulator one step at a time. Every step starts from the
// simulator's recorded state, uses its recorded actions and random draws, and must reproduce its next state and reward.
//
//     node website/tools/check_steps.mjs TASK.json REFERENCE     (REFERENCE from record.py steps)

import fs from 'fs';
import { centered, Reward } from '../engine/reward.js';
import { Sim } from '../engine/sim.js';

const TOLERANCE = 1e-4; // largest error allowed, relative to the largest value of that quantity
// The direction of a contact is divided by the summed contact weight, or by 1e-6 if that is smaller. For cells
// that barely touch, the weight is itself a few units of single-precision rounding, and so is the direction.
// Those inputs may differ by this many units, because the order of operations alone changes them by as much.
const ROUNDING = 4 * 2 ** -23;
const CENTRAL = 1e-6; // a cell this close to the center of its tissue has no direction from it
const ROUNDING_OF_CUES = 1e-5; // two gradients count as equally strong if their lengths agree this closely

export function reference(path) {
  const info = JSON.parse(fs.readFileSync(`${path}.json`)), b = fs.readFileSync(`${path}.bin`), all = new Float32Array(b.buffer, b.byteOffset, b.length / 4);
  const get = (name, step = null) => {
    if (!(name in info.arrays)) return null;
    const [at, shape] = info.arrays[name], n = shape.slice(step === null ? 0 : 1).reduce((x, y) => x * y, 1), from = at + (step ?? 0) * n;
    return all.subarray(from, from + n);
  };
  return { ...info, get };
}

export function load(sim, ref, s, k) { // put the engine in the simulator's state at step k
  for (const t of sim.types) {
    const get = (v) => ref.get(`${s}/${t.name}/${v}`, k), alive = get('alive'), order = get('order'), free = get('free'), surf = get('surf'), sec = get('sec');
    sim.alive.set(alive, t.start); sim.pos.set(get('pos'), 2 * t.start);
    sim.sinceDivision.set(get('since_division'), t.start); sim.sinceBirth.set(get('since_birth'), t.start);
    t.count = 0; while (t.count < t.slots && order[t.count] >= 0) t.order[t.count] = t.start + order[t.count++];
    t.top = 0; while (t.top < t.slots && free[t.top] >= 0) t.stack[t.top] = t.start + free[t.top++];
    for (let c = 0; c < t.slots; c++) {
      t.surf.forEach((q, j) => { sim.surf[(t.start + c) * sim.S + q] = surf[c * t.surf.length + j]; });
      t.sec.forEach((q, j) => { sim.sec[(t.start + c) * sim.P + q] = sec[c * t.sec.length + j]; });
    }
    if (t.cfg.pulse) t.nextPulse = ref.get(`${s}/draw/${t.name}/pulse`, k)[2];
  }
  const F = ref.get(`${s}/fields`, k), T = ref.get(`${s}/texture`, k);
  sim.fields.forEach((f, i) => f.set(F.subarray(i * f.length, (i + 1) * f.length)));
  sim.texture.forEach((f, i) => f?.set(T.subarray(i * f.length, (i + 1) * f.length)));
  sim.schedules = sim.pack.cues.map((c, i) => {
    const v = ref.get(`${s}/cue/${i}`);
    return c.kind === 'steps' ? Array.from({ length: c.count }, (_, q) => ({ value: v[q], end: v[c.count + q] })) : Array.from(v);
  });
  sim.t = k;
}

function recorded(ref, s, k) { // the simulator's own random draws for step k
  const get = (name) => ref.get(`${s}/draw/${name}`, k), noise = get('noise');
  return {
    velocity: (t, c, d) => get(`${t.name}/velocity`)[2 * c + d],
    direction: (stage, t, child, e) => get(`${t.name}/${stage}/direction/${child.name}`).subarray(2 * e, 2 * e + 2),
    gumbel: (stage, t, e, m) => get(`${t.name}/${stage}/gumbel`)[e * t.into.length + m],
    killed: (t, c) => get(`${t.name}/killed`)[c], died: (t, c) => get(`${t.name}/died`)[c], divides: (t, c) => get(`${t.name}/divides`)[c],
    pulse: (_, t) => { const [change, interval] = get(`${t.name}/pulse`), rank = get(`${t.name}/pulse/rank`), at = get(`${t.name}/pulse/position`); return { change, interval, rank: (c) => rank[c], position: (e, d) => at[2 * e + d] }; },
    noise: (f, q) => noise[f * ref.arrays[`${s}/fields`][1][2] * ref.arrays[`${s}/fields`][1][3] + q],
  };
}

function paid(reward, k) { // a score that is paid as it changes, discounted so that the payments add up to it
  const { p } = reward.terms[0], before = k ? reward.before : 0; reward.before = reward.value; return reward.value - before / p.discount;
}

function central(pack, sim) { // the range of the reward over every direction of a cell that lies at the center of the disk, where rounding alone gives it one
  const cells = Array.from(sim.types[0].order.subarray(0, sim.types[0].count)), at = centered(sim, cells), c = at.findIndex(([y, x]) => Math.hypot(y, x) < CENTRAL); if (c < 0) return null;
  const i = 2 * cells[c], [y, x] = sim.pos.subarray(i, i + 2), values = [];
  for (let a = 0; a < 2 * Math.PI; a += Math.PI / 90) { sim.pos[i] = y - at[c][0] + 10 * CENTRAL * Math.sin(a); sim.pos[i + 1] = x - at[c][1] + 10 * CENTRAL * Math.cos(a); values.push(new Reward(pack, sim).observe(sim)); }
  sim.pos.set([y, x], i); return [Math.min(...values), Math.max(...values)];
}

export function check(pack, ref) {
  const sim = new Sim(pack), error = {}, faults = [], seen = { born: 0, lost: 0, touching: 0, tied: 0, central: 0 };
  const note = (name, a, b) => { const e = error[name] ||= { error: 0, scale: 0 }, d = Math.abs(a - b); if (!(d <= e.error)) e.error = d; if (Math.abs(b) > e.scale) e.scale = Math.abs(b); };
  let reward = null;
  for (let s = 0; s < ref.rollouts; s++) for (let k = 0; k < ref.steps - 1; k++) {
    load(sim, ref, s, k);
    if (!k) { sim.made.fill(-1); reward = new Reward(pack, sim); }
    if (ref.get(`${s}/overflow`, k)[0]) faults.push(`rollout ${s} hour ${k}: the simulator dropped neighbors`);
    sim.sense();
    for (const t of sim.types) {
      if (!t.net) continue;
      const O = ref.get(`${s}/${t.name}/obs`, k), T = ref.get(`${s}/${t.name}/tf`, k), nt = t.cfg.tf.length, no = t.x.length - nt;
      for (let c = 0; c < t.count; c++) {
        const i = t.order[c], q = i - t.start, x = sim.observe(i, t);
        for (let j = 0; j < no; j++) {
          const o = t.scalars ? null : t.obs[j]; let slack = 0;
          if (o?.kind === 'contactdir') { let top = 0; for (let m = 0; m < sim.N; m++) if (sim.alive[m]) top = Math.max(top, sim.surf[m * sim.S + o.ch]); slack = ROUNDING * top / Math.max(sim.exposure[i * sim.S + o.ch], 1e-6); }
          const e = Math.abs(x[j] - O[q * no + j]);
          if (e > 1e-4 && e <= slack) seen.touching++; else note('sensed inputs', x[j], O[q * no + j]);
        }
        if (t.vectors && t.moveAt !== undefined) { // the recorded movement is relative to the cue that was strongest in the simulator, which rounding decides when two are equally strong
          const from = t.scalars.length, lengths = (v) => Array.from(v.slice(from, from + t.vectors.length)), mine = lengths(x), theirs = lengths(O.subarray(q * no, (q + 1) * no)), m = theirs.indexOf(Math.max(...theirs));
          if (m !== mine.indexOf(Math.max(...mine))) {
            seen.tied++; sim.face(i, t, m);
            if (Math.max(...mine) - mine[m] > ROUNDING_OF_CUES * mine[m]) faults.push(`rollout ${s} hour ${k}: ${t.name} steers by a different cue`);
          }
        }
        for (let j = 0; j < nt; j++) note('cell-type vector', x[no + j], T[q * nt + j]);
        x.set(O.subarray(q * no, (q + 1) * no)); // so that the network is compared on equal inputs
        const y = t.net.run(x);
        for (const h in y) { const M = ref.get(`${s}/${t.name}/net/${h}`, k); y[h].forEach((v, j) => note('network outputs', v, M[q * y[h].length + j])); }
      }
      t.act.set(ref.get(`${s}/${t.name}/act`, k));
    }
    const was = sim.alive.slice();
    sim.chance = recorded(ref, s, k);
    sim.apply();
    for (const t of sim.types) {
      const get = (v) => ref.get(`${s}/${t.name}/${v}`, k + 1), alive = get('alive'), order = get('order'), free = get('free'), pos = get('pos'), surf = get('surf'), sec = get('sec'), sd = get('since_division'), sb = get('since_birth');
      let same = true;
      for (let c = 0; c < t.slots; c++) {
        same &&= sim.alive[t.start + c] === alive[c] && (c < t.count ? t.order[c] - t.start : -1) === order[c] && (c < t.top ? t.stack[c] - t.start : -1) === free[c];
        if (alive[c] > was[t.start + c]) seen.born++; if (alive[c] < was[t.start + c]) seen.lost++;
      }
      if (!same) { faults.push(`rollout ${s} hour ${k}: ${t.name} has ${t.count} living cells or a different order; the simulator has ${order.filter((v) => v >= 0).length}`); continue; }
      for (let q = 0; q < t.count; q++) {
        const i = t.order[q], c = i - t.start;
        for (let d = 0; d < 2; d++) { let e = sim.pos[2 * i + d] - pos[2 * c + d]; if (sim.wrap) e -= sim.size[d] * Math.round(e / sim.size[d]); note('positions', pos[2 * c + d] + e, pos[2 * c + d]); }
        t.surf.forEach((m, j) => note('surface ligand', sim.surf[i * sim.S + m], surf[c * t.surf.length + j]));
        t.sec.forEach((m, j) => note('internal ligand', sim.sec[i * sim.P + m], sec[c * t.sec.length + j]));
        note('division clock', sim.sinceDivision[i], sd[c]); note('age clock', sim.sinceBirth[i], sb[c]);
      }
    }
    reward.observe(sim); const R = ref.get(`${s}/reward`, k);
    if (R) {
      let mine = reward.sofar ? paid(reward, k) : reward.value;
      if (Math.abs(mine - R[0]) > TOLERANCE / 10 && pack.reward.terms.some((p) => p.kind === 'seca_polarity_score')) { const range = central(pack, sim); if (range) { seen.central++; mine = Math.min(Math.max(R[0], range[0]), range[1]); } }
      note('global reward', mine, R[0]);
    }
    const F = ref.get(`${s}/fields`, k + 1);
    sim.fields.forEach((f, i) => { for (let q = 0; q < f.length; q++) note('ligand fields', f[q], F[i * f.length + q]); });
  }
  for (const [name, e] of Object.entries(error)) if (!(e.error <= TOLERANCE * Math.max(e.scale, 1e-3))) faults.push(`${name}: error ${e.error.toExponential(1)} on values up to ${e.scale.toPrecision(3)}`);
  return { error, faults, seen, steps: ref.rollouts * (ref.steps - 1) };
}

if (process.argv[1] === import.meta.filename) {
  const pack = JSON.parse(fs.readFileSync(process.argv[2])), { error, faults, seen, steps } = check(pack, reference(process.argv[3]));
  const worst = Object.entries(error).map(([n, e]) => [n, e.error / Math.max(e.scale, 1e-3)]).sort((a, b) => b[1] - a[1])[0];
  console.log(`${faults.length ? 'FAIL' : 'pass'}  ${pack.task.padEnd(28)} ${String(steps).padStart(5)} steps  ${String(seen.born).padStart(4)} cells gained ${String(seen.lost).padStart(4)} lost   largest relative error ${worst[1].toExponential(1)} (${worst[0]})${seen.touching ? `; ${seen.touching} contact directions within rounding` : ''}${seen.tied ? `; ${seen.tied} equally strong cues` : ''}${seen.central ? `; ${seen.central} rewards within the rounding of a central cell` : ''}`);
  faults.slice(0, 4).forEach((f) => console.log('        ' + f)); if (faults.length > 4) console.log(`        and ${faults.length - 4} more`);
  process.exitCode = faults.length ? 1 : 0;
}
