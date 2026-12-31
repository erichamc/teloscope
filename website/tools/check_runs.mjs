// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// Compare whole rollouts of the browser engine with rollouts of the simulator. Both start from their own
// random layouts and use their own random numbers, so only averages over rollouts can agree.
//
//     node website/tools/check_runs.mjs TASK.json REFERENCE [table]     (REFERENCE from record.py runs)

import fs from 'fs';
import { Sim } from '../engine/sim.js';
import { reference } from './check_steps.mjs';

const pack = JSON.parse(fs.readFileSync(process.argv[2])), ref = reference(process.argv[3]), probe = new Sim(pack);
const hours = [...new Set([0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1].map((f) => Math.round(f * (ref.steps - 1))))];

function measure(cells, level, unevenness) { // cells: [y, x, type, radius]
  const out = {}, [H, W] = probe.size, n = pack.types.map(() => 0), same = n.slice(), other = n.slice(), root = cells.map((_, i) => i);
  const find = (i) => { while (root[i] !== i) i = root[i] = root[root[i]]; return i; };
  let y0 = 0, x0 = 0; // where the cells sit in the world
  cells.forEach(([y, x, t, r], i) => {
    n[t]++; y0 += Math.cos(2 * Math.PI * y / H); x0 += Math.cos(2 * Math.PI * x / W);
    for (let j = i + 1; j < cells.length; j++) {
      const [v, u, s, q] = cells[j]; let dy = v - y, dx = u - x;
      if (probe.wrap) { dy -= H * Math.round(dy / H); dx -= W * Math.round(dx / W); }
      const d = Math.hypot(dy, dx) / (r + q);
      if (d < 1.4) { if (s === t) { same[t] += 2; } else { other[t]++; other[s]++; } }
      if (d < 1.2) root[find(i)] = find(j);
    }
  });
  pack.types.forEach((t, k) => {
    out[`${t.name} cells`] = n[k];
    if (n[k]) { out[`${t.name} same-type neighbors`] = same[k] / n[k]; if (pack.types.length > 1) out[`${t.name} other-type neighbors`] = other[k] / n[k]; }
  });
  out.groups = cells.filter((_, i) => find(i) === i).length;
  if (cells.length) { out['position along y'] = y0 / cells.length; out['position along x'] = x0 / cells.length; }
  pack.fields.forEach((f, k) => { out[`${f.name} level`] = level[k]; out[`${f.name} unevenness`] = unevenness[k]; });
  return out;
}
const python = (s, k) => {
  const cells = [];
  pack.types.forEach((t, i) => { const alive = ref.get(`${s}/${t.name}/alive`, k), pos = ref.get(`${s}/${t.name}/pos`, k); for (let c = 0; c < t.slots; c++) if (alive[c]) cells.push([pos[2 * c], pos[2 * c + 1], i, t.radius]); });
  return measure(cells, ref.get(`${s}/level`, k), ref.get(`${s}/unevenness`, k));
};
const browser = (sim) => {
  const cells = [], level = [], unevenness = [];
  for (let i = 0; i < sim.N; i++) if (sim.alive[i]) cells.push([sim.pos[2 * i], sim.pos[2 * i + 1], sim.type[i], sim.radius[i]]);
  for (const F of sim.fields) { let m = 0, q = 0; for (const v of F) m += v; m /= F.length; for (const v of F) q += (v - m) ** 2; level.push(m); unevenness.push(Math.sqrt(q / F.length) / Math.max(m, 1e-9)); }
  return measure(cells, level, unevenness);
};

const P = hours.map(() => []), B = hours.map(() => []), start = performance.now();
for (let s = 0; s < ref.rollouts; s++) {
  hours.forEach((k, h) => P[h].push(python(s, k)));
  const sim = new Sim(pack, 7919 * (ref.first + s + 1));
  for (let k = 0; k < ref.steps; k++) { const h = hours.indexOf(k); if (h >= 0) B[h].push(browser(sim)); if (k < ref.steps - 1) sim.step(); }
}
const seconds = (performance.now() - start) / 1000;
const stat = (rows, name) => { const v = rows.map((r) => r[name]).filter((q) => q !== undefined), m = v.reduce((a, b) => a + b, 0) / v.length; return { n: v.length, m, se2: v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1) / v.length }; };
const rows = [];
hours.forEach((k, h) => { for (const name of new Set([...P[h], ...B[h]].flatMap(Object.keys))) {
  const a = stat(P[h], name), b = stat(B[h], name), gap = Math.abs(a.m - b.m), se = Math.sqrt(a.se2 + b.se2);
  if (Math.min(a.n, b.n) < 8) continue;
  rows.push({ hour: k, name, python: a, browser: b, z: gap <= 1e-4 * Math.max(Math.abs(a.m), 0.01) ? 0 : gap / se });
} });
const far = rows.filter((r) => r.z > 2).length, bad = rows.filter((r) => r.z > 4), top = [...rows].sort((a, b) => b.z - a.z);
const show = (r) => `hour ${r.hour} ${r.name}: ${r.python.m.toPrecision(4)} ± ${Math.sqrt(r.python.se2).toPrecision(2)} simulator, ${r.browser.m.toPrecision(4)} ± ${Math.sqrt(r.browser.se2).toPrecision(2)} browser`;
console.log(`${bad.length ? 'FAIL' : 'pass'}  ${pack.task.padEnd(28)} ${ref.rollouts} rollouts each  ${String(rows.length).padStart(3)} comparisons, ${far} beyond 2 standard errors (${(100 * far / rows.length).toFixed(0)}%), largest ${top[0].z.toFixed(1)}  ${(1000 * seconds / ref.rollouts / ref.steps).toFixed(2)} ms/step`);
(process.argv[4] === 'table' ? rows : bad.slice(0, 4)).forEach((r) => console.log(`        ${show(r)}  (${r.z.toFixed(1)})`));
process.exitCode = bad.length ? 1 : 0;
