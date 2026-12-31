// Teloscope
// Copyright 2025-2026 California Institute of Technology (Caltech)
// Author: Ethan Richman
// If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
// Licensed under the Apache License, Version 2.0 (see LICENSE).
// SPDX-License-Identifier: Apache-2.0

// The global reward of each task: one number an hour, shared by all cells, computed from the state that an hour ends in.
// Each function follows the reward of the same name in tasks/*/src or framework/biomarl/rewards.

const sigmoid = (v) => 1 / (1 + Math.exp(-v)), clip = (v, lo = 0, hi = 1) => Math.min(Math.max(v, lo), hi), sum = (a, f = (v) => v) => a.reduce((s, v, i) => s + f(v, i), 0), square = (v) => v * v;

const type = (sim, name) => sim.types.find((t) => t.name === name);
const living = (sim, ...names) => names.flatMap((n) => { const t = type(sim, n); return Array.from(t.order.subarray(0, t.count)); });
const count = (sim, ...names) => sum(names, (n) => type(sim, n).count);
const gap = (sim, i, j) => { let s = 0; for (let d = 0; d < 2; d++) { let g = sim.pos[2 * i + d] - sim.pos[2 * j + d]; if (sim.wrap) g -= sim.size[d] * Math.round(g / sim.size[d]); s += g * g; } return Math.sqrt(s + 1e-12); };
const level = (sim, i, field) => { const F = sim.fields[sim.fieldNames.indexOf(field)], s = sim.stencil(i); return F[s.a] * s.wa + F[s.b] * s.wb + F[s.c] * s.wc + F[s.d] * s.wd; };
const released = (sim, i, p) => sim.out[i * sim.P + sim.secreted.indexOf(p.field_name)];
export function centered(sim, cells) { // positions (y, x) about the mean position in a periodic world
  const c = [0, 1].map((d) => { const k = 2 * Math.PI / sim.size[d]; return Math.atan2(sum(cells, (i) => Math.sin(k * sim.pos[2 * i + d])), sum(cells, (i) => Math.cos(k * sim.pos[2 * i + d]))) / k; });
  return cells.map((i) => c.map((v, d) => { const g = sim.pos[2 * i + d] - v; return g - sim.size[d] * Math.round(g / sim.size[d]); }));
}
function groups(n, linked) { // connected groups of 0 … n-1: the group of each, as its first member
  const of = new Int32Array(n).fill(-1);
  for (let a = 0; a < n; a++) if (of[a] < 0) { of[a] = a; for (const open = [a]; open.length;) { const b = open.pop(); for (let c = 0; c < n; c++) if (of[c] < 0 && linked(b, c)) { of[c] = a; open.push(c); } } }
  return of;
}

// A sine of period 12 h fitted to the last hours of each cell's release, with a linear trend taken out: how strong and pure it
// is, and its phase as a unit vector.
const CYCLE = 12;
function basis(first, last) {
  const h = Array.from({ length: last - first + 1 }, (_, k) => 2 * Math.PI * (first + k) / CYCLE), n = h.length, center = (v) => { const m = sum(v) / n; return v.map((q) => q - m); };
  const line = center(h), var_line = Math.max(sum(line, square) / n, 1e-8), level = (v) => { const c = center(v), b = sum(c, (q, k) => q * line[k]) / n / var_line; return c.map((q, k) => q - b * line[k]); };
  const S = level(h.map(Math.sin)), C = level(h.map(Math.cos)), ss = sum(S, square) / n, cc = sum(C, square) / n, sc = sum(S, (v, k) => v * C[k]) / n, det = Math.max(ss * cc - sc * sc, 1e-8);
  return (values, scale) => {
    const x = level(values), xs = sum(x, (v, k) => v * S[k]) / n, xc = sum(x, (v, k) => v * C[k]) / n, a = (xs * cc - xc * sc) / det, b = (xc * ss - xs * sc) / det, power = a * a + b * b, unit = Math.sqrt(Math.max(power, 1e-10));
    const purity = clip(sum(S, (s, k) => square(a * s + b * C[k])) / n / Math.max(sum(x, square) / n, 1e-10));
    return { q: purity * power / (power + scale * scale), u: [a / unit, b / unit], size: Math.sqrt(power) };
  };
}
class Rhythm { // of every cell that has been alive for the hours in question
  constructor(p) { this.p = p; this.past = new Map(); }
  read(sim, only) {
    const { p, past } = this, t = sim.t - 1, cells = living(sim, p.type_name), scale = p.amplitude_scale; if (this.t === t) return this.last;
    for (const i of past.keys()) if (!sim.alive[i] || sim.made[i] === t) past.delete(i);
    for (const i of cells) { const h = past.get(i) ?? []; h.push(released(sim, i, p)); if (h.length > 2 * CYCLE) h.shift(); past.set(i, h); }
    const two = t >= 2 * CYCLE - 1, late = t >= CYCLE - 1 ? basis(t - CYCLE + 1, t) : null, early = two ? basis(t - 2 * CYCLE + 1, t - CYCLE) : null, both = two ? basis(t - 2 * CYCLE + 1, t) : null;
    const out = cells.filter((i) => late && past.get(i).length >= (two ? 2 : 1) * CYCLE).map((i) => {
      const h = past.get(i), now = late(h.slice(-CYCLE), scale); if (!two) return { i, q: now.q, u: now.u, lasting: 0 };
      const was = early(h.slice(0, CYCLE), scale), all = both(h, scale), agree = square(clip((1 + now.u[0] * was.u[0] + now.u[1] * was.u[1]) / 2)), even = square(2 * Math.min(now.size, was.size) / Math.max(now.size + was.size, 1e-8));
      return { i, q: all.q, u: all.u, lasting: Math.min(now.q, was.q, all.q) * agree * even };
    });
    this.t = t; this.last = out; return out;
  }
}
const shared = (memory, p) => (memory.rhythm ??= new Rhythm(p)); // by the parts of one reward

const RULES = {
  energy: (sim, p) => { let s = 0, n = 0; for (const name of p.types) { const t = type(sim, name); for (let i = t.start; i < t.start + t.slots; i++) if (sim.began[i] && ++n) s += square(sim.active[2 * i]) + square(sim.active[2 * i + 1]); } return -s / Math.max(n, 1); },
  proliferation: (sim, p) => sum(p.types, (n) => Math.exp(-Math.abs(count(sim, n) - p.target[n]) / p.permissivity[n])),
  elimination_fraction: (sim, p) => { const t = type(sim, p.target_type); return (t.slots - t.count) / t.slots; },
  global_proximity: (sim, p) => { const cells = living(sim, ...p.types), goal = living(sim, p.target_type), near = (i, j) => Math.hypot(sim.pos[2 * i] - sim.pos[2 * j], sim.pos[2 * i + 1] - sim.pos[2 * j + 1]); return sum(cells, (i) => Math.max(0, ...goal.map((j) => Math.exp(-near(i, j) / p.radius)))) / Math.max(cells.length, 1); },

  cue_gated_connectivity(sim, p) {
    const cells = living(sim, ...p.types), F = sim.fields[sim.fieldNames.indexOf(p.cue_field)], cue = clip(sum(F) / F.length);
    return sum(cells, (i) => { const n = sum(cells, (j) => (i === j ? 0 : sigmoid((p.edge_center - gap(sim, i, j)) / p.edge_width))); return cue * (1 - Math.exp(-n / p.on_scale)) + (1 - cue) * Math.exp(-n / p.off_scale); }) / Math.max(cells.length, 1);
  },
  size_limited_group_score(sim, p) {
    const cells = living(sim, ...p.types);
    return sum(cells, (i) => { let core = 1, wide = 1; for (const j of cells) if (i !== j) { const d = gap(sim, i, j); core += sigmoid((p.core_radius - d) / p.smooth_width); wide += sigmoid((p.isolation_radius - d) / p.smooth_width); } return Math.exp(-(Math.abs(core - p.target_size) + Math.abs(wide - p.target_size)) / 2 / p.error_scale); }) / Math.max(cells.length, 1);
  },
  homotypic_partner_score(sim, p) {
    const cells = living(sim, ...p.types);
    return sum(cells, (i) => {
      let n = 0, together = 0, same = 0, other = 0;
      for (const j of cells) if (i !== j) { const d = Math.max(gap(sim, i, j) - sim.radius[i] - sim.radius[j], 0), close = Math.exp(-d / p.purity_length); if (sim.type[i] === sim.type[j]) { n++; together += Math.exp(-d / p.cohesion_length); same += close; } else other += close; }
      return together / Math.max(n, 1) * same / (same + other + 1e-6);
    }) / Math.max(cells.length, 1);
  },
  core_shell_score(sim, p) {
    const A = living(sim, p.core_type), B = living(sim, p.shell_type), all = [...A, ...B], n = all.length, a = A.length, b = B.length; if (!a || !b) return 0;
    const at = centered(sim, all), r = at.map(([y, x]) => Math.sqrt(y * y + x * x + 1e-12)), touch = (i, j) => sigmoid((p.contact_radius - gap(sim, i, j)) / p.contact_width);
    const order = sum(A, (_, i) => sum(B, (_, j) => sigmoid((r[a + j] - r[i] - p.radial_margin) / p.radial_width))) / (a * b);
    const meets = (one, others) => sum(one, (i) => 1 - others.reduce((m, j) => m * (1 - touch(i, j)), 1)) / one.length, joined = (f) => 1 - Math.exp(-f / p.interface_scale), interface_ = Math.sqrt(joined(meets(A, B)) * joined(meets(B, A)));
    const S = p.sector_count, mass = new Float64Array(S);
    for (let j = a; j < n; j++) { const th = Math.atan2(at[j][1], at[j][0]), w = Array.from({ length: S }, (_, s) => Math.exp(p.sector_concentration * Math.cos(th - 2 * Math.PI * s / S))), W = sum(w); w.forEach((v, s) => { mass[s] += v / W; }); }
    const mean = sum(mass) / S, covered = Math.exp(-sum(mass, (m) => square(Math.max(p.sector_target - m, 0))) / S / p.coverage_scale), even = Math.exp(-(sum(mass, (m) => square(m - mean)) / S) / (mean * mean + p.uniformity_floor));
    const link = all.map((i) => all.map((j) => touch(i, j))); let reach = link;
    for (let k = 0; k < p.graph_rounds; k++) reach = reach.map((row) => all.map((_, j) => { let s = 0; for (let m = 0; m < n; m++) s += row[m] * link[m][j]; return 1 - Math.exp(-s / p.graph_scale); }));
    const connected = sum(reach, (row) => sum(row)) / (n * n), spread = Math.sqrt(sum(r, square) / n), compact = Math.exp(-square(spread / p.max_gyration)) * Math.exp(-square(Math.max((p.min_gyration - spread) / p.min_gyration_width, 0)));
    const least = Math.min(...r.slice(0, a)), hole = least - p.softmin_width * Math.log(sum(r.slice(0, a), (v) => Math.exp((least - v) / p.softmin_width))) + p.softmin_width * Math.log(a);
    return order * interface_ * covered * even * connected * compact * Math.exp(-square(hole / p.core_fill_scale));
  },
  seca_polarity_score(sim, p) {
    const cells = living(sim, p.type_name), n = cells.length; if (n < 3) return 0;
    const at = centered(sim, cells), v = cells.map((i) => level(sim, i, p.field_name)), m = sum(v) / n, c = v.map((q) => q - m), mean = (f) => sum(at, f) / n;
    const yy = mean((q) => q[0] * q[0]) + p.ridge, xx = mean((q) => q[1] * q[1]) + p.ridge, xy = mean((q) => q[0] * q[1]), my = mean((q, i) => c[i] * q[0]), mx = mean((q, i) => c[i] * q[1]), det = yy * xx - xy * xy;
    const fit = [(my * xx - mx * xy) / det, (mx * yy - my * xy) / det], size = Math.sqrt(fit[0] ** 2 + fit[1] ** 2 + p.axis_epsilon), raw = at.map((q) => (q[0] * fit[0] + q[1] * fit[1]) / size), scale = Math.sqrt(sum(raw, square) / n + p.ridge), along = raw.map((q) => q / scale);
    const shape = along.map((q) => Math.tanh(p.profile_steepness * q)), aligned = clip(sum(c, (q, i) => q * shape[i]) / n / Math.sqrt(sum(c, square) / n * (sum(shape, square) / n) + p.axis_epsilon));
    const r = at.map(([y, x]) => Math.sqrt(y * y + x * x + 1e-12)), pole = (sign) => { const w = along.map((q) => sigmoid((sign * q - p.pole_start) / p.pole_width)), W = Math.max(sum(w), 1e-6); return [sum(w, (q, i) => q * v[i]) / W, sum(w, (q, i) => q * r[i]) / W]; };
    const [high, far] = pole(1), [low, near] = pole(-1), strong = 1 - Math.exp(-Math.max(high - low, 0) / p.contrast_scale), total = sum(c, Math.abs) + p.axis_epsilon;
    const [m1, m2, m3] = [1, 2, 3].map((k) => { const th = at.map(([y, x]) => k * Math.atan2(x, y)); return square(Math.hypot(sum(c, (q, i) => q * Math.cos(th[i])), sum(c, (q, i) => q * Math.sin(th[i]))) / total); });
    return clip(aligned * strong * m1 / (m1 + m2 + m3 + p.purity_floor) * (0.5 + 0.5 * clip(Math.min(far, near) / Math.max(...r, 1e-6))));
  },
  isolated_b_spots_v1(sim, p) {
    const A = living(sim, p.type_a), B = living(sim, p.type_b), n = A.length + B.length, touch = (i, j) => i !== j && gap(sim, i, j) <= sim.radius[i] + sim.radius[j] + p.contact_padding;
    const spots = B.filter((i) => !B.some((j) => touch(i, j)) && A.some((j) => touch(i, j))).length;
    const b = type(sim, p.type_b), near = new Uint8Array(sim.N), beside = new Uint8Array(sim.N), k = sim.near; // neighbors before the step
    for (let e = 0; e < k.n; e++) for (const [i, j] of [[k.i[e], k.j[e]], [k.j[e], k.i[e]]]) { near[i] = 1; if (sim.type[j] === b.i) beside[i] = 1; }
    let lost = 0; for (let i = b.start; i < b.start + b.slots; i++) if (sim.began[i] && !sim.alive[i] && near[i] && !beside[i]) lost++;
    return spots / Math.max(n, 1) - p.temporal_change_cost * lost / Math.max(sum(sim.began), 1);
  },
  per_annulus_persistence(sim, p, memory) { // an organizer keeps its reward for as long as it is the only one of its island and has not been replaced
    memory.kept ??= p.centers.map(() => null); const age = (memory.age ??= new Map());
    for (const i of living(sim, p.organizer_type)) if (sim.made[i] === sim.t - 1 || !age.has(i)) age.set(i, sim.t);
    return sum(p.centers, (c, k) => {
      const here = living(sim, p.organizer_type).filter((i) => { let s = 0; for (let d = 0; d < 2; d++) { const g = sim.pos[2 * i + d] - c[d]; s += square(g - sim.size[d] * Math.round(g / sim.size[d])); } return s <= p.island_radius ** 2; });
      if (here.length !== 1) return 0;
      const id = `${here[0]} ${age.get(here[0])}`, was = memory.kept[k]; memory.kept[k] = id; return !was || was === id ? 1 : 0;
    }) / p.centers.length;
  },
  circular_central_seca_field_v1(sim, p) {
    const F = sim.fields[sim.fieldNames.indexOf(p.field_name)]; let a = 0, b = 0, n = 0;
    for (let y = 0; y < sim.H; y++) for (let x = 0; x < sim.W; x++) { const v = F[y * sim.W + x] / p.target_concentration, inside = square((y + 0.5) * sim.h[0] - sim.size[0] / 2) + square((x + 0.5) * sim.h[1] - sim.size[1] / 2) <= p.center_radius ** 2; if (inside) { a += square(v - 1); n++; } else b += v * v; }
    return Math.exp(-p.error_strength * 0.5 * (a / Math.max(n, 1) + b / Math.max(F.length - n, 1)));
  },
  scaled_gradient_v1(sim, p) {
    const S = living(sim, p.source_type), A = living(sim, p.growing_type), F = sim.fields[sim.fieldNames.indexOf(p.field_name)], { H, W } = sim; if (!S.length || !A.length) return 0;
    const from = sum(S, (i) => sim.pos[2 * i + 1]) / S.length, length = Math.max(...A.map((i) => sim.pos[2 * i + 1])) - from, n = p.longitudinal_samples; if (length <= 1e-6) return 0;
    let e = 0; for (let k = 0; k < n; k++) { const u = k / (n - 1), g = (from + length * u) * W / sim.size[1] - 0.5, lo = Math.floor(g), w = g - lo, a = clip(lo, 0, W - 1), b = clip(lo + 1, 0, W - 1), goal = p.source_concentration + (p.edge_concentration - p.source_concentration) * u; for (let y = 0; y < H; y++) e += square(F[y * W + a] * (1 - w) + F[y * W + b] * w - goal); }
    return 1 / (1 + e / (n * H) / p.error_width ** 2);
  },
  balanced_fate_counts_v1: (sim, p) => { const a = count(sim, p.type_a), b = count(sim, p.type_b); return 1 / (1 + square((a + b - 2 * p.target_each) / p.total_width)) / (1 + square((a - b) / p.balance_width)); },
  regional_fate_zonation_v1(sim, p) {
    const n = p.target_totals.length, zones = (name) => { const c = new Array(n).fill(0); for (const i of living(sim, name)) c[Math.floor(clip((sim.pos[2 * i + p.axis] - p.coordinate_min) / (p.coordinate_max - p.coordinate_min), 0, 1 - 1e-7) * n)]++; return c; }, a = zones(p.type_a), b = zones(p.type_b);
    return sum(p.target_totals, (goal, k) => 1 / (1 + square((a[k] + b[k] - goal) / p.total_width)) / (1 + square((a[k] - p.target_a_fractions[k] * (a[k] + b[k])) / p.composition_width))) / n;
  },
  residual_stem_penalty_v1: (sim, p) => { const n = count(sim, ...p.stem_types); return -n / (n + p.count_width); },
  contact_overcrowding_penalty_v1(sim, p) {
    const cells = living(sim, ...sim.types.map((t) => t.name)), counted = new Set(p.target_types.map((n) => type(sim, n).i)), pad = sim.pack.adhesion_pad; let most = 0;
    for (const i of cells) if (counted.has(sim.type[i])) { let n = 0; for (const j of cells) if (i !== j && gap(sim, i, j) <= sim.radius[i] + sim.radius[j] + pad) n++; most = Math.max(most, n); }
    const over = square(Math.max(most - p.max_neighbors, 0)); return -over / (over + p.overflow_width ** 2);
  },
  three_zone_concentration_v5(sim, p, memory) { // less for each cell whose ligand level crossed half the target in the hour before
    const cells = living(sim, p.type_name), v = cells.map((i) => p.field_names.map((f) => level(sim, i, f) / p.concentration_scale));
    const score = sum(cells, (i, k) => { const zone = Math.floor(3 * clip((sim.pos[2 * i + p.axis] - p.coordinate_min) / (p.coordinate_max - p.coordinate_min), 0, 1 - 1e-7)); return Math.exp(-sum(v[k], (q, f) => square(q - (f === zone))) / v[k].length / p.match_width); }) / Math.max(cells.length, 1);
    const { now, before } = memory; let changed = 0, compared = 0;
    if (now && before) for (const [i, a] of now) if (before.has(i)) before.get(i).forEach((b, f) => { compared++; changed += a[f] !== b; });
    memory.before = now; memory.now = new Map(cells.map((i, k) => [i, v[k].map((q) => q >= p.persistence_activity_threshold)]));
    return score * Math.exp(-p.temporal_change_cost * changed / Math.max(compared, 1));
  },
  anchored_protrusion_v4(sim, p) { // the longest and narrowest outgrowth that is joined to the base through living cells
    const A = living(sim, p.type_name), base = living(sim, p.base_type), n = A.length, [height, period] = sim.size, wrap = (g) => g - period * Math.round(g / period), D = p.cell_diameter;
    const lost = n === 0 && sim.began.subarray(type(sim, p.type_name).start, type(sim, p.type_name).start + type(sim, p.type_name).slots).some(Boolean), alive = 0.2 * Math.min(n / p.growth_count, 1) - 0.25 * lost; if (!n) return alive;
    const depth = A.map((i) => { const g = (sim.pos[2 * base[0]] - sim.pos[2 * i]) % height; return g < 0 ? g + height : g; }), x = A.map((i) => sim.pos[2 * i + 1]), from = (a, j) => wrap(x[a] - sim.pos[2 * j + 1]), near = (a, b) => (depth[a] - depth[b]) ** 2 + wrap(x[a] - x[b]) ** 2 <= p.connection_distance ** 2;
    const tissue = groups(n, near), held = new Set(A.map((_, a) => a).filter((a) => depth[a] > 0 && base.some((j) => depth[a] ** 2 + from(a, j) ** 2 <= p.connection_distance ** 2)).map((a) => tissue[a])), attached = A.map((_, a) => held.has(tissue[a]));
    const surface = base.map((j) => Math.max(D, ...A.map((_, a) => (attached[a] && Math.abs(from(a, j)) <= D * (0.5 + 1e-6) ? depth[a] : 0)))).sort((a, b) => a - b), last = surface.length - 1, sheet = (surface[last >> 1] + surface[(last + 1) >> 1]) / 2;
    const above = A.map((_, a) => a).filter((a) => depth[a] > sheet + 1e-6 * D), bud = groups(above.length, (a, b) => near(above[a], above[b])), target = ((p.world_height ?? height) - 2 * D) * p.target_span_fraction; let best = 0;
    for (const g of new Set(bud)) {
      const cells = above.filter((_, k) => bud[k] === g), m = cells.length, xs = cells.map((a) => x[a]).sort((a, b) => a - b), length = Math.max(...cells.map((a) => depth[a])) - sheet; if (!cells.some((a) => attached[a])) continue;
      const open = Math.max(period + xs[0] - xs[m - 1], ...xs.slice(1).map((v, k) => v - xs[k])), width = clip(period - open + D, D, period), tall = Math.min(length / target, 1) * (m / above.length) ** 2;
      best = Math.max(best, 0.2 * tall + (m >= 2 ? 0.6 * Math.min(m / p.growth_count, 1) * Math.min(length / (width * p.target_aspect), 1) * tall : 0));
    }
    return alive + best;
  },
  progress_persistence_v2(sim, p, memory) {
    const c = shared(memory, p).read(sim), n = Math.max(c.length, 1);
    if (p.component === 'synchrony') return clip(square(sum(c, (q) => Math.sqrt(q.q) * q.u[0]) / n) + square(sum(c, (q) => Math.sqrt(q.q) * q.u[1]) / n));
    return sum(c, (q) => (p.component === 'quality' ? q.q : q.lasting)) / n;
  },
  directed_wave_v1(sim, p, memory) { // power in waves that travel one way, less the power in those that travel the other
    const c = shared(memory, p).read(sim), n = type(sim, p.type_name).slots; if (p.component !== 'traveling_wave') return sum(c, (q) => (p.component === 'quality' ? q.q : q.lasting)) / n;
    let best = 0; const re = c.map((q) => Math.sqrt(q.q) * q.u[0]), im = c.map((q) => Math.sqrt(q.q) * q.u[1]);
    for (const L of p.wavelengths) for (let d = 0; d < p.directions / 2; d++) { // the opposite direction gives the opposite difference
      const th = 2 * Math.PI * d / p.directions, ky = 2 * Math.PI / L * Math.cos(th), kx = 2 * Math.PI / L * Math.sin(th); let a = 0, b = 0, e = 0, f = 0;
      for (let m = 0; m < c.length; m++) { const at = ky * sim.pos[2 * c[m].i] + kx * sim.pos[2 * c[m].i + 1], C = Math.cos(at), S = Math.sin(at); a += re[m] * C; b += im[m] * S; e += im[m] * C; f += re[m] * S; }
      best = Math.max(best, Math.abs((square(a + b) + square(e - f) - square(a - b) - square(e + f)) / (n * n)));
    }
    return best;
  },
  correlation_v1(sim, p, memory) { // how well release at the far end has followed the cue so far, at the best delay
    const t = sim.t - 1, c = sim.pack.cues[0], on = (q) => +(q >= 0 && sim.schedules[0].some((s) => q >= s && q < s + c.width)), end = living(sim, p.type_name).filter((i) => 2 * sim.pos[2 * i] / sim.size[0] - 1 >= 0.8 - 1e-6);
    const out = sum(end, (i) => clip(released(sim, i, p) / p.target_rate)) / Math.max(end.length, 1), m = (memory.sums ??= { all: 0, cue: 0, on: new Float64Array(p.max_lag + 1), with: new Float64Array(p.max_lag + 1) }); let best = 0;
    m.all += out; m.cue += on(t);
    for (let lag = 0; lag <= p.max_lag; lag++) { const s = on(t - lag); m.on[lag] += s; m.with[lag] += s * out; const off = t + 1 - m.on[lag]; if (m.on[lag] && off) best = Math.max(best, Math.max(m.with[lag] / m.on[lag] - (m.all - m.with[lag]) / off, 0) * m.on[lag] / Math.max(m.cue, 1) * Math.exp(-lag / p.latency_scale)); }
    return best;
  },
};
const NOTHING_YET = new Set(['three_zone_concentration_v5']); // these compare with the state before the first step

export class Reward {
  constructor(pack, sim) {
    this.from = pack.reward.from; this.terms = pack.reward.terms.map((p) => ({ p, rule: RULES[p.kind] })); this.memory = {}; this.value = 0;
    const bad = this.terms.find((q) => !q.rule); if (bad) throw new Error(`no reward ${bad.p.kind}`);
    for (const { p, rule } of this.terms) if (NOTHING_YET.has(p.kind)) rule(sim, p, this.memory);
    this.sofar = pack.reward.terms.some((p) => p.kind === 'correlation_v1'); // paid as this score rises
  }
  observe(sim) { // after each step
    let v = 0; for (const { p, rule } of this.terms) v += p.weight * rule(sim, p, this.memory);
    return (this.value = sim.t < this.from ? 0 : v);
  }
}
