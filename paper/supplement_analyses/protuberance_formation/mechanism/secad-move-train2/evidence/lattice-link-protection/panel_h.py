# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Simulate the lattice model of a protuberance, whose readings Figure 3I shows.

The model is independent of the trained policy. Writes panel_h_data.json: the four example
neighborhoods, the sampled cells binned by secA level and gradient, and the growth of buds under
random death and under a secA rule. The six coefficients of that rule are published values, read
from the saved file. sample_geometry.py then writes the readings of the four neighborhoods.

    uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/evidence/lattice-link-protection/panel_h.py
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "panel_h_data.json"


# ======================================================================
# The lattice model
# ======================================================================
# Cells sit on a hexagonal lattice in a lane `width` cells across, above a permanent base row.
# Each hour: (1) every cell dies with its assigned probability, (2) cells left without a chain
# of neighbours to the base are removed, (3) every cell touching a free site divides with
# probability BIRTH_P, placing the daughter upward more often than sideways or down.
# Death is either random (the same risk for every cell) or set by the secA rule: a quadratic
# in the cell's secA level and secA gradient magnitude, offset each hour so that expected
# deaths equal the death rate times the number of live cells.
RY = math.sqrt(3) / 2
ROWS, START_ROWS, GOAL_ROW, HOURS = 31, 8, 20, 240
BIRTH_P = 0.1
PLACE_W = (1.0, 0.6, 0.3)        # daughter placement weight: up, sideways, down
SECA_LENGTH = 0.632              # secA diffusion length in cell diameters (0.316 world units; cells are 0.5 across)
SECA_REACH = 3.01                # cells farther than this add under 0.3% of a neighbour and are ignored
NX, NY, XMAX, YMAX = 18, 12, 9, 3  # bins of the level-gradient map, in neighbour units
DEATH_RATES = [0.5 * k for k in range(1, 13)]   # deaths per 100 cell-hours


def bessel_k0(x):
    """Modified Bessel function K0 (Abramowitz and Stegun polynomial fits)."""
    if x <= 2:
        t, s = x * x / 4, (x / 3.75) * (x / 3.75)
        i0 = 1 + s * (3.5156229 + s * (3.0899424 + s * (1.2067492 + s * (0.2659732 + s * (0.0360768 + s * 0.0045813)))))
        return (-math.log(x / 2) * i0 - 0.57721566
                + t * (0.42278420 + t * (0.23069756 + t * (0.03488590 + t * (0.00262698 + t * (0.00010750 + t * 0.00000740))))))
    z = 2 / x
    return math.exp(-x) / math.sqrt(x) * (1.25331414 + z * (-0.07832358 + z * (0.02189568 + z * (-0.01062446 + z * (
        0.00587872 + z * (-0.00251540 + z * 0.00053208))))))


def bessel_k1(x):
    """Modified Bessel function K1 (Abramowitz and Stegun polynomial fits)."""
    if x <= 2:
        t, s = x * x / 4, (x / 3.75) * (x / 3.75)
        i1 = x * (0.5 + s * (0.87890594 + s * (0.51498869 + s * (0.15084934 + s * (0.02658733 + s * (0.00301532 + s * 0.00032411))))))
        return (x * math.log(x / 2) * i1 + 1
                + t * (0.15443144 + t * (-0.67278579 + t * (-0.18156897 + t * (-0.01919402 + t * (-0.00110404 + t * -0.00004686)))))) / x
    z = 2 / x
    return math.exp(-x) / math.sqrt(x) * (1.25331414 + z * (0.23498619 + z * (-0.03655620 + z * (0.01504268 + z * (
        -0.00780353 + z * (0.00325614 + z * -0.00068245))))))


# one neighbour at one cell diameter: the unit for both axes of the map
U0 = bessel_k0(1 / SECA_LENGTH)
U1 = bessel_k1(1 / SECA_LENGTH) / SECA_LENGTH


class Mulberry32:
    """The mulberry32 generator, drawn in blocks. Seeds give the same streams as the original runs."""

    def __init__(self, seed, block=8192):
        self.state, self.block, self.buf, self.ptr = seed & 0xFFFFFFFF, block, np.empty(0), 0

    def _refill(self):
        a = ((self.state + np.arange(1, self.block + 1, dtype=np.uint64) * 0x6D2B79F5) & 0xFFFFFFFF).astype(np.uint32)
        self.state = int(a[-1])
        t = (a ^ (a >> np.uint32(15))) * (a | np.uint32(1))
        t = (t + (t ^ (t >> np.uint32(7))) * (t | np.uint32(61))) ^ t
        self.buf, self.ptr = (t ^ (t >> np.uint32(14))).astype(np.float64) / 4294967296.0, 0

    def next(self):
        if self.ptr >= self.buf.size:
            self._refill()
        self.ptr += 1
        return self.buf[self.ptr - 1]

    def take(self, k):
        out = self.buf[self.ptr:self.ptr + k]
        self.ptr += out.size
        while out.size < k:
            self._refill()
            more = self.buf[:k - out.size]
            self.ptr = more.size
            out = np.concatenate([out, more])
        return out


class Lattice:
    """A lane of the hexagonal lattice: neighbours, attachment, division and the secA field."""

    def __init__(self, width, rows=ROWS):
        self.W, self.R, self.n = W, R, n = width, rows, width * rows
        # neighbours in a fixed order: left, right, the two above, the two below
        self.nb, self.free = [], []
        for i in range(n):
            r, c = divmod(i, W)
            o = 0 if r & 1 else -1
            near = []
            for cc, rr, kind in ((c - 1, r, 1), (c + 1, r, 1), (c + o, r + 1, 0), (c + o + 1, r + 1, 0), (c + o, r - 1, 2), (c + o + 1, r - 1, 2)):
                if 0 <= cc < W and 0 <= rr < R:
                    near.append((rr * W + cc, PLACE_W[kind]))
            self.nb.append([j for j, _ in near])
            self.free.append([(j, wt) for j, wt in near if j >= W])   # sites a daughter may take (never the base row)
        # secA from point sources at steady state: level ~ K0(r / length), gradient ~ K1(r / length) / length.
        # Values are held in single precision, as in the original runs.
        px = [(i % W) + 0.5 * ((i // W) & 1) for i in range(n)]
        py = [(i // W) * RY for i in range(n)]
        K = np.zeros((3, n, n))
        S = np.zeros((3, n), dtype=np.float32)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                ex, ey = px[j] - px[i], py[j] - py[i]
                d = math.hypot(ex, ey)
                if d > SECA_REACH:
                    continue
                g = bessel_k1(d / SECA_LENGTH) / SECA_LENGTH
                K[0, i, j], K[1, i, j], K[2, i, j] = np.float32(bessel_k0(d / SECA_LENGTH)), np.float32(g * ex / d), np.float32(g * ey / d)
            # the rest of the base sheet: the base row beyond the lane and one row beneath it
            for rr in (-1, 0):
                for cc in range(-6, W + 6):
                    if rr == 0 and 0 <= cc < W:
                        continue
                    ex, ey = cc + 0.5 * (rr & 1) - px[i], rr * RY - py[i]
                    d = math.hypot(ex, ey)
                    if d > SECA_REACH:
                        continue
                    g = bessel_k1(d / SECA_LENGTH) / SECA_LENGTH
                    S[0, i] = np.float32(float(S[0, i]) + bessel_k0(d / SECA_LENGTH))
                    S[1, i] = np.float32(float(S[1, i]) + g * ex / d)
                    S[2, i] = np.float32(float(S[2, i]) + g * ey / d)
        self.K, self.S = K.reshape(3 * n, n), S.astype(np.float64).reshape(3 * n)

    def new_bud(self):
        """Occupancy with the base row and a full bud START_ROWS tall. Returns (bytearray, numpy view of it)."""
        g = bytearray(self.n)
        g[:(START_ROWS + 1) * self.W] = b"\x01" * ((START_ROWS + 1) * self.W)
        return g, np.frombuffer(g, dtype=np.uint8)

    def seca(self, gv):
        """secA level and gradient (x, y) at every site, from all other cells within reach. Own secretion is excluded."""
        out = (self.S + self.K @ gv.astype(np.float64)).astype(np.float32).astype(np.float64)
        n = self.n
        return out[:n], out[n:2 * n], out[2 * n:]

    def prune(self, g):
        """Remove cells with no chain of neighbours back to the base row."""
        W, nb = self.W, self.nb
        seen = bytearray(self.n)
        stack = list(range(W))
        for i in stack:
            seen[i] = 1
        while stack:
            for u in nb[stack.pop()]:
                if g[u] and not seen[u]:
                    seen[u] = 1
                    stack.append(u)
        for i in range(W, self.n):
            if g[i] and not seen[i]:
                g[i] = 0

    def dependents(self, g):
        """For each cell, how many others lose their path to the base if it dies. A link has at least one."""
        W, nb, n = self.W, self.nb, self.n
        disc, low, size, dep = [0] * n, [0] * n, [0] * n, [0] * n
        clock = [0]

        def visit(v, parent):
            clock[0] += 1
            disc[v] = low[v] = clock[0]
            size[v] = 1
            for u in nb[v]:
                if not g[u]:
                    continue
                if u < W:
                    low[v] = 0
                elif not disc[u]:
                    visit(u, v)
                    size[v] += size[u]
                    if low[u] < low[v]:
                        low[v] = low[u]
                    if low[u] >= disc[v]:
                        dep[v] += size[u]
                elif u != parent and disc[u] < low[v]:
                    low[v] = disc[u]

        for v in range(W, 2 * W):
            if g[v] and not disc[v]:
                visit(v, -1)
        return dep

    def seca_rule_risk(self, gv, coef, mu):
        """Hourly death risk under the secA rule, matched to the same expected deaths as random death."""
        W = self.W
        risk = np.zeros(self.n)
        live = np.flatnonzero(gv[W:]) + W
        if live.size == 0:
            return risk
        a, ax, ay = self.seca(gv)
        a, s = a[live], np.hypot(ax[live], ay[live])
        e = coef[0] + coef[1] * a + coef[2] * s + coef[3] * a * s + coef[4] * a * a + coef[5] * s * s
        L = -np.clip(e, -12, 12)                      # death log-odds: low where the readings look like a link
        target, lo, hi = mu * live.size, -40.0, 40.0
        for _ in range(40):                           # common offset so that expected deaths equal mu x live cells
            mid = (lo + hi) / 2
            if (1 / (1 + np.exp(-(L + mid)))).sum() < target:
                lo = mid
            else:
                hi = mid
        risk[live] = 1 / (1 + np.exp(-(L + (lo + hi) / 2)))
        return risk

    def step(self, g, gv, rng, risk):
        """One hour. `risk` is a single number (random death) or an array of per-site risks. Returns the bud's top row."""
        W = self.W
        live = np.flatnonzero(gv[W:]) + W
        if live.size:
            draws = rng.take(live.size)
            dead = live[draws < (risk if np.isscalar(risk) else risk[live])]
            if dead.size:
                gv[dead] = 0
                self.prune(g)
        free = self.free
        for v in np.flatnonzero(gv).tolist():         # cells present before any of this hour's daughters
            if rng.next() >= BIRTH_P:
                continue
            total = 0.0
            for u, wt in free[v]:
                if not g[u]:
                    total += wt
            if total <= 0:
                continue
            x = rng.next() * total
            for u, wt in free[v]:
                if not g[u]:
                    x -= wt
                    if x <= 0:
                        g[u] = 1
                        break
        return int(np.flatnonzero(gv)[-1]) // W


def run_bud(lat, seed, mu, coef=None):
    """Grow one bud for HOURS. Returns the highest row it reached. coef=None means random death."""
    g, gv = lat.new_bud()
    rng = Mulberry32(seed)
    top = START_ROWS
    for _ in range(HOURS):
        top = max(top, lat.step(g, gv, rng, mu if coef is None else lat.seca_rule_risk(gv, coef, mu)))
    return top


def sample_cells(lat, runs, seed0=7000, mu=0.03, every=6):
    """Cells sampled every `every` hours from random-death buds: (secA level, gradient magnitude, dependents) per run."""
    out = []
    for k in range(runs):
        g, gv = lat.new_bud()
        rng = Mulberry32(seed0 + k)
        a_, s_, d_ = [], [], []
        for t in range(1, HOURS + 1):
            lat.step(g, gv, rng, mu)
            if t % every == 0:
                dep = lat.dependents(g)
                a, ax, ay = lat.seca(gv)
                live = np.flatnonzero(gv[lat.W:]) + lat.W
                a_.append(a[live])
                s_.append(np.hypot(ax[live], ay[live]))
                d_.append(np.array([dep[i] for i in live.tolist()]))
        out.append((np.concatenate(a_), np.concatenate(s_), np.concatenate(d_)))
    return out


def percent_reaching(width, mu, coef, starts):
    """Percentage of buds that reach GOAL_ROW at one death rate."""
    lat = Lattice(width)
    hits = sum(run_bud(lat, 1000 + k, mu, coef) >= GOAL_ROW for k in range(starts))
    return int(math.floor(100 * hits / starts + 0.5))


def simulate_lattice_model(coef, width=3, starts=240, processes=4):
    """Run the lattice model with the published secA rule and return everything that is saved.

    1. Sample cells from random-death buds at 3 deaths per 100 cell-hours, bin them by the two
       readings and count the links.
    2. Grow `starts` buds at each death rate under random death and under the secA rule,
       and record the percentage that reach GOAL_ROW.
    3. Pick four example cells (end, edge, interior, link) from one damaged bud.
    """
    lat = Lattice(width)
    samples = sample_cells(lat, 100)
    a, s, dep = (np.concatenate([run[k] for run in samples]) for k in range(3))
    col = np.minimum(NX - 1, np.floor(a / U0 / XMAX * NX)).astype(int)
    row = np.minimum(NY - 1, np.floor(s / U1 / YMAX * NY)).astype(int)
    cells = np.bincount(row * NX + col, minlength=NX * NY)
    links = np.bincount(row * NX + col, weights=(dep > 0).astype(float), minlength=NX * NY)

    with ProcessPoolExecutor(processes, multiprocessing.get_context("spawn")) as pool:
        reach = {name: [pool.submit(percent_reaching, width, rate / 100, c, starts) for rate in DEATH_RATES]
                 for name, c in (("random", None), ("rule", coef))}
        reach = {name: [job.result() for job in jobs] for name, jobs in reach.items()}

    return {
        "model": "lattice model, stalk %d cells wide" % width,
        "units": "one neighbour at one cell diameter",
        "rule_coef": coef, "U0": float("%.5f" % U0), "U1": float("%.5f" % U1),
        "plane": {"nx": NX, "ny": NY, "xmax": XMAX, "ymax": YMAX, "cells": [int(v) for v in cells],
                  "load_bearing": [int(v) for v in links],
                  "source": "cells sampled every 6 hours from random-death buds at 3 deaths per 100 cell-hours"},
        "death_rates": DEATH_RATES, "reach_random": reach["random"], "reach_secA_rule": reach["rule"],
        "starts_per_point": starts,
        "example": example_cells(lat, coef),
    }


def example_cells(lat, coef, mu=0.03):
    """Four cells from the first damaged random-death bud that contains a clear link: end, edge, interior, link."""
    W, R = lat.W, lat.R
    u0, u1 = float("%.5f" % U0), float("%.5f" % U1)
    for seed in range(1, 400):
        g, gv = lat.new_bud()
        rng = Mulberry32(4000 + seed)
        for t in range(1, HOURS + 1):
            lat.step(g, gv, rng, mu)
            if t < 60 or t % 20:
                continue
            dep = lat.dependents(g)
            a, ax, ay = lat.seca(gv)
            cells, top = [], 0
            for i in (np.flatnonzero(gv[W:]) + W).tolist():
                r, c = divmod(i, W)
                top = max(top, r)
                s = math.hypot(ax[i], ay[i])
                e = coef[0] + coef[1] * a[i] + coef[2] * s + coef[3] * a[i] * s + coef[4] * a[i] * a[i] + coef[5] * s * s
                cells.append({"i": i, "r": r, "c": c, "lv": a[i] / u0, "sp": s / u1, "ux": ax[i] / s if s > 1e-9 else 0.0,
                              "uy": ay[i] / s if s > 1e-9 else 0.0, "pr": 1 / (1 + math.exp(-max(-12, min(12, e)))),
                              "dep": dep[i], "nn": sum(g[u] for u in lat.nb[i])})
            if top < 9 or top > 13 or sum(q["dep"] > 0 for q in cells) < 3 or not any(q["dep"] >= 3 for q in cells):
                continue

            def pick(ok, score, skip=()):
                best = None
                for q in cells:
                    if ok(q) and all(q is not x for x in skip) and (best is None or score(q) > score(best)):
                        best = q
                return best

            link = pick(lambda q: q["dep"] >= 3 and q["pr"] > 0.6 and q["nn"] <= 3 and q["r"] > 2, lambda q: q["pr"] * 10 + q["dep"])
            end = pick(lambda q: q["r"] == top and q["dep"] == 0 and q["pr"] < 0.2 and q["nn"] >= 2, lambda q: q["sp"] / q["lv"])
            edge = pick(lambda q: q["r"] < top - 1 and q["r"] > 1 and q["dep"] == 0 and q["nn"] <= 4, lambda q: q["sp"], skip=(end,))
            inner = pick(lambda q: q["dep"] == 0 and q["r"] > 1, lambda q: q["lv"], skip=(edge, end))
            if not (link and end and edge and inner):
                continue

            def around(q):
                o = 0 if q["r"] & 1 else -1
                out = []
                for dc, dr, dx, dy in ((-1, 0, -1, 0), (1, 0, 1, 0), (o, 1, -.5, RY), (o + 1, 1, .5, RY), (o, -1, -.5, -RY), (o + 1, -1, .5, -RY)):
                    cc, rr = q["c"] + dc, q["r"] + dr
                    kind = 2 if rr <= 0 else (1 if 0 <= cc < W and rr < R and g[rr * W + cc] else 0)
                    out.append({"dx": dx, "dy": dy, "kind": kind})   # kind: 0 empty, 1 cell, 2 base
                return out

            return {"seed": seed, "hour": t, "types": [
                {"name": name, "level": float("%.2f" % q["lv"]), "gradient": float("%.2f" % q["sp"]), "ux": float("%.3f" % q["ux"]),
                 "uy": float("%.3f" % q["uy"]), "estimate": float("%.3f" % q["pr"]), "cut_off_if_dies": int(q["dep"]), "neighbours": around(q)}
                for name, q in (("End", end), ("Edge", edge), ("Surrounded", inner), ("Link", link))]}
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written file")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    result = simulate_lattice_model(json.loads(DATA.read_text())["rule_coef"], processes=args.processes)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / DATA.name).write_text(json.dumps(result, indent=2) + "\n")
