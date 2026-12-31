# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of developmental zonation and the measurements drawn on its page.

Level 1, the cell. Stems follow the symbolic rule (refinements/aligned_developmental_zonation.py). A basal stem that is ready
(12 h since its last division) divides with probability sigma[(6.8 - 2.9 C - D)/1.0] per hour, where D is the
sensed broad ligand and C the sensed contact. Its daughter is a mobile stem (0.085) or a terminal cell, which
takes the far fate with probability a = sigma[-1.94 + 0.77 D - 0.36 B - 0.59 dB/dx] and the near fate
otherwise. A mobile stem moves outward at 0.21 per hour, divides with probability
sigma[(4.3 + 0.065 D^2 - B)/1.5] into mobile stem, far and near fate (0.20, 0.65, 0.15), and dies at up to 0.13
per hour once D exceeds 11.5. Every cell releases B and D at the per-cell rates of the rule.

Level 2, the tissue. Everything is averaged across the width of the tissue, which leaves one coordinate x
from the base to the far wall. B and D obey diffusion and decay on the simulator's grid with the task's
coefficients (ranges 1.0 and 3.2). Cells are a density n(x) of soft discs. Above hexagonal close packing,
n0 = 2/sqrt(3) per unit area, overlap pushes cells down the density gradient with velocity
u = -(3/4) k n0 n'/n^2 (k = 0.3 per hour, the repulsion constant), and the sensed contact is
C = 6 [1 - sqrt(n0/n)]. Terminal cells and basal stems ride this flow. Base cells are a fixed wall. A mobile
stem crawls at 0.23 (1 - n/n0) per hour, the chance that no overlapping neighbor blocks its way, so it rides
the flow in packed tissue. A basal stem reads the smooth B field plus the peak of its own B deposit, and a
mobile stem the smooth field plus the trail of its own deposit.

Level 3, the pattern. Stems are followed one by one with their division timers, terminal cells as densities
of the two fates. The model gives the count of terminal cells over time, the composition of the near, middle
and far thirds, the displacement of the basal stems, the dependence of the final count on the D output of
the progeny, and the response to removing terminal cells or washing out D.

Nothing here is fitted to the trained policy or to the symbolic tissue. Run after pages/tools/sim.py has
written the replays (see measure.py): writes pages/data/101.json and pages/data/101_worlds.csv.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.fft import dct, idct
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from sim import REPLAYS
RAW = REPLAYS / "101"
SEEDS, SEEDS_CUT = range(67201, 67225), range(67201, 67213)

# Task configuration -----------------------------------------------------------------------------
L, GRID = 10., 64
H = L/GRID
FIELD = {"B": (.02, .02), "D": (.2, .02)}          # diffusion (length^2/h), decay (1/h)
K_REP, RADIUS, T_MIN, SPEED = .3, .5, 12, .21
RECOIL = RADIUS/2
LAGS = np.arange(1, 121)                             # hours over which a cell's own deposit is followed
SPOT = .02                                           # squared width of the deposition and sensing stencil
X_BASE, X_STEM, X_FAR = .5, 1.35, 9.5
ZONES = (10/3, 20/3)

# Mechanics grid: mobile cells occupy 1 <= x <= 10 (the base cells fill x < 1) across a width of 9.
EDGE = np.arange(1., 10.01, .5)
MID, DX, WIDTH = (EDGE[:-1] + EDGE[1:])/2, .5, 9.
N0 = 2/np.sqrt(3)                                    # hexagonal close packing of discs of diameter 1
KAPPA = .75*K_REP*N0                                 # flux = -KAPPA d ln(n)/dx above close packing
SUBSTEPS = 5

# Symbolic rule: efflux of (B, D) per cell and hour at low and high sensed D (refinements/aligned_developmental_zonation.py).
SOURCE = {"S": ((.306, .231), (.10, .223)), "SC1": ((.468, .183), (.261, .286)),
          "SC2": ((.125, .11), (.56, .11)), "far": ((.249, .187), (.352, .264)),
          "near": ((.325, .197), (.312, .282))}
BRAKE = dict(level=6.8, contact=2.9, width=1.)
FATE = dict(intercept=-1.94, D=.77, B=-.36, slope=-.59)
MOBILE = dict(level=4.3, D2=.065, width=1.5)
MOBILE_SHARE, MOBILE_FATES = .085, (.20, .65, .15)


def divide_probability(d, contact):
    """A ready basal stem divides: D stops division, and contact lowers the D level at which it stops."""
    return expit((BRAKE["level"] - BRAKE["contact"]*contact - d)/BRAKE["width"])


def mobile_divide_probability(d, b):
    """A ready mobile stem divides where B is low for the prevailing D."""
    return expit((MOBILE["level"] + MOBILE["D2"]*d**2 - b)/MOBILE["width"])


def far_probability(d, b, slope):
    return expit(FATE["intercept"] + FATE["D"]*d + FATE["B"]*b + FATE["slope"]*slope)


def mobile_death(d, contact):
    return 1. - (1. - .13*expit((d - 11.5)/1.1))*(1. - .3*expit((contact - 1.6)/.15))


def efflux(kind, d):
    low, high = np.array(SOURCE[kind][0]), np.array(SOURCE[kind][1])
    return low + np.clip((np.asarray(d)[..., None] - 2.)/12., 0., 1.)*(high - low)


# Fields ---------------------------------------------------------------------------------------------

CENTER = (np.arange(GRID) + .5)*H
FACTOR = {name: np.exp(-(diffusion/H**2*(2 - 2*np.cos(np.pi*np.arange(GRID)/GRID)) + decay))
          for name, (diffusion, decay) in FIELD.items()}


def propagate(field, name):
    """One hour of diffusion and decay between reflecting walls (the simulator's transport step)."""
    return np.maximum(idct(dct(field, type=2, norm="ortho")*FACTOR[name], type=2, norm="ortho"), 0.)


def stencil(x):
    g = np.clip(np.asarray(x, float)/H - .5, 0, GRID - 1)
    low = np.minimum(np.floor(g).astype(int), GRID - 2)
    return low, g - low


def sense(field, x):
    low, f = stencil(x)
    return (1 - f)*field[low] + f*field[low + 1]


def slope(field, x):
    padded = np.r_[field[0], field, field[-1]]
    return sense((padded[2:] - padded[:-2])/(2*H), x)


def deposit(amount, x, grid=GRID):
    """Amounts released at positions x, as concentration averaged across the tissue width."""
    low, f = stencil(x)
    out = np.zeros(grid)
    np.add.at(out, low, amount*(1 - f))
    np.add.at(out, low + 1, amount*f)
    return out/(L*H)


def own_peak(ligand, density):
    """Level a cell reads per unit of its own hourly release, beyond the smooth field.

    The smooth field already holds the release spread over the cell's territory (area 1/density). The cell
    sits at the peak of its own deposit, a Gaussian of squared width 4 D tau + SPOT after tau hours.
    """
    diffusion, decay = FIELD[ligand]
    spread = 4*diffusion*LAGS + SPOT
    density = np.maximum(np.asarray(density, float), .5)[..., None]
    return (np.exp(-decay*LAGS)*(1/(np.pi*spread) - density*(1 - np.exp(-1/(np.pi*density*spread))))).sum(axis=-1)


def own_trail(ligand, speed):
    """Level a moving cell reads per unit of its own hourly release: each deposit is left `speed` behind per hour."""
    diffusion, decay = FIELD[ligand]
    spread = 4*diffusion*LAGS + SPOT
    return (np.exp(-decay*LAGS - (np.asarray(speed, float)[..., None]*LAGS)**2/spread)/(np.pi*spread)).sum(axis=-1)


# Cells ----------------------------------------------------------------------------------------------

def cloud(x, weight=1.):
    """Cells at positions x as counts per mechanics bin (linear weights)."""
    g = np.clip((np.asarray(x, float) - EDGE[0])/DX - .5, 0, len(MID) - 1)
    low = np.minimum(np.floor(g).astype(int), len(MID) - 2)
    out = np.zeros(len(MID))
    np.add.at(out, low, weight*(1 - (g - low)))
    np.add.at(out, low + 1, weight*(g - low))
    return out


def at(values, x):
    g = np.clip((np.asarray(x, float) - EDGE[0])/DX - .5, 0, len(MID) - 1)
    low = np.minimum(np.floor(g).astype(int), len(MID) - 2)
    return (1 - (g - low))*values[low] + (g - low)*values[low + 1]


def contact_of(density):
    return 6.*(1. - np.sqrt(N0/np.maximum(density, N0)))


def zone_counts(counts):
    """Cells in the near, middle and far thirds of the axis, from counts per mechanics bin."""
    out = np.zeros(3)
    for lo, hi, c in zip(EDGE[:-1], EDGE[1:], counts):
        cuts = [lo, *[z for z in ZONES if lo < z < hi], hi]
        for a, b in zip(cuts[:-1], cuts[1:]):
            out[np.searchsorted(ZONES, (a + b)/2)] += c*(b - a)/DX
    return out


def simulate(n_stems, seed, hours=512, *, d_scale=1., event=None, when=256, cut=None, mechanics=True,
             mobile=True, footprint=True):
    """One tissue. Returns hourly series.

    d_scale multiplies the D efflux of terminal cells. event is "injury" (half of the terminal cells removed at
    `when`), "wash" (D field set to zero) or "injury_wash". cut is "fate_D1", "fate_D10", "fate_B2", "fate_B16"
    (the fate choice reads that level), "divide_D5" (the division of both stem types reads D = 5), "divide_C0"
    (the division of basal stems reads no contact), "mobile_D1", "mobile_B2", "mobile_B16" (the division of
    mobile stems reads that level) or "no_outward".
    """
    rng = np.random.default_rng(seed)
    field = {"B": np.zeros(GRID), "D": np.zeros(GRID)}
    cells = {"far": np.zeros(len(MID)), "near": np.zeros(len(MID))}          # counts per mechanics bin
    stems = dict(x=np.full(n_stems, X_STEM), timer=rng.uniform(0, T_MIN, n_stems))
    movers = dict(x=np.zeros(0), timer=np.zeros(0))
    rows = []

    def density():
        return (cells["far"] + cells["near"] + cloud(stems["x"]) + cloud(movers["x"]))/(WIDTH*DX)

    def split_pair(x):
        """Positions of parent and daughter once their overlap has relaxed. The daughter appears one radius
        from the parent in a random direction, and repulsion then moves each by a quarter diameter."""
        step = np.cos(rng.uniform(0, 2*np.pi, np.shape(x)))
        return np.clip(x - RECOIL*step, EDGE[0], X_FAR), np.clip(x + (RADIUS + RECOIL)*step, EDGE[0], X_FAR)

    for hour in range(hours):
        if event and hour == when:
            if "injury" in event:
                cells = {k: v/2 for k, v in cells.items()}
            if "wash" in event:
                field["D"] = np.zeros(GRID)
        n = density()
        contact = contact_of(n)
        born = dict(far=0., near=0., mobile_far=0., mobile_near=0., mobile=0.)
        record = {}
        # Decisions, from the fields and contacts at the start of the hour.
        decided = {}
        for name, pop in (("stem", stems), ("mover", movers)):
            x = pop["x"]
            d, b, db = sense(field["D"], x), sense(field["B"], x), slope(field["B"], x)
            c = at(contact, x)
            d_divide = np.full_like(d, 5.) if cut == "divide_D5" else d
            ready = pop["timer"] >= T_MIN
            if name == "stem":
                if footprint:
                    # A stem sits at the peak of its own B deposit, which the smooth field averages away.
                    b = b + efflux("SC1", d)[:, 0]*own_peak("B", at(n, x))
                chance = divide_probability(d_divide, np.zeros_like(c) if cut == "divide_C0" else c)
            else:
                if footprint:
                    # A mobile stem leaves its deposits behind while it crawls and sits on them once it is packed in.
                    crawl = SPEED*np.clip(1. - at(n, x)/N0, 0., 1.)
                    b = b + efflux("SC2", d)[:, 0]*np.where(crawl > 0, own_trail("B", crawl), own_peak("B", at(n, x)))
                d_read = np.full_like(d, 1.) if cut == "mobile_D1" else d_divide
                b_read = np.full_like(b, {"mobile_B2": 2., "mobile_B16": 16.}[cut]) if cut in ("mobile_B2", "mobile_B16") else b
                chance = mobile_divide_probability(d_read, b_read)
            divide = ready & (rng.random(len(x)) < chance)
            decided[name] = dict(d=d, b=b, db=db, c=c, divide=divide, ready=ready)
        s = decided["stem"]
        d_fate = {"fate_D1": 1., "fate_D10": 10.}.get(cut, s["d"])
        b_fate = {"fate_B2": 2., "fate_B16": 16.}.get(cut, s["b"])
        share = far_probability(d_fate, b_fate, s["db"])
        record.update(stem_D=s["d"].mean(), stem_B=s["b"].mean(), stem_slope=s["db"].mean(),
                      stem_contact=s["c"].mean(), stem_x=stems["x"].mean(), far_share=share.mean(),
                      divide=divide_probability(s["d"], s["c"]).mean())

        # Movement: overlap pushes cells down the density gradient. Mobile stems also crawl outward.
        if mechanics:
            for _ in range(SUBSTEPS):
                n = density()
                pressure = KAPPA*np.log(np.maximum(n, N0)/N0)
                flux = -np.diff(pressure)/DX                                  # cells per unit width per hour
                upwind = np.where(flux > 0, n[:-1], n[1:])
                speed = flux/np.maximum(upwind, 1e-9)
                for kind in cells:
                    moved = speed*np.where(flux > 0, cells[kind][:-1], cells[kind][1:])/DX/SUBSTEPS
                    cells[kind] = cells[kind] - np.r_[moved, 0.] + np.r_[0., moved]
                velocity = np.r_[0., speed, 0.]                               # at the bin edges
                for pop in (stems, movers):
                    pop["x"] = np.clip(pop["x"] + np.interp(pop["x"], EDGE, velocity)/SUBSTEPS, EDGE[0], X_FAR)
        if cut != "no_outward":
            # A mobile stem crawls only where the way is free: its own velocity toward an overlapping
            # neighbor is cancelled, so in packed tissue it rides the flow.
            free = np.clip(1. - at(density(), movers["x"])/N0, 0., 1.)
            movers["x"] = np.clip(movers["x"] + SPEED*free, EDGE[0], X_FAR)

        # Release at the new positions.
        release = {"B": np.zeros(GRID), "D": np.zeros(GRID)}
        base = efflux("S", sense(field["D"], X_BASE))
        stem_out = efflux("SC1", decided["stem"]["d"])
        sources = [(np.array([X_BASE]), 10*base[None, :]),
                   (stems["x"], stem_out),
                   (movers["x"], efflux("SC2", decided["mover"]["d"]))]
        d_bins = sense(field["D"], MID)
        for kind in cells:
            out = efflux(kind, d_bins)*cells[kind][:, None]
            out[:, 1] *= d_scale
            sources.append((MID, out))
        for x, amount in sources:
            if len(x):
                release["B"] += deposit(amount[:, 0], x)
                release["D"] += deposit(amount[:, 1], x)

        # Deaths of mobile stems, then divisions.
        m = decided["mover"]
        alive = rng.random(len(movers["x"])) >= mobile_death(m["d"], m["c"])
        record["mobile_died"] = float((~alive).sum())
        split = m["divide"] & alive
        kinds = rng.choice(3, size=int(split.sum()), p=MOBILE_FATES)
        born["mobile_x"] = float(movers["x"][split][kinds > 0].sum())
        movers["x"][split], spots = split_pair(movers["x"][split])
        for k, name in ((1, "far"), (2, "near")):
            cells[name] += cloud(spots[kinds == k])
            born["mobile_" + name] = float((kinds == k).sum())
        movers["timer"] = np.where(split, 0., movers["timer"] + 1.)
        new_movers = spots[kinds == 0]
        movers = dict(x=np.r_[movers["x"][alive], new_movers],
                      timer=np.r_[movers["timer"][alive], np.zeros(len(new_movers))])

        split = s["divide"]
        draw = rng.random(int(split.sum()))
        to_mobile = draw < (MOBILE_SHARE if mobile else 0.)
        to_far = ~to_mobile & (rng.random(len(draw)) < share[split])
        born.update(far=float(to_far.sum()), near=float((~to_mobile & ~to_far).sum()), mobile=float(to_mobile.sum()),
                    far_x=float(stems["x"][split][to_far].sum()),
                    near_x=float(stems["x"][split][~to_mobile & ~to_far].sum()))
        stems["x"][split], spots = split_pair(stems["x"][split])
        cells["far"] += cloud(spots[to_far])
        cells["near"] += cloud(spots[~to_mobile & ~to_far])
        stems["timer"] = np.where(split, 0., stems["timer"] + 1.)
        movers = dict(x=np.r_[movers["x"], spots[to_mobile]], timer=np.r_[movers["timer"], np.zeros(int(to_mobile.sum()))])

        for name in field:
            field[name] = propagate(field[name] + release[name], name)
        record.update({"born_" + k: v for k, v in born.items()})
        record.update(far=zone_counts(cells["far"]), near=zone_counts(cells["near"]), movers=float(len(movers["x"])),
                      profile_B=field["B"].copy(), profile_D=field["D"].copy(), density=density())
        rows.append(record)
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


KEEP = ("far", "near", "stem_D", "stem_B", "stem_x", "stem_contact", "far_share", "born_far", "born_near",
        "born_mobile", "born_mobile_far", "born_mobile_near", "born_far_x", "born_near_x", "born_mobile_x", "movers")
WORKERS = 6                                          # processes for the model tissues
BRAKE_AT = BRAKE["level"] - .6*BRAKE["contact"]      # D that halves basal division at a contact of 0.6


def ensemble(stem_counts, repeats=2, **kwargs):
    """Tissues that start with the given numbers of basal stems: series stacked over tissues."""
    runs = [simulate(int(n), 1000*r + i, **kwargs) for r in range(repeats) for i, n in enumerate(stem_counts)]
    out = {k: np.stack([run[k] for run in runs]) for k in KEEP}
    out["count"] = out["far"].sum(axis=2) + out["near"].sum(axis=2)
    out["stems"] = np.tile(np.asarray(stem_counts), repeats)
    return out


def _ensemble(job):
    stems, kwargs = job
    return ensemble(stems, **kwargs)


# Measurements on the replays -------------------------------------------------------------------------

LATE = slice(384, 512)
CUTS = ("fate_D1", "fate_D10", "fate_B2", "fate_B16", "fate_flat", "divide_D5", "divide_B6", "divide_C0",
        "mobile_D1", "mobile_B2", "mobile_B16", "no_outward", "no_mobile")
SCALES = (.5, .7, 1.4, 2.)
EVENTS = ("injury", "wash", "injury_wash")
D_EDGES = np.arange(0., 16.1, 2.)


def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def summary(far, near):
    """Late composition from hourly zone counts of the two fates (hours x 3)."""
    far, near = np.asarray(far, float)[LATE].mean(axis=0), np.asarray(near, float)[LATE].mean(axis=0)
    total = far + near
    out = {f"far_{k}": far[i] for i, k in enumerate(("near", "middle", "far"))}
    out.update({f"cells_{k}": total[i] for i, k in enumerate(("near", "middle", "far"))})
    out.update({f"share_{k}": far[i]/max(total[i], 1e-9) for i, k in enumerate(("near", "middle", "far"))})
    out["share_inner"] = far[:2].sum()/max(total[:2].sum(), 1e-9)
    out["error"] = float(np.abs(far - np.array([6, 15, 24])).sum() + np.abs(near - np.array([24, 15, 6])).sum())
    return out


def interval(values):
    """Mean and 95% interval of the mean across worlds (rows)."""
    from scipy.stats import t
    values = np.asarray(values, float)
    mean = values.mean(axis=0)
    half = t.ppf(.975, len(values) - 1)*values.std(axis=0, ddof=1)/np.sqrt(len(values))
    return mean, mean - half, mean + half


def output_by_d(stem_d, births, stems):
    """Far-fate daughters per basal stem per 100 h, binned by the mean D that the stems sense (worlds pooled)."""
    stem_d, births = np.asarray(stem_d, float), np.asarray(births, float)
    stems = np.broadcast_to(np.asarray(stems, float).reshape(len(stem_d), -1), stem_d.shape)
    which = np.digitize(stem_d, D_EDGES) - 1
    rate = []
    for k in range(len(D_EDGES) - 1):
        m = which == k
        rate.append(100*births[m].sum()/max(stems[m].sum(), 1e-9) if m.sum() > 50 else np.nan)
    return rate


def main():
    data = dict(targets=[20, 50, 80], zones=list(ZONES))
    step = slice(0, 512, 4)
    hours = np.arange(512)[step]

    # Open-loop responses.
    probe = np.load(RAW/"probe.npz")
    share = lambda a, far, near: (a[:, far]/(a[:, far] + a[:, near])).tolist()
    data["dose"] = {"D": probe["grid_D"].tolist(), "B": probe["grid_B"].tolist(), "slope": probe["grid_dBx"].tolist(),
                    "contact": probe["grid_contact"].tolist()}
    for arm in ("neural", "symbolic"):
        data["dose"].update({
            f"{arm}_far_by_B": share(probe[f"SC1/{arm}_dividing_by_B"], 19, 20),
            f"{arm}_far_by_D": share(probe[f"SC1/{arm}_dividing_by_D"], 19, 20),
            f"{arm}_far_by_slope": share(probe[f"SC1/{arm}_dividing_by_dBx"], 19, 20),
            f"{arm}_divide_by_D": probe[f"SC1/{arm}_dividing_by_D"][:, 16].tolist(),
            f"{arm}_divide_by_B": probe[f"SC1/{arm}_dividing_by_B"][:, 16].tolist(),
            f"{arm}_divide_by_contact": probe[f"SC1/{arm}_dividing_by_contact"][:, 16].tolist(),
            f"{arm}_divide_by_D_all": probe[f"SC1/{arm}_by_D"][:, 16].tolist(),
            f"{arm}_divide_by_D_contact0.2": probe[f"SC1/{arm}_dividing_by_D_contact0.2"][:, 16].tolist(),
            f"{arm}_divide_by_D_contact1": probe[f"SC1/{arm}_dividing_by_D_contact1"][:, 16].tolist(),
            f"{arm}_mobile_divide_by_B": probe[f"SC2/{arm}_by_B"][:, 16].tolist(),
            f"{arm}_mobile_divide_by_B_D2": probe[f"SC2/{arm}_by_B_D2"][:, 16].tolist(),
            f"{arm}_mobile_divide_by_B_D10": probe[f"SC2/{arm}_by_B_D10"][:, 16].tolist(),
            f"{arm}_mobile_share_by_D": probe[f"SC1/{arm}_by_D"][:, 18].tolist(),
            f"{arm}_self_share_by_D": probe[f"SC1/{arm}_by_D"][:, 17].tolist(),
            f"{arm}_mobile_die_by_D": probe[f"SC2/{arm}_by_D"][:, 20].tolist(),
            f"{arm}_mobile_divide_by_D": probe[f"SC2/{arm}_by_D"][:, 16].tolist(),
            f"{arm}_mobile_divide_by_contact": probe[f"SC2/{arm}_by_contact"][:, 16].tolist(),
            f"{arm}_mobile_fates_by_D": probe[f"SC2/{arm}_by_D"][:, 17:20].tolist(),
            f"{arm}_mobile_speed_by_D": probe[f"SC2/{arm}_by_D"][:, 22].tolist()})
        for kind in ("A", "B", "S", "SC1", "SC2"):
            a = probe[f"{kind}/{arm}_by_D"]
            out = a[:, 12:16]*a[:, 4:8]/np.maximum(a[:, 8:12] + a[:, 12:16], .01)
            data["dose"][f"{arm}_efflux_{kind}"] = out[:, [1, 3]].tolist()

    # Closed-loop replays: one row per world and condition.
    rows, series = [], {}
    stems_of = {}
    for arm in ("neural", "symbolic"):
        for condition in ("native", *CUTS, *(f"dprod_x{s:g}" for s in SCALES), *EVENTS):
            seeds = SEEDS if condition == "native" else SEEDS_CUT
            runs = [load(arm, condition, seed) for seed in seeds]
            stack = lambda k: np.stack([run[k] for run in runs]).astype(float)
            count = stack("count/A") + stack("count/B")
            series[f"{arm}/{condition}"] = dict(count=count, far=stack("zone_A"), near=stack("zone_B"),
                                                stem_D=stack("SC1/sensed_D"), stem_x=stack("SC1/x"),
                                                stems=stack("count/SC1"), born_far=stack("born/SC1_A"))
            for seed, run in zip(seeds, runs):
                stems_of[seed] = int(run["count/SC1"][0])
                born = {k: float(run["born/" + k].sum()) for k in ("SC1_A", "SC1_B", "SC1_SC2", "SC2_A", "SC2_B", "SC2_SC2")}
                rows.append(dict(arm=arm, condition=condition, seed=seed, stems=int(run["count/SC1"][0]),
                                 final=float(run["count/A"][-1] + run["count/B"][-1]),
                                 limit=bool(max(run["count/A"].max(), run["count/B"].max()) >= 80),
                                 stem_D=float(run["SC1/sensed_D"][LATE].mean()), stem_x=float(run["SC1/x"][-1]),
                                 x_far_births=born_x(run, "SC1_A"), x_near_births=born_x(run, "SC1_B"),
                                 x_mobile_births=born_x(run, "SC2_A", "SC2_B"),
                                 **{"born_" + k: v for k, v in born.items()}, **summary(run["zone_A"], run["zone_B"])))
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/101_worlds.csv", index=False)
    columns = [c for c in worlds.columns if c not in ("arm", "condition", "seed")]
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in columns}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}

    def band(values):
        mean, low, high = interval(values)
        return dict(mean=mean[step].tolist(), low=low[step].tolist(), high=high[step].tolist())

    data["hours"] = hours.tolist()
    data["growth"] = {arm: {k: band(series[f"{arm}/native"][k]) for k in ("count", "stem_D", "stem_x")}
                      for arm in ("neural", "symbolic")}
    data["repair"] = {f"{arm}/{event}": band(series[f"{arm}/{event}"]["count"])
                      for arm in ("neural", "symbolic") for event in EVENTS}
    centers = ((D_EDGES[:-1] + D_EDGES[1:])/2).tolist()
    data["output"] = {"D": centers, **{arm: output_by_d(series[f"{arm}/native"]["stem_D"], series[f"{arm}/native"]["born_far"],
                                                         series[f"{arm}/native"]["stems"]) for arm in ("neural", "symbolic")}}

    # The reduced model on the same starting numbers of basal stems.
    all_stems = [stems_of[seed] for seed in SEEDS]
    cut_stems = [stems_of[seed] for seed in SEEDS_CUT]
    scan = (.5, .6, .7, .85, 1., 1.2, 1.4, 1.7, 2.)
    jobs = {"native": (all_stems, {}), "repair/native": (cut_stems, {})}
    jobs.update({f"cut/{cut}": (cut_stems, dict(mobile=False) if cut == "no_mobile" else dict(cut=cut))
                 for cut in CUTS if cut not in ("fate_flat", "divide_B6")})
    jobs.update({f"scale/{scale:g}": (cut_stems, dict(d_scale=scale)) for scale in scan})
    jobs.update({f"repair/{event}": (cut_stems, dict(event=event)) for event in EVENTS})
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        done = dict(zip(jobs, pool.map(_ensemble, jobs.values())))
    native = done["native"]
    model = dict(count=native["count"].mean(axis=0)[step].tolist(), stem_D=native["stem_D"].mean(axis=0)[step].tolist(),
                 stem_x=native["stem_x"].mean(axis=0)[step].tolist(), stem_B=native["stem_B"].mean(axis=0)[step].tolist(),
                 far_share=native["far_share"].mean(axis=0)[step].tolist(),
                 stem_contact=native["stem_contact"].mean(axis=0)[step].tolist())

    def per_run(e):
        out = pd.DataFrame([summary(f, n) for f, n in zip(e["far"], e["near"])]).mean().to_dict()
        out.update(final=float(e["count"][:, -1].mean()),
                   **{k: float(e[k].sum(axis=1).mean()) for k in ("born_far", "born_near", "born_mobile", "born_mobile_far",
                                                                  "born_mobile_near")})
        return out

    births = lambda kind, *names: float(native[f"born_{kind}_x"].sum()/max(sum(native[n].sum() for n in names), 1e-9))
    model["native"] = dict(per_run(native),
                           final_by_stems={int(n): float(native["count"][native["stems"] == n, -1].mean())
                                           for n in sorted(set(all_stems))},
                           x_far_births=births("far", "born_far"), x_near_births=births("near", "born_near"),
                           x_mobile_births=births("mobile", "born_mobile_far", "born_mobile_near"),
                           count_64=float(native["count"][:, 64].mean()),
                           hour_brake=float(np.mean([np.argmax(d >= BRAKE_AT) for d in native["stem_D"]])),
                           hour_D9=float(np.mean([np.argmax(d >= 9.) for d in native["stem_D"]])))
    data["output"]["model"] = output_by_d(native["stem_D"], native["born_far"], native["stems"])
    rule_d = np.linspace(0, 16, 81)
    data["output"]["rule_D"] = rule_d.tolist()
    data["output"]["rule_divide"] = (100*divide_probability(rule_d, .6)/(1 + T_MIN*divide_probability(rule_d, .6))).tolist()
    model["cuts"] = {key.split("/")[1]: per_run(e) for key, e in done.items() if key.startswith("cut/")}
    model["scale"] = dict(scale=list(scan), final=[float(done[f"scale/{scale:g}"]["count"][:, -1].mean()) for scale in scan],
                          mobile=[float((done[f"scale/{scale:g}"]["born_mobile_far"] + done[f"scale/{scale:g}"]["born_mobile_near"]).sum(axis=1).mean())
                                  for scale in scan])
    model["repair"] = {key.split("/")[1]: dict(per_run(e), count=e["count"].mean(axis=0)[step].tolist())
                       for key, e in done.items() if key.startswith("repair/")}
    model["brake_level"] = float(BRAKE_AT)
    model["own_peak_B"] = float(own_peak("B", 1.3))
    model["own_trail_B"] = float(own_trail("B", SPEED))
    model["constants"] = dict(n0=N0, kappa=KAPPA, contact_at_1p5=float(contact_of(1.5)))
    data["model"] = model
    data["budget"] = budget()
    (HERE.parent/"data/101.json").write_text(json.dumps(data, indent=1) + "\n")

    show = worlds.groupby(["arm", "condition"])[["final", "share_near", "share_middle", "share_far", "share_inner",
                                                 "cells_far", "far_far", "error"]].mean().round(2)
    print(show.to_string())
    print("model native", {k: round(v, 2) if isinstance(v, float) else v for k, v in model["native"].items()})
    for k, v in {**model["cuts"], **model["repair"]}.items():
        print("model", k, {a: round(b, 2) for a, b in v.items() if a != "count"})
    print("model scale", dict(zip(scan, np.round(model["scale"]["final"], 1))))
    print("output by D", data["output"]["D"], np.round(data["output"]["neural"], 2), np.round(data["output"]["symbolic"], 2),
          np.round(data["output"]["model"], 2))


def budget(hours=(8, 16, 32, 64, 128, 256, 511)):
    """Where the B at a basal stem comes from, in the world of panel A (seed 67201, recorded with film_developmental_zonation.py).

    B is linear in its sources. The release of each cell type (its hourly mean per cell, from the replay of the
    same world) is deposited at the recorded positions and carried through the simulator's transport step, type
    by type and, for basal stems, cell by cell. Returns the mean level at the stems from each source and the
    recorded level, which the parts must add up to.
    """
    from scipy.fft import dctn, idctn
    lam = (2 - 2*np.cos(np.pi*np.arange(GRID)/GRID))/H**2
    factor = np.exp(-(FIELD["B"][0]*(lam[:, None] + lam[None, :]) + FIELD["B"][1]))

    def weights(pos):
        g = np.clip(pos/H - .5, 0, GRID - 1)
        low = np.minimum(np.floor(g).astype(int), GRID - 2)
        f = g - low
        for dy in (0, 1):
            for dx in (0, 1):
                yield low[:, 0] + dy, low[:, 1] + dx, (f[:, 0] if dy else 1 - f[:, 0])*(f[:, 1] if dx else 1 - f[:, 1])

    def put(field, pos, amount):
        for iy, ix, w in weights(pos):
            np.add.at(field, (iy, ix), amount*w/H**2)

    def read(field, pos):
        return sum(w*field[iy, ix] for iy, ix, w in weights(pos))

    step = lambda field: np.maximum(idctn(dctn(field, type=2, norm="ortho")*factor, type=2, norm="ortho"), 0.)
    kinds = ("S", "SC1", "SC2", "A", "B")
    out = {}
    for arm in ("neural", "symbolic"):
        with np.load(RAW/f"film/{arm}-native-67201.npz") as z:
            film = {k: z[k] for k in z.files}
        run = load(arm, "native", 67201)
        fields = {k: np.zeros((GRID, GRID)) for k in kinds}
        ids = film["before/SC1/life_id"][0][film["before/SC1/alive"][0].astype(bool)]
        own = {i: np.zeros((GRID, GRID)) for i in ids}
        rows = []
        for t in range(max(hours)):
            for k in kinds:
                alive = film[f"{k}/alive"][t].astype(bool) & film[f"before/{k}/alive"][t].astype(bool)
                if alive.any():
                    put(fields[k], film[f"{k}/pos"][t][alive], float(run[f"{k}/efflux_B"][t]))
                fields[k] = step(fields[k])
            alive, life = film["SC1/alive"][t].astype(bool), film["SC1/life_id"][t]
            for i in ids:
                mine = alive & (life == i)
                if mine.any():
                    put(own[i], film["SC1/pos"][t][mine], float(run["SC1/efflux_B"][t]))
                own[i] = step(own[i])
            if t + 1 in hours:
                pos, life = film["SC1/pos"][t][alive], life[alive]
                part = {k: float(read(fields[k], pos).mean()) for k in kinds}
                self = float(np.mean([read(own[i], pos[life == i]).mean() for i in ids if (life == i).any()]))
                rows.append(dict(hour=t + 1, recorded=float(read(film["field_B"][t], pos).mean()), own=self,
                                 other_stems=part["SC1"] - self, base=part["S"], mobile=part["SC2"],
                                 terminal=part["A"] + part["B"]))
        out[arm] = rows
    # Width-averaged B along the axis in the 24 worlds: level at the base row and position of the maximum.
    x = (np.arange(GRID) + .5)*H
    for arm in ("neural", "symbolic"):
        profile = np.mean([load(arm, "native", seed)["profile_B"] for seed in SEEDS], axis=0)
        out[arm + "_profile"] = [dict(hour=t, base=float(np.interp(X_BASE, x, profile[t])), peak=float(profile[t].max()),
                                      peak_x=float(x[profile[t].argmax()])) for t in (16, 32, 64, 128, 256, 511)]
        out[arm + "_release"] = {k: [float(np.mean([load(arm, "native", seed)[k + "/efflux_B"][w].mean() for seed in SEEDS]))
                                     for w in (slice(8, 64), slice(256, 512))] for k in kinds}
    return out


def born_x(run, *kinds):
    n = sum(run["born/" + k].sum() for k in kinds)
    return float(sum(run["born_x/" + k].sum() for k in kinds)/n) if n else float("nan")


if __name__ == "__main__":
    import sys
    if "--budget" in sys.argv:        # refresh only the B budget in the existing data file
        path = HERE.parent/"data/101.json"
        data = json.loads(path.read_text())
        data["budget"] = budget()
        path.write_text(json.dumps(data, indent=1) + "\n")
        for arm in ("neural", "symbolic"):
            print(pd.DataFrame(data["budget"][arm]).round(2).to_string())
            print(pd.DataFrame(data["budget"][arm + "_profile"]).round(1).to_string(), data["budget"][arm + "_release"])
    else:
        main()
