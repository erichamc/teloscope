# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of spot spacing and the measurements drawn on its page.

Level 1, the cell. Each hour a cell reads two contact sums over its neighbors: a, the non-spot marker, and
b, the spot marker. The symbolic rule (refinements/aligned_spot_spacing.py) gives a non-spot the claim probability
c0 = 0.25 + 0.25 a^2/(4.8^2 + a^2) when b < 0.1 and 0.0013 otherwise, and gives a spot the withdrawal
probability q0 + (0.99363 - q0) b^n/(K^n + b^n) with q0 = 0.0014 + 0.1625/(1 + (a/1.1)^1.5),
K = 0.68 + 0.009 a and n = 3.1935. Non-spot marker therefore acts three times: it lowers the withdrawal of a
lone spot, it raises the spot marker needed to evict a spot, and it speeds the claim of a free non-spot.

Level 2, the tissue. The cells sit on a fixed hexagonal disc of 127 sites and 342 contacts, nearest
neighbors only, each contact weighted by w = 1 - d/0.81 for the spacing d. The task makes a cell display
the marker of its fate at 100 (1 - exp(-0.01 tau)) after tau hours in that fate, starting from zero at
every change of fate. A new spot is therefore invisible for its first hour, and an old spot reads a small b
from a newcomer while the newcomer reads a large one.

Level 3, the pattern. The two levels define a Markov chain of fates and tenures on the contact graph
(`lattice`). It gives the time course of the spots, the jammed number of isolated spots, their spacing,
how long isolation lasts, and how the number depends on the withdrawal rate of a lone spot. Closed forms
for the first two hours, the survival of isolation and the duty cycle are in `closed_forms`.

Nothing here is fitted to the trained policy. The only measured input is the lattice spacing d(t), which
the simulator's repulsion sets independently of either policy. Run after pages/tools/sim.py has written
the replays (see measure.py): writes pages/data/017.json and pages/data/017_worlds.csv.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from sim import REPLAYS
RAW = REPLAYS / "017"
SEEDS, MORE = range(67201, 67213), range(67201, 67225)
REACH, PITCH, SETTLED = .81, .513, .54          # contact reach, initial and settled lattice spacing
CLAIM, BOOST, EAGER = .25, .25, 4.8                         # claim of a free non-spot against non-spot marker
RARE, TOP, POWER = .0013, .99363, 3.1935
BASAL, LIFT, GUARD, FALL = .0014, .1625, 1.1, 1.5          # withdrawal of a lone spot against non-spot marker
HALF_BARE, HALF_SLOPE = .68, .009                          # eviction half-point against non-spot marker
MATURE = 100.                                              # non-spot reading imposed by the cut evict_mature
LATE = 128                                   # index of the state at hour 129
CLASSES = (1., np.sqrt(3), 2., np.sqrt(7), 3.)
SUPPORT = (1., .5, .25, .1, .03, .01, 0.)
LONE = (0., .005, .015, .05, .15, .4)
BLIND = (.05, .15)                           # imposed lone-spot loss at which claims are also made blind
CLAIMS = (.1, .25, .5, 1., 2., 4.)


# The symbolic response functions ----------------------------------------------------------------

def claim_rate(a):
    return CLAIM + BOOST*a**2/(EAGER**2 + a**2)


def lone_rate(a):
    return BASAL + LIFT/(1. + (np.maximum(a, 0.)/GUARD)**FALL)


def half_point(a):
    return HALF_BARE + HALF_SLOPE*a


def withdrawal(a, b, held=None):
    """Withdrawal probability of a spot. held replaces the non-spot reading where the spot reads spot marker."""
    if held is not None:
        a = np.where(b > 0, held, a)
    hill = np.maximum(b, 0.)**POWER
    hill = hill/(half_point(a)**POWER + hill)
    return lone_rate(a) + (TOP - lone_rate(a))*hill


def marker(tenure):
    return 100.*(1. - np.exp(-.01*tenure))


# The contact graph ------------------------------------------------------------------------------

def hexdisc(rings=6):
    return np.array([(q + s/2, np.sqrt(3)/2*s) for q in range(-rings, rings + 1)
                     for s in range(max(-rings, -q - rings), min(rings, -q + rings) + 1)])


def contacts(positions, pitch=1.):
    """Adjacency and the class of lattice distance (index into CLASSES, -1 otherwise) for each pair."""
    d = np.linalg.norm(positions[:, None] - positions[None], axis=-1)/pitch
    kind = np.full(d.shape, -1)
    for k, r in enumerate(CLASSES):
        kind[np.abs(d - r) < .08] = k
    return kind == 0, kind


def packing_bounds(adj):
    """Largest and smallest patterns in which no two spots touch and no site could still claim."""
    n = len(adj)
    edges = np.argwhere(np.triu(adj))
    pair = np.zeros((len(edges), n))
    pair[np.arange(len(edges)), edges[:, 0]] = pair[np.arange(len(edges)), edges[:, 1]] = 1
    apart = LinearConstraint(pair, -np.inf, 1)
    most = milp(-np.ones(n), constraints=apart, integrality=np.ones(n), bounds=Bounds(0, 1))
    least = milp(np.ones(n), constraints=[apart, LinearConstraint(np.eye(n) + adj, 1, np.inf)],
                 integrality=np.ones(n), bounds=Bounds(0, 1))
    return int(round(-most.fun)), int(round(least.fun))


def sequential(adj, worlds=4000, seed=1):
    """Random sequential filling: sites claim one at a time in random order, and a claim is final."""
    rng = np.random.default_rng(seed)
    out = np.zeros((worlds, len(adj)), bool)
    for w in range(worlds):
        blocked = np.zeros(len(adj), bool)
        for i in rng.permutation(len(adj)):
            if not blocked[i]:
                out[w, i] = True
                blocked |= adj[i]
                blocked[i] = True
    return out


def lattice(adj, weight, worlds=600, hours=256, *, claim=1., rare=RARE, lone=None, support=1., block_after=None,
            held=None, blind=False, seed=0):
    """The symbolic rule on the contact graph. Returns spots[hour, world, site] after each hourly step.

    weight[t] is the contact weight at hour t. `claim` multiplies the claim probability of a non-spot with no
    spot neighbor. `lone` replaces the withdrawal probability of a spot with no spot neighbor. `support`
    multiplies the non-spot marker reading of a spot. `block_after` forbids claims beside a spot from that
    hour on. `held` is the non-spot reading given to every spot that reads spot marker. `blind` hides the
    non-spot marker from claims.
    """
    rng = np.random.default_rng(seed)
    link = adj.astype(float)
    spot = np.zeros((worlds, len(adj)), bool)
    tenure = np.zeros(spot.shape)
    out = np.zeros((hours, *spot.shape), bool)
    for t in range(hours):
        shown = marker(tenure)
        a = weight[t]*((~spot*shown) @ link)
        b = weight[t]*((spot*shown) @ link)
        beside = (spot @ link) > 0
        unmarked = claim_rate(0.*a if blind else a)
        take = np.where(b >= .1, rare, np.where(beside, unmarked, np.clip(claim*unmarked, 0., 1.)))
        if block_after is not None and t >= block_after:
            take = np.where(beside, 0., take)
        leave = withdrawal(support*a, b, held)
        if lone is not None:
            leave = np.where(beside, leave, lone)
        switch = rng.random(spot.shape) < np.where(spot, leave, take)
        spot = spot ^ switch
        tenure = np.where(switch, 0., tenure + 1.)
        out[t] = spot
    return out


# Measurements shared by the simulated tissues and the model --------------------------------------

def neighbors(spots, adj):
    """Number of spot neighbors of every site. adj is (sites, sites) or (worlds, sites, sites)."""
    link = adj.astype(np.float32)
    if link.ndim == 2:
        return spots.astype(np.float32) @ link
    return np.einsum("twi,wij->twj", spots.astype(np.float32), link)


def histories(spots, adj, kind=None):
    """Per-world measurements from spots[hour, world, site] (the state after each hourly step)."""
    spots = np.asarray(spots, bool)
    near = neighbors(spots, adj)
    isolated = spots & (near == 0)
    before = np.concatenate([np.zeros_like(spots[:1]), spots[:-1]])
    near_before = np.concatenate([np.zeros_like(near[:1]), near[:-1]])
    out = dict(spots=spots.sum(-1).T, isolated=isolated.sum(-1).T, pairs=((spots*near).sum(-1)/2).T)
    out["late_isolated"] = isolated[LATE:].sum(-1).mean(0)
    out["late_spots"] = spots[LATE:].sum(-1).mean(0)
    out["late_pairs"] = out["pairs"][:, LATE:].mean(1)
    groups = {"lone": before & (near_before == 0), "contested": before & (near_before > 0),
              "free": ~before & (near_before == 0), "beside": ~before & (near_before > 0)}
    changed = spots != before
    for name, group in groups.items():
        for tag, window in (("late", slice(LATE, None)), ("all", slice(None))):
            out[f"{name}_{tag}_hours"] = group[window].sum((0, 2))
            out[f"{name}_{tag}_events"] = (group & changed)[window].sum((0, 2))
    # Isolation that lasts: sites isolated at a late hour and still isolated at every hour to tau later.
    run = isolated[LATE:LATE + 96].copy()
    start = run.sum((0, 2))
    survival = [np.ones(len(start))]
    for tau in range(1, 33):
        run &= isolated[LATE + tau:LATE + 96 + tau]
        survival.append(run.sum((0, 2))/np.maximum(start, 1))
    out["survival"] = np.array(survival).T
    if kind is not None:
        frames = spots[LATE::8].astype(np.float32)
        total, found = [], []
        for k in range(len(CLASSES)):
            ring = (kind == k).astype(np.float32)
            count = frames @ ring if ring.ndim == 2 else np.einsum("twi,wij->twj", frames, ring)
            sites = np.broadcast_to(ring.sum(-2), frames.shape)
            found.append((count*frames).sum((0, 2)))
            total.append((sites*frames).sum((0, 2)))
        out["spacing"] = (np.array(found)/np.array(total)).T
        out["density"] = spots[LATE:].mean((0, 2))
    return out


def conflicts(spots, adj, limit=24):
    """Late claims beside an established spot: how long the conflict lasts and whether the old spot stays.

    A conflict starts when a non-spot with a spot neighbor claims. It ends when the claimant has withdrawn
    or has no spot neighbor left. Returns durations (h) and whether every old neighbor kept its fate.
    """
    spots = np.asarray(spots, bool)
    adj = np.broadcast_to(adj, (spots.shape[1], *adj.shape[-2:]))
    lasted, kept = [], []
    for w in range(spots.shape[1]):
        s, link = spots[:, w], adj[w]
        for t in range(LATE, len(s) - limit):
            for i in np.flatnonzero(s[t] & ~s[t - 1]):
                old = np.flatnonzero(link[i] & s[t - 1])
                if not len(old):
                    continue
                hours = 0
                while hours < limit and s[t + hours, i] and (link[i] & s[t + hours]).any():
                    hours += 1
                lasted.append(hours)
                kept.append(bool(s[t:t + hours + 1][:, old].all()))
    return np.array(lasted), np.array(kept)


def half_crossing(curve, levels):
    """The level at which a rising response first reaches one half, by linear interpolation."""
    curve = np.asarray(curve)
    j = int(np.argmax(curve >= .5))
    return float(np.interp(.5, curve[j - 1:j + 1], levels[j - 1:j + 1])) if j > 0 else float("nan")


def alignment(probe):
    """Root-mean-square difference between the symbolic and neural mean responses, over the neural range."""
    def nrms(symbolic, neural):
        symbolic, neural = np.asarray(symbolic), np.asarray(neural)
        return float(np.sqrt(np.mean((symbolic - neural)**2))/np.ptp(neural))
    mean = lambda name, arm, mask=slice(None): probe[f"{name}_{arm}"][:, mask].mean(1)
    support, occurs = probe["withdraw_natural_A"], probe["claim_grid"] >= .33
    halves = {arm: [half_crossing(curve, probe["evict_b"]) for curve in probe[f"evict_{arm}"]] for arm in ("neural", "symbolic")}
    return {
        "claim": nrms(mean("claim", "symbolic")[1:], mean("claim", "neural")[1:]),
        "claim_occurring": float(np.sqrt(np.mean((mean("claim", "symbolic") - mean("claim", "neural"))[occurs]**2))
                                 /np.ptp(mean("claim", "neural")[1:])),
        "withdraw_early": nrms(mean("withdraw", "symbolic", support < 5), mean("withdraw", "neural", support < 5)),
        "withdraw_late": nrms(mean("withdraw", "symbolic", support >= 100), mean("withdraw", "neural", support >= 100)),
        "support": nrms(mean("support", "symbolic")[1:], mean("support", "neural")[1:]),
        "support_log10": float(np.sqrt(np.mean((np.log10(mean("support", "symbolic")[1:]) - np.log10(mean("support", "neural")[1:]))**2))),
        "boost": nrms(mean("boost", "symbolic"), mean("boost", "neural")),
        "half_point": nrms(halves["symbolic"], halves["neural"]),
    }


def interval(values):
    """Mean and 95% t interval across worlds."""
    values = np.asarray(values, float)
    half = stats.t.ppf(.975, len(values) - 1)*values.std(ddof=1)/np.sqrt(len(values))
    return [float(values.mean()), float(values.mean() - half), float(values.mean() + half)]


def closed_forms(degrees, weight, rare=RARE):
    """Quantities that follow from the rule without simulation. degrees: contact number of spot sites."""
    degrees = np.asarray(degrees)
    k = 6                                       # an interior site
    # Decision 0: every cell claims at CLAIM. Decision 1: new spots are invisible. A non-spot reads the marker
    # of the neighbors that stayed non-spots, and a spot reads the same and no spot marker.
    a1 = weight[1]*marker(1.)*k*(1. - CLAIM)
    second, early_loss = claim_rate(a1), lone_rate(a1)
    seen = CLAIM*(1. - early_loss) + (1. - CLAIM)*second
    # Decision 2: a spot of decision 0 sees the m neighbors that claimed with it and kept the fate.
    a2 = weight[2]*marker(2.)*k*(1. - seen)
    m = np.arange(1, 5)
    first_pruning = withdrawal(a2, m*weight[2]*marker(1.))
    hours = np.arange(33)
    # A lone spot of the late sheet: every neighbor a non-spot since the first hours.
    late = weight[-1]*degrees.mean()*marker(192.)
    quiet = lone_rate(late)
    keep = (1. - quiet)*(1. - rare)**degrees[:, None]
    w = weight[-1]
    ages = np.arange(1, 13)
    return dict(
        second_claim=float(second), first_reading=float(a1), early_loss=float(early_loss),
        claimed_by_hour_2=float(127*seen), pruning_reading=float(a2), pruning_half=float(half_point(a2)),
        pruning_neighbors=m.tolist(), first_pruning=first_pruning.tolist(),
        half_time=float(half_point(a2)/(2.4*weight[2])), late_reading=float(late), late_lone=float(quiet),
        late_half=float(half_point(late)), hours=hours.tolist(),
        survival=(keep**hours).mean(0).tolist(), survival_blocked=((1. - quiet)**hours).tolist(),
        conflict_hours=1./withdrawal(late, w*marker(32.)),
        newcomer_reads=float(w*marker(32.)), incumbent_reads=float(w*marker(1.)),
        incumbent_loss=float(withdrawal(late*(1. - 1./degrees.mean()), w*marker(1.))),
        equal_age=ages.tolist(), equal_age_withdrawal=withdrawal(3., w*marker(ages)).tolist(),
        refill_hours=1./claim_rate(late) + 1.)


def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in ("spot", "position", "score", "read_A", "read_B", "switch", "was_spot", "release", "field")}


def tissue(arm, condition, seeds):
    """Stack the worlds of one condition: spots[hour, world, site] and each world's contact graph."""
    runs = [load(arm, condition, seed) for seed in seeds]
    graphs = [contacts(run["position"][-1], SETTLED) for run in runs]
    adj, kind = np.stack([g[0] for g in graphs]), np.stack([g[1] for g in graphs])
    assert all(a.sum() == 684 for a in adj), "The contact graph is not the 342-edge hexagonal disc"
    return np.stack([run["spot"] > .5 for run in runs], axis=1), adj, kind, runs


def main():
    data = {}
    ideal = hexdisc()
    adj, kind = contacts(ideal)
    degree = adj.sum(1)
    assert len(ideal) == 127 and adj.sum() == 684 and np.bincount(degree).tolist() == [0, 0, 0, 6, 30, 0, 91]

    # The medium: lattice spacing against time, from the simulator's positions (the same in every world).
    first = load("neural", "native", 67201)
    link = np.triu(contacts(first["position"][-1], SETTLED)[0])
    i, j = np.where(link)
    spacing = np.linalg.norm(first["position"][:, i] - first["position"][:, j], axis=-1).mean(1)
    spacing = np.r_[PITCH, spacing[:-1]]                       # the spacing at each decision
    weight = 1. - spacing/REACH
    most, least = packing_bounds(adj)
    filled = sequential(adj)
    data["graph"] = dict(sites=127, contacts=342, degrees={"3": 6, "4": 30, "6": 91}, reach=REACH,
                         spacing=spacing[[0, 8, 32, 128, 255]].tolist(), weight=weight[[0, 8, 32, 128, 255]].tolist(),
                         largest=most, smallest=least, sequential=float(filled.sum(1).mean()),
                         sequential_sd=float(filled.sum(1).std()))

    # Open-loop responses.
    probe = np.load(RAW/"probe.npz")
    support = probe["withdraw_natural_A"]
    groups = {"low": support < 5, "high": support >= 100}
    data["dose"] = {
        "worlds": int(probe["worlds"]),
        "claim": {"x": probe["claim_grid"].tolist(), "n": int(probe["claim_neural"].shape[1]),
                  **{arm: probe[f"claim_{arm}"].mean(1).tolist() for arm in ("neural", "symbolic")}},
        "withdraw": {"x": probe["withdraw_grid"].tolist(), "n": int(len(support)),
                     **{arm: probe[f"withdraw_{arm}"].mean(1).tolist() for arm in ("neural", "symbolic")},
                     **{f"{arm}_{name}": probe[f"withdraw_{arm}"][:, mask].mean(1).tolist()
                        for arm in ("neural", "symbolic") for name, mask in groups.items()},
                     **{f"n_{name}": int(mask.sum()) for name, mask in groups.items()}},
        "support": {"x": probe["support_grid"].tolist(), "n": int(probe["support_neural"].shape[1]),
                    **{arm: probe[f"support_{arm}"].mean(1).tolist() for arm in ("neural", "symbolic")},
                    **{f"{arm}_early": probe[f"support_early_{arm}"].mean(1).tolist() for arm in ("neural", "symbolic")},
                    "natural": np.quantile(probe["support_natural_A"], [.05, .5, .95]).tolist()},
        "boost": {"x": probe["boost_grid"].tolist(), "n": int(probe["boost_neural"].shape[1]),
                  **{arm: probe[f"boost_{arm}"].mean(1).tolist() for arm in ("neural", "symbolic")},
                  **{f"{arm}_asrecorded": float(probe[f"boost_{arm}_asrecorded"].mean()) for arm in ("neural", "symbolic")}},
        "evict": {"a": probe["evict_a"].tolist(), "b": probe["evict_b"].tolist(),
                  **{arm: probe[f"evict_{arm}"].tolist() for arm in ("neural", "symbolic")},
                  **{f"{arm}_half": [half_crossing(curve, probe["evict_b"]) for curve in probe[f"evict_{arm}"]]
                     for arm in ("neural", "symbolic")}},
        "claim_asrecorded": {arm: float(probe[f"claim_{arm}_asrecorded"].mean()) for arm in ("neural", "symbolic")},
        # The neural policy also reads the direction of the spot marker. One side: the marker has a direction.
        "claim_by_side": {name: {"n": int(mask.sum()), "at_smallest_grid": float(probe["claim_neural"][1, mask].mean()),
                                 "largest": float(probe["claim_neural"][:, mask].mean(1).max())}
                          for name, mask in (("one_side", (probe["claim_natural_side"] >= .3) & (probe["claim_natural_A"] <= 40)),
                                             ("balanced", probe["claim_natural_side"] < .3))},
        "evict_by_side": {name: {"n": int(mask.sum()), "half": half_crossing(probe["withdraw_neural"][:, mask].mean(1), probe["withdraw_grid"])}
                          for name, mask in (("one_side", (probe["withdraw_natural_side"] >= .99) & (support < 5)),
                                             ("several", (probe["withdraw_natural_side"] < .5) & (support < 5)))},
        "smallest_spot_reading": float(weight[-1]*marker(1.)),
    }
    data["alignment"] = alignment(probe)

    # Exchange of the two markers in late encounters of a new and an old spot (exchange_spot_spacing.py, 12 worlds).
    table = pd.read_csv(RAW/"exchange.csv")
    table["symbolic_old"] = withdrawal(100., table.old_spot_contact)
    table["symbolic_new"] = withdrawal(100., table.new_spot_contact)
    by_world = table.groupby(["world", "condition"])[["old_exit", "new_exit", "symbolic_old", "symbolic_new"]].mean().unstack()
    data["exchange"] = dict(
        worlds=by_world.index.tolist(), encounters=int(len(table)//2),
        neural_old=by_world["old_exit"][["original", "swapped"]].to_numpy().tolist(),
        neural_new=by_world["new_exit"][["original", "swapped"]].to_numpy().tolist(),
        symbolic_old=by_world["symbolic_old"][["original", "swapped"]].to_numpy().tolist(),
        symbolic_new=by_world["symbolic_new"][["original", "swapped"]].to_numpy().tolist())

    # Simulated tissues.
    conditions = ["native", "claim_blind", "withdraw_blind", "late_no_claim", "no_secretion", "evict_mature", "boost_blind",
                  *(f"blindq0_{v:g}" for v in BLIND),
                  *(f"support_x{s:g}" for s in SUPPORT if s != 1), *(f"q0_{v:g}" for v in LONE),
                  *(f"claim_x{s:g}" for s in CLAIMS if s != 1)]
    rows, measured = [], {}
    for arm in ("neural", "symbolic"):
        for condition in conditions:
            spots, graph, classes, runs = tissue(arm, condition, SEEDS)
            h = histories(spots, graph, classes)
            measured[arm, condition] = h
            for w, seed in enumerate(SEEDS):
                rows.append(dict(arm=arm, condition=condition, seed=seed, score=float(runs[w]["score"]),
                                 late_isolated=h["late_isolated"][w], late_spots=h["late_spots"][w],
                                 late_pairs=h["late_pairs"][w], survival_32=h["survival"][w, 32],
                                 isolated_32=h["isolated"][w, 24:32].mean(), spots_3=int(h["spots"][w, 2]),
                                 isolated_12=h["isolated"][w, 8:12].mean(), sqrt3=h["spacing"][w, 1],
                                 lone_rate=h["lone_late_events"][w]/max(h["lone_late_hours"][w], 1),
                                 **{f"{name}_{tag}_{what}": int(h[f"{name}_{tag}_{what}"][w])
                                    for name in ("lone", "contested", "free", "beside") for tag in ("late", "all")
                                    for what in ("hours", "events")}))
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/017_worlds.csv", index=False)
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in ("score", "late_isolated", "late_spots", "late_pairs", "survival_32", "isolated_32", "lone_rate",
                                                               "spots_3", "isolated_12", "sqrt3")}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}

    def rate(arm, condition, name, tag="late"):
        group = worlds[(worlds.arm == arm) & (worlds.condition == condition)]
        return float(group[f"{name}_{tag}_events"].sum()/max(group[f"{name}_{tag}_hours"].sum(), 1))

    data["rates"] = {f"{arm}/{condition}": {f"{name}_{tag}": rate(arm, condition, name, tag)
                                            for name in ("lone", "contested", "free", "beside") for tag in ("late", "all")}
                     for arm in ("neural", "symbolic") for condition in conditions}

    # The reduced model on the ideal graph.
    model = lattice(adj, weight, worlds=2000)
    m = histories(model, adj, kind)
    spot_degrees = degree[np.where(model[LATE::16])[2]]
    data["closed"] = closed_forms(spot_degrees, weight)
    data["closed"]["survival_neural_rate"] = closed_forms(spot_degrees, weight, rate("neural", "native", "beside"))["survival"][32]
    data["closed"]["spot_degree_mean"] = float(spot_degrees.mean())

    # Time courses over 24 worlds per policy.
    data["course"] = {"hours": list(range(1, 257)), "model_spots": m["spots"].mean(0).tolist(),
                      "model_isolated": m["isolated"].mean(0).tolist(), "model_pairs": m["pairs"].mean(0).tolist()}
    native = {}
    for arm in ("neural", "symbolic"):
        spots, graph, classes, _ = tissue(arm, "native", MORE)
        native[arm] = h = histories(spots, graph, classes)
        lasted, kept = conflicts(spots, graph)
        data["course"].update({f"{arm}_spots": h["spots"].tolist(), f"{arm}_isolated": h["isolated"].tolist(),
                               f"{arm}_pairs": h["pairs"].mean(0).tolist()})
        data.setdefault("conflict", {})[arm] = dict(n=int(len(lasted)), hours=float(lasted.mean()),
                                                    one_hour=float((lasted == 1).mean()), old_kept=float(kept.mean()),
                                                    histogram=np.bincount(np.minimum(lasted, 6), minlength=7).tolist())
        data.setdefault("spacing", {})[arm] = [interval(column) for column in h["spacing"].T]
        data.setdefault("native24", {})[arm] = dict(
            late_isolated=h["late_isolated"].tolist(), late_spots=h["late_spots"].tolist(),
            late_pairs=h["late_pairs"].tolist(), survival=h["survival"].tolist(),
            window_97_128=h["isolated"][:, 96:128].mean(1).tolist(), window_25_32=h["isolated"][:, 24:32].mean(1).tolist(),
            window_193_256=h["isolated"][:, 192:].mean(1).tolist(),
            **{f"{name}_{tag}": float(h[f"{name}_{tag}_events"].sum()/h[f"{name}_{tag}_hours"].sum())
               for name in ("lone", "contested", "free", "beside") for tag in ("late", "all")})
    # Recorded decisions of the simulated sheets: claims at the first reading a new spot gives, and claims of
    # free non-spots whose neighbors have just changed fate.
    data["natural"] = {}
    for arm in ("neural", "symbolic"):
        runs = [load(arm, "native", seed) for seed in MORE]
        a, b, turn, was = (np.concatenate([run[k].ravel() for run in runs]) for k in ("read_A", "read_B", "switch", "was_spot"))
        groups = {"first_reading": (was < .5) & (b > 0) & (b < .5), "fresh_neighbors": (was < .5) & (b == 0) & (a > 0) & (a < 1),
                  "free_young": (was < .5) & (b == 0) & (a >= 1) & (a < 3), "free_old": (was < .5) & (b == 0) & (a >= 13),
                  "spot_first_reading": (was > .5) & (b > 0) & (b < .5) & (a >= 80)}
        data["natural"][arm] = {name: {"n": int(mask.sum()), "rate": float(turn[mask].mean())} for name, mask in groups.items()}
    lasted, kept = conflicts(model[:, :400], adj)
    data["conflict"]["model"] = dict(n=int(len(lasted)), hours=float(lasted.mean()), one_hour=float((lasted == 1).mean()),
                                     old_kept=float(kept.mean()),
                                     histogram=np.bincount(np.minimum(lasted, 6), minlength=7).tolist())
    reference = histories(np.broadcast_to(filled[None, :600], (LATE + 130, 600, 127)), adj, kind)
    data["spacing"].update(model=m["spacing"].mean(0).tolist(), sequential=reference["spacing"].mean(0).tolist(),
                           distance=list(CLASSES), model_density=float(m["density"].mean()),
                           sites_per_ring=[int((kind == k).sum(1).max()) for k in range(len(CLASSES))])
    data["model"] = dict(
        late_isolated=float(m["late_isolated"].mean()), late_isolated_sd=float(m["late_isolated"].std()),
        late_spots=float(m["late_spots"].mean()), late_pairs=float(m["late_pairs"].mean()),
        window_25_32=float(m["isolated"][:, 24:32].mean()), window_97_128=float(m["isolated"][:, 96:128].mean()),
        window_193_256=float(m["isolated"][:, 192:].mean()),
        peak_spots=float(m["spots"].mean(0).max()), peak_hour=int(m["spots"].mean(0).argmax() + 1),
        survival=m["survival"].mean(0).tolist(),
        **{f"{name}_{tag}": float(m[f"{name}_{tag}_events"].sum()/m[f"{name}_{tag}_hours"].sum())
           for name in ("lone", "contested", "free", "beside") for tag in ("late", "all")})
    blocked = histories(lattice(adj, weight, worlds=1000, block_after=LATE, seed=3), adj)
    data["model"]["survival_blocked"] = blocked["survival"].mean(0).tolist()
    data["model"]["late_isolated_blocked"] = float(blocked["late_isolated"].mean())

    # Pruning with the non-spot reading held at the mature level for spots that read spot marker.
    held = histories(lattice(adj, weight, worlds=2000, held=MATURE, seed=5), adj)
    data["held"] = {"hours": list(range(1, 25)), "model": held["spots"].mean(0)[:24].tolist(),
                    "model_native": m["spots"].mean(0)[:24].tolist(), "model_late": float(held["late_isolated"].mean()),
                    **{arm: measured[arm, "evict_mature"]["spots"][:, :24].tolist() for arm in ("neural", "symbolic")},
                    **{f"{arm}_native": measured[arm, "native"]["spots"][:, :24].tolist() for arm in ("neural", "symbolic")}}
    for name, course in (("model", held["spots"].mean(0)), ("model_native", m["spots"].mean(0)),
                         *((f"{arm}{tag}", measured[arm, condition]["spots"].mean(0)) for arm in ("neural", "symbolic")
                           for tag, condition in (("", "evict_mature"), ("_native", "native")))):
        data["held"][f"{name}_trough"] = int(course[2:14].argmin() + 3)

    # Isolated spots against the withdrawal rate of a lone spot.
    grid = np.r_[0., np.geomspace(2e-4, .6, 19)]
    scan = [histories(lattice(adj, weight, worlds=600, lone=v, seed=11 + k), adj) for k, v in enumerate(grid)]
    data["scan"] = dict(rate=grid.tolist(), model=[float(h["late_isolated"].mean()) for h in scan],
                        model_end=[float(h["isolated"][:, 224:].mean()) for h in scan],
                        model_32=[float(h["isolated"][:, 24:32].mean()) for h in scan],
                        model_spots=[float(h["late_spots"].mean()) for h in scan],
                        imposed=list(LONE), support=list(SUPPORT))
    for arm in ("neural", "symbolic"):
        data["scan"][f"{arm}_imposed"] = [interval(measured[arm, f"q0_{v:g}"]["late_isolated"]) for v in LONE]
        names = ["native" if s == 1 else f"support_x{s:g}" for s in SUPPORT]
        data["scan"][f"{arm}_support"] = [interval(measured[arm, name]["late_isolated"]) for name in names]
        data["scan"][f"{arm}_support_rate"] = [rate(arm, name, "lone") for name in names]
        data["scan"][f"{arm}_native_rate"] = rate(arm, "native", "lone")
    scales = np.r_[0., np.geomspace(.003, 1., 15)]
    by_support = [histories(lattice(adj, weight, worlds=600, support=v, seed=70 + k), adj) for k, v in enumerate(scales)]
    data["scan"].update(support_scale=scales.tolist(), model_support=[float(h["late_isolated"].mean()) for h in by_support],
                        model_support_rate=[float(h["lone_late_events"].sum()/h["lone_late_hours"].sum()) for h in by_support])
    data["scan"]["model_at_imposed"] = [float(histories(lattice(adj, weight, worlds=1000, lone=v, seed=90 + k), adj)["late_isolated"].mean())
                                        for k, v in enumerate(LONE)]
    data["scan"]["model_at_support"] = [float(histories(lattice(adj, weight, worlds=1000, support=v, seed=100 + k), adj)["late_isolated"].mean())
                                        for k, v in enumerate(SUPPORT)]
    # Imposed loss of lone spots with the non-spot marker hidden from claims.
    data["blind"] = {"rate": list(BLIND),
                     "model": [float(histories(lattice(adj, weight, worlds=1000, lone=v, blind=True, seed=120 + k), adj)["late_isolated"].mean())
                               for k, v in enumerate(BLIND)],
                     "model_native": float(histories(lattice(adj, weight, worlds=1000, blind=True, seed=130), adj)["late_isolated"].mean())}
    for arm in ("neural", "symbolic"):
        data["blind"][arm] = [interval(measured[arm, f"blindq0_{v:g}"]["late_isolated"]) for v in BLIND]
        data["blind"][f"{arm}_paired"] = [interval(measured[arm, f"blindq0_{v:g}"]["late_isolated"] - measured[arm, f"q0_{v:g}"]["late_isolated"])
                                          for v in BLIND]
        data["blind"][f"{arm}_native"] = interval(measured[arm, "boost_blind"]["late_isolated"] - measured[arm, "native"]["late_isolated"])
    # Slower or faster claims.
    claims = [histories(lattice(adj, weight, worlds=600, claim=s, seed=40 + k), adj) for k, s in enumerate(CLAIMS)]
    data["claims"] = dict(scale=list(CLAIMS), model_32=[float(h["isolated"][:, 24:32].mean()) for h in claims],
                          model_late=[float(h["late_isolated"].mean()) for h in claims],
                          model_half_time=[float(np.argmax(h["isolated"].mean(0) >= .5*h["late_isolated"].mean()) + 1) for h in claims])
    for arm in ("neural", "symbolic"):
        names = ["native" if s == 1 else f"claim_x{s:g}" for s in CLAIMS]
        data["claims"][f"{arm}_32"] = [interval(measured[arm, name]["isolated"][:, 24:32].mean(1)) for name in names]
        data["claims"][f"{arm}_late"] = [interval(measured[arm, name]["late_isolated"]) for name in names]
        data["claims"][f"{arm}_half_time"] = [float(np.argmax(measured[arm, name]["isolated"].mean(0) >= .5*measured[arm, name]["late_isolated"].mean()) + 1)
                                               for name in names]
        data["claims"][f"{arm}_free_rate"] = [rate(arm, name, "free", "all") for name in names]
    # Survival of isolation with and without late claims beside spots.
    data["survival"] = {"hours": list(range(33))}
    for arm in ("neural", "symbolic"):
        for condition in ("native", "late_no_claim"):
            data["survival"][f"{arm}/{condition}"] = measured[arm, condition]["survival"].tolist()
    data["release"] = {arm: float(np.mean([load(arm, "native", s)["release"].mean() for s in SEEDS])) for arm in ("neural", "symbolic")}
    (HERE.parent/"data/017.json").write_text(json.dumps(data, indent=1) + "\n")

    show = worlds.groupby(["arm", "condition"])[["score", "late_isolated", "late_spots", "late_pairs", "survival_32"]].mean().round(3)
    print(show.to_string())
    print("graph", data["graph"])
    print("model", {k: (np.round(v, 4) if not isinstance(v, list) else "...") for k, v in data["model"].items()})
    print("closed", {k: (np.round(v, 4) if not isinstance(v, list) else np.round(v[:8], 3)) for k, v in data["closed"].items()})
    for arm in ("neural", "symbolic"):
        print(arm, {k: (np.round(np.mean(v), 4) if k != "survival" else np.round(np.mean(v, 0)[32], 3)) for k, v in data["native24"][arm].items()})
    print("conflict", data["conflict"])
    print("spacing", {k: np.round(v, 3).tolist() for k, v in data["spacing"].items()})
    print("support model", dict(zip(np.round(scales, 3).tolist(), np.round(data["scan"]["model_support"], 2))))
    print("scan model", dict(zip(np.round(grid, 4).tolist(), np.round(data["scan"]["model"], 2))))
    for arm in ("neural", "symbolic"):
        print(arm, "imposed", np.round(data["scan"][f"{arm}_imposed"], 2).tolist())
        print(arm, "support", np.round(data["scan"][f"{arm}_support"], 2).tolist(), np.round(data["scan"][f"{arm}_support_rate"], 5))
    print("model at imposed", np.round(data["scan"]["model_at_imposed"], 2), "at support", np.round(data["scan"]["model_at_support"], 2))
    print("claims", {k: np.round(v, 2).tolist() for k, v in data["claims"].items()})
    print("exchange", {k: np.round(np.mean(v, 0), 4) for k, v in data["exchange"].items() if k.startswith(("neural", "symbolic"))})
    print("rates", {k: {n: round(x, 5) for n, x in v.items() if n.endswith("late") or n == "free_all"} for k, v in data["rates"].items() if k.endswith(("native", "blind", "x0"))})


if __name__ == "__main__":
    main()
