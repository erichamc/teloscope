# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""The biological endpoints of each survey task, measured on whole episodes of either policy.

study(case) gives the hourly measurements, one scalar each. outcomes(case, series) summarizes them over an episode,
and objective(case, series) is the task score. The measurements never enter the policy. Observation, action and
state come from the same transition. Tasks are identified by number (see pages/analysis/README.md).
"""
from types import SimpleNamespace

import numpy as np


def _avg(x, mask):
    import jax.numpy as jnp
    return jnp.sum(jnp.where(mask, x, 0.)) / jnp.maximum(jnp.sum(mask), 1)


def _dist(p, q, size, wrap=True):
    import jax.numpy as jnp
    delta = p[:, None, :] - q[None, :, :]
    if wrap:
        delta -= size * jnp.round(delta / size)
    return jnp.linalg.norm(delta, axis=-1)


def _group(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    pop = nxt.pops["A"]
    r = _dist(pop.pos, pop.pos, jnp.asarray(env.world_static.size))
    pair = pop.alive[:, None] & pop.alive[None, :] & ~jnp.eye(len(r), dtype=bool)
    if case == "001":
        nearby = jnp.sum(pair & (r <= .85), axis=1)
        cue = nxt.fields[env.world_static.field_names.index("cue")].mean()
        return {"nearby": _avg(nearby, pop.alive), "cue": cue}
    # Include the focal cell, as in the two-radius target of six.
    core = 1 + jnp.sum(pair & (r <= .83333334), axis=1)
    outer = 1 + jnp.sum(pair & (r <= 1.66666668), axis=1)
    return {"core": _avg(core, pop.alive), "outer": _avg(outer, pop.alive),
            "near_six": _avg((core >= 5) & (outer <= 7), pop.alive)}


def _sorting(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    a, b = nxt.pops["A"], nxt.pops["B"]
    pos = jnp.concatenate((a.pos, b.pos))
    live = jnp.concatenate((a.alive, b.alive))
    typ = jnp.arange(len(pos)) >= len(a.pos)
    size = jnp.asarray(env.world_static.size)
    if case == "003":
        r = _dist(pos, pos, size)
        valid = live[:, None] & live[None, :] & ~jnp.eye(len(pos), dtype=bool)
        gap = jnp.maximum(r - .5, 0.)
        same = (typ[:, None] == typ[None, :]) & valid
        weight = jnp.exp(-gap / .5) * valid
        purity = (weight * same).sum(1) / jnp.maximum(weight.sum(1), 1e-8)
        return {"purity": _avg(purity, live), "same_distance": _avg(r, same)}
    angles = pos * (2 * jnp.pi / size)
    center = jnp.arctan2((jnp.sin(angles) * live[:, None]).sum(0),
                          (jnp.cos(angles) * live[:, None]).sum(0)) * size / (2 * jnp.pi)
    delta = pos - center
    delta -= size * jnp.round(delta / size)
    radii = jnp.linalg.norm(delta, axis=-1)
    angle = jnp.arctan2(delta[:, 1], delta[:, 0])
    sector = jnp.mod(jnp.floor(16 * angle / (2 * jnp.pi)).astype(int), 16)
    occupied = ((sector[:, None] == jnp.arange(16)) & (typ & live)[:, None]).any(0)
    rank = _avg(radii[len(a.pos):][None, :] > radii[:len(a.pos), None],
                a.alive[:, None] & b.alive[None, :])
    return {"outer_rank": rank, "sectors": occupied.sum()}


def _polarity(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    from teloscope_axis_selection.rewards import SecAPolarityParams, _components
    p = nxt.pops["A"]
    idx = env.world_static.field_names.index("secA")
    values = env._sample_field_values(nxt.fields, jnp.array([idx]), p.pos)
    res = _components(SimpleNamespace(params=SecAPolarityParams()), dict(
        pos={"A":p.pos}, alive={"A":p.alive}, field_values={"A":values},
        field_names=("secA",), world_size=env.world_static.size))
    return {"pole_contrast":res["pole_contrast"], "purity":res["purity"],
            "dipole_y":res["director"][0], "dipole_x":res["director"][1]}


def _organizers(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    b = nxt.pops["B"]
    centers = jnp.array([[2.5, 5.], [7.5, 5.]])
    d = _dist(b.pos, centers, jnp.asarray(env.world_static.size))
    member = (d <= 2.) & b.alive[:, None]
    counts = member.sum(0)
    ids = jnp.max(jnp.where(member, b.life_id[:, None], -1), axis=0)
    return {**{f"ring_n{i}":counts[i] for i in range(2)},
            **{f"ring_id{i}":jnp.where(counts[i] == 1, ids[i], -1) for i in range(2)}}


def _spots(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    a, b = nxt.pops["A"], nxt.pops["B"]
    size = jnp.asarray(env.world_static.size)
    dbb, dba = _dist(b.pos, b.pos, size), _dist(b.pos, a.pos, size)
    bb = (dbb <= .81) & b.alive[:, None] & b.alive[None, :] & ~jnp.eye(len(dbb), dtype=bool)
    ba = (dba <= .81) & b.alive[:, None] & a.alive[None, :]
    iso = b.alive & ~bb.any(1) & ba.any(1)
    # Clone identities persist across fate changes; slots are recycled.
    by_clone = jnp.zeros(128, jnp.int32).at[jnp.clip(b.clone_id, 0, 127)].max(iso.astype(jnp.int32))
    bits = (by_clone.reshape(16, 8) * (1 << jnp.arange(8))).sum(1)
    return {"spots":iso.sum(), "touching":bb.sum() / 2,
            **{f"spot_bits{i}":bits[i] for i in range(16)}}


def _domains(case, env, state, nxt, obs, actions):
    """Share of cells whose intended ligand is at least 0.5 and above the two others, and the squared error."""
    import jax
    import jax.numpy as jnp
    p = nxt.pops["Tissue"]
    zone = jnp.clip(jnp.floor((p.pos[:, 1] - 2) * .75).astype(int), 0, 2)
    target = jax.nn.one_hot(zone, 3)
    indices = jnp.array([env.world_static.field_names.index("sec" + c) for c in "ABC"])
    fields = env._sample_field_values(nxt.fields, indices, p.pos)
    wanted = (fields * target).sum(-1)
    correct = (wanted >= .5) & (wanted > jnp.where(target > 0, -jnp.inf, fields).max(-1))
    return {"correct":(correct * p.alive).sum() / p.alive.sum(),
            "mse":((fields - target)**2 * p.alive[:, None]).sum() / (3 * p.alive.sum())}


def _patch(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    f = nxt.fields[env.world_static.field_names.index("secA")]
    size = jnp.asarray(env.world_static.size)
    y = (jnp.arange(f.shape[0]) + .5) * size[0] / f.shape[0] - size[0] / 2
    x = (jnp.arange(f.shape[1]) + .5) * size[1] / f.shape[1] - size[1] / 2
    inner = y[:, None]**2 + x[None, :]**2 <= .85**2
    return {"radius":jnp.sqrt(jnp.mean(f > .5) * size.prod() / jnp.pi),
            "center":_avg(f, inner), "outside":jnp.sqrt(_avg(f**2, ~inner))}


def _zonation(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    res = {}
    for typ in ("A", "B"):
        pop = nxt.pops[typ]
        region = jnp.clip(jnp.floor(.3 * pop.pos[:, 1]).astype(int), 0, 2)
        for k in range(3):
            res[f"{typ}_{k}"] = jnp.sum(pop.alive & (region == k))
    return res


def _profile(case, env, state, nxt, obs, actions):
    from teloscope_scale_dependent_gradient.rewards import GradientParams, components
    s = dict(pos={t:p.pos for t,p in nxt.pops.items()}, alive={t:p.alive for t,p in nxt.pops.items()},
             fields=nxt.fields, field_names=env.world_static.field_names, world_size=env.world_static.size)
    r = components(GradientParams(), s)
    return {k:r[k] for k in ("rmse", "sheet_length", "source_mean", "edge_mean")}


def _oscillation(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    p = state.pops["A"]
    q = nxt.field_efflux["A"][:, env.world_static.field_names.index("secA")]
    out = {"pop_flux":_avg(q, p.alive)}
    if case == "105":
        top = p.pos[:, 0] < .5 * env.world_static.size[0]
        return {**out, "half0":_avg(q, p.alive & top), "half1":_avg(q, p.alive & ~top)}
    # All 104 potential slots, excluding the permanently empty slots from means.
    # These tasks have fixed cell identities. Negative flux is reserved for absence.
    for k in range(len(q)):
        out[f"flux_cell{k}"] = jnp.where(p.alive[k], q[k], -1.)
    return out


def _migration(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    p = nxt.pops["A"]
    d = jnp.linalg.norm(p.pos - nxt.pops["emitter"].pos[0], axis=-1)
    return {"distance":_avg(d, p.alive), "near":_avg(d <= 2., p.alive)}


def _relay(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    p = state.pops["A"]
    q = nxt.field_efflux["A"][:, env.world_static.field_names.index("secA")]
    output = p.alive & (p.pos[:, 0] >= .9 * env.world_static.size[0])
    return {"pulse":jnp.max(obs["A"][:, 18]), "output_flux":_avg(q, output),
            "clipped_output":_avg(jnp.clip(q / .5, 0., 1.), output)}


def _surveillance(case, env, state, nxt, obs, actions):
    import jax.numpy as jnp
    old, new = state.pops["A"], nxt.pops["A"]
    survives = old.alive & new.alive & (old.life_id == new.life_id)
    return {"healthy_losses":jnp.sum(old.alive & ~survives),
            "healthy_births":jnp.sum(new.alive & ~survives)}


_MEASURE = {"001":_group, "002":_group, "003":_sorting, "004":_sorting,
            "009":_polarity, "014":_organizers, "017":_spots, "020":_domains,
            "023":_patch, "025":None, "032":None, "101":_zonation,
            "104":_profile, "105":_oscillation, "108":_oscillation, "109":_migration,
            "110":_relay, "123":_surveillance}


def study(case):
    measure = _MEASURE[case]
    if measure is None:
        return None  # The simulation always records the number of living cells of each type.
    return SimpleNamespace(measure=lambda *args: measure(case, *args))


def objective(case, series):
    """The task score, the mean hourly reward. For signal relay (110), the shaped reward is summed back to its score."""
    r = np.asarray(series["global_reward"], dtype=float)
    if case == "110":
        if len(r) != 96:
            raise ValueError("Relay fidelity requires a complete 96-hour episode")
        return float(r @ (.99 ** (np.arange(len(r)) - (len(r) - 1))))
    return float(r.mean())


def _harmonics(x):
    """Complex 12-hour first harmonic of each nonoverlapping 12-hour cycle."""
    x = np.asarray(x, dtype=float)
    shape = (-1, 12, *x.shape[1:])
    return np.einsum("bt...,t->b...", x.reshape(shape), np.exp(-2j*np.pi*np.arange(12)/12)) / 6


def outcomes(case, series):
    s = {k:np.asarray(v) for k,v in series.items()}
    n = len(s["global_reward"])
    late = slice(n // 2, None)
    def avg(k, sl=late):
        return float(np.mean(s[k][sl], dtype=float))
    def pct(k, sl=late):
        return 100 * avg(k, sl)
    if case == "001":
        c = np.clip(s["cue"].astype(float), 0., 1.)
        near = s["nearby"].astype(float)
        return {"Nearby cells, weighted by cue level (neighbors, whole episode)":np.average(near, weights=c),
                "Nearby cells, weighted by one minus cue level (neighbors, whole episode)":np.average(near, weights=1-c)}
    if case == "002":
        return {"Cells in both target neighborhoods (%, final 128 h)":pct("near_six"),
                "Inner neighborhood including focal cell (cells, final 128 h)":avg("core"),
                "Outer neighborhood including focal cell (cells, final 128 h)":avg("outer")}
    if case == "003":
        return {"Like-type share of nearby neighbors (distance-weighted %, final 128 h)":pct("purity"),
                "Mean separation of like-type pairs (world units, final 128 h)":avg("same_distance")}
    if case == "004":
        return {"Core–shell pairs with the shell cell farther out (%, final 96 h)":pct("outer_rank"),
                "Angular sectors with a shell cell (of 16, final 96 h)":avg("sectors")}
    if case == "009":
        return {"High-to-low pole concentration difference (field units, final 96 h)":avg("pole_contrast"),
                "Dipole share of low-order angular modes (regularized %, final 96 h)":pct("purity")}
    if case == "014":
        counts = np.stack([s[f"ring_n{i}"] for i in range(2)])
        spells = []
        for i in range(2):
            ids = s[f"ring_id{i}"]
            cuts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, n]
            valid = ids[cuts[:-1]] >= 0
            spells.append(max(np.diff(cuts)[valid], default=0))
        return {"Niche-hours with exactly one organizer (%, whole episode)":100 * (counts == 1).mean(),
                "Empty niche-hours (%, whole episode)":100 * (counts == 0).mean(),
                "Longest uninterrupted single-organizer tenure (h, mean of two niches)":np.mean(spells)}
    if case == "017":
        packed = np.column_stack([s[f"spot_bits{i}"] for i in range(16)]).astype(np.uint8)
        mask = np.unpackbits(packed, axis=1, bitorder="little")[:, :127].astype(bool)
        # Each measured hour counts uninterrupted survivors as a NUMBER per tissue.
        # A completely blank tissue has zero survivors and zero isolated spots.
        sustained = np.lib.stride_tricks.sliding_window_view(mask[late], 33, axis=0).all(-1).sum(1)
        return {"Isolated spot cells (cells, final 128 h)":avg("spots"),
                "Same isolated spots sustained for the next 32 h (cells, late start times)":sustained.mean(),
                "Touching spot-fate pairs (pairs, final 128 h)":avg("touching")}
    if case == "020":
        return {"Dominant intended concentration at or above 0.5 (%, final 128 h)":100 * float(s["correct"][late].mean(dtype=float)),
                "Extracellular one-hot RMSE (field units, final 128 h)":float(np.sqrt(s["mse"][late].mean(dtype=float)))}
    if case == "023":
        return {"Equivalent patch radius above half target (world units, final 128 h)":avg("radius"),
                "Concentration inside target disk (field units, final 128 h)":avg("center"),
                "RMS concentration outside target disk (field units, final 128 h)":avg("outside")}
    if case == "025":
        a, b = s["count/A"][late], s["count/B"][late]
        return {"Total differentiated cells (cells, final 256 h)":np.mean(a+b),
                "Absolute fate imbalance (cells, final 256 h)":np.mean(np.abs(a-b)),
                "Absolute deviation from 96 differentiated cells (cells, final 256 h)":np.mean(np.abs(a+b-96))}
    if case == "032":
        count = s["count/A"]
        return {"Colony size (cells, final 128 h)":count[late].mean(),
                "Absolute deviation from 64 cells (cells, final 128 h)":np.abs(count[late]-64).mean(),
                "Peak excess above 64 cells (cells, whole episode)":max(0., float(count.max())-64)}
    if case == "101":
        a, b = (np.stack([s[f"{t}_{k}"][late] for k in range(3)]) for t in ("A","B"))
        target_a = np.array([6,15,24])[:, None]
        # Add the absolute error for both fates; absent zones retain full error.
        cells_off = np.abs(a-target_a) + np.abs(b-(30-target_a))
        return {"Differentiated cells per zone (cells, final 256 h)":(a+b).mean(),
                "Regional fate-count error (sum of both absolute errors per zone, final 256 h)":cells_off.mean(),
                "Residual progenitors (cells, final 256 h)":avg("count/SC1")+avg("count/SC2")}
    if case == "104":
        return {"Error from target concentration profile (RMS field units, final 128 h)":avg("rmse"),
                "Sheet length (world units, final 128 h)":avg("sheet_length"),
                "Source-to-edge concentration difference (field units, final 128 h)":avg("source_mean")-avg("edge_mean")}
    if case == "105":
        left, right = (_harmonics(s[name][late]) for name in ("half0", "half1"))
        lag = np.abs(np.angle(left * np.conj(right))) * 12 / (2*np.pi)
        amp = np.minimum(np.abs(left), np.abs(right))
        return {"Whole-tissue 12 h secretion amplitude (amount per cell per h, final 96 h)":np.abs(_harmonics(s["pop_flux"][late])).mean(),
                "Cycles with both halves active and within 1 h of phase (%, final 96 h)":100*np.mean((amp >= .1) & (lag < 1))}
    if case == "108":
        keys = sorted((k for k in s if k.startswith("flux_cell")), key=lambda k:int(k[9:]))
        flux = np.column_stack([s[k][late] for k in keys])
        valid = np.all(flux >= 0, axis=0)
        amplitudes = np.abs(_harmonics(flux[:,valid]))
        return {"Individual 12 h secretion amplitude (amount per cell per h, final 96 h)":amplitudes.mean(),
                "Tissue-wide 12 h secretion amplitude (amount per cell per h, final 96 h)":np.abs(_harmonics(s["pop_flux"][late])).mean(),
                "Native directed wave power (unweighted, 0–1, final 96 h)":avg("reward/global_traveling_wave") / .5}
    if case == "109":
        return {"Cells within two units of the source (%, final 128 h)":pct("near"),
                "Distance to source (world units, final 128 h)":avg("distance")}
    if case == "110":
        cue = s["pulse"] > .5
        rate, clipped = s["output_flux"], s["clipped_output"]
        masks = [(np.arange(n) >= lag) & cue[np.maximum(np.arange(n)-lag, 0)] for lag in range(25)]
        def fidelity(mask, lag):
            if not mask.any() or mask.all():
                return 0.
            contrast = max(0., float(clipped[mask].mean()-clipped[~mask].mean()))
            return contrast * mask.sum()/max(1, cue.sum()) * np.exp(-lag/24.)
        lag = int(np.argmax([fidelity(mask, i) for i,mask in enumerate(masks)]))
        on = masks[lag]
        return {"Output during delayed cue (amount per cell per h, episode-best common lag)":rate[on].mean(),
                "Output outside delayed cue (amount per cell per h, episode-best common lag)":rate[~on].mean(),
                "Selected common delay (h, terminal native criterion)":float(lag)}
    if case == "123":
        return {"Healthy cell identities lost (cells, whole episode)":s["healthy_losses"].sum(),
                "Healthy cell census (cells, whole episode)":avg("count/A", slice(None)),
                "Target cell burden (cell-hours, whole episode)":s["count/C"].sum(),
                "Target cells remaining (cells, final hour)":s["count/C"][-1]}
    raise KeyError(case)
