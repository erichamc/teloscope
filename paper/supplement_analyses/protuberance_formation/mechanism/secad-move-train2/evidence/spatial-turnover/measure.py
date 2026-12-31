# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Count divisions and deaths by region of the bud, and block division by location of the mother.

Writes seeds.json. Extended Data Fig. 5D, E read the counts of the first 24 hours of each established bud.

    uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/evidence/spatial-turnover/measure.py
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY))
from confirm import CENTERS, dx
from feedback_neck import geometry
from feedback_renewal import selected
import replay

ARMS = ("block_apex", "block_distal", "block_lower", "block_all", "distal_quota", "spare_all")
REGIONS = ("sheet", "shaft", "lower_distal", "apex", "detached")


def membership(pos, live):
    z = (9.75 - pos[:, 0]) % 10.
    x = pos[:, 1]
    lateral = (x[:, None] - x[None, :] + 5.) % 10. - 5.
    contact = (lateral**2 + (z[:, None]-z[None, :])**2 <= .55**2) & live[:, None] & live[None, :]
    foot_dx = (x[:, None] - jnp.asarray(CENTERS)[None, :] + 5.) % 10. - 5.
    roots = live & (z > 0.) & jnp.any(foot_dx**2 + z[:, None]**2 <= .55**2, axis=1)

    def advance(carry):
        outer = carry[0] | jnp.any(contact & carry[0][None, :], axis=1)
        return outer, jnp.any(outer != carry[0])

    rooted, _ = jax.lax.while_loop(lambda carry: carry[1], advance, (roots, jnp.asarray(True)))
    top = jnp.max(jnp.where(rooted, z, 0.))
    apex = rooted & (z > 4.) & (z >= top-1.)
    return z, rooted, apex


def make_runner():
    def mark(index, actions, obs, choose, live, key, store):
        return actions, index[None, None]

    run = replay.build("reference", True, store_action_intervention=mark, intervention_names=ARMS)
    ordinary = replay.execute_batched_policy_step

    def wrapped(state, *, samplers, **kwargs):
        def sample(*args):
            out = samplers["A"](*args)
            arm = out["record"]["store"][0, 0]
            pop = state.pops["A"]
            live = pop.alive[0]
            z, rooted, apex = membership(pop.pos[0], live)
            original = out["actions"][0]
            request, die = (original[:, 10:12] > .5).T
            ready = live & (pop.division_elapsed[0] >= 21) & ~die & request
            room = live.size - (live & ~die).sum()
            proposed = selected(ready, pop.life_id[0].astype(jnp.float32), room)
            distal = z > 4.
            quota = jnp.minimum(room, (ready & ~distal).sum())
            priority = jax.random.permutation(jax.random.fold_in(args[6][0], 39401), live.size)
            draw = selected(proposed, priority, quota)
            block = ((arm == 0) & apex) | ((arm == 1) & distal) | ((arm == 2) & ~distal) | (arm == 3)
            # In the quota arm suppress every alternative ready mother when the cap binds;
            # otherwise the normal allocator would fill a dropped mother's slot from the queue.
            quota_request = jnp.where(quota < proposed.sum(), request & (~ready | draw), request)
            actions = original.at[:, 10].set(jnp.where(arm == 4, quota_request, request & ~block))
            actions = actions.at[:, 11].set(die & (arm != 5))
            audit = jnp.column_stack((original, rooted, apex))
            return {**out, "actions": actions[None], "record": {"store": audit[None]}}

        return ordinary(state, samplers={**samplers, "A": sample}, **kwargs)

    def episode(*args):
        with patch.object(replay, "execute_batched_policy_step", wrapped):
            return run(*args)
    return episode


def regions(r):
    live = r["prev"]
    depth = (9.75 - r["before"][:, :, 0]) % 10.
    root, apex = r["store_record"][:, :, -2:].astype(bool).transpose(2, 0, 1)
    distal = depth > 4.
    return dict(sheet=root & (depth <= 1.5), shaft=root & (depth > 1.5) & ~distal,
                lower_distal=root & distal & ~apex, apex=apex, detached=live & ~root)


def verify(trace, arm, start):
    live = trace["prev"]
    original = trace["store_record"][:, :, :14]
    action = trace["action"]
    z = (9.75 - trace["before"][:, :, 0]) % 10.
    active = np.arange(256)[:, None] >= start
    masks = regions(trace)
    np.testing.assert_array_equal(sum(m.astype(int) for m in masks.values()), live)
    untouched = [i for i in range(14) if i not in (10, 11)]
    np.testing.assert_array_equal(original[:, :, untouched], action[:, :, untouched])
    q, die = (original[:, :, 10:12] > .5).transpose(2, 0, 1)
    block = {"block_apex": masks["apex"], "block_distal": z > 4., "block_lower": z <= 4.,
             "block_all": live | ~live}.get(arm, np.zeros_like(live))
    if arm != "distal_quota":
        np.testing.assert_array_equal(action[:, :, 10] > .5, q & ~(active & block))
    deaths = die & ~(active & (arm == "spare_all"))
    np.testing.assert_array_equal(deaths, action[:, :, 11] > .5)
    np.testing.assert_array_equal(live & deaths, trace["death"])
    room = live.shape[1] - (live & ~deaths).sum(1)
    can = live & ~deaths & (trace["age"] >= 21)
    eligible = can & (action[:, :, 10] > .5)
    # Independent CPU reconstruction of the allocator, including priority under crowding.
    order = np.argsort(np.where(eligible, trace["life"], np.iinfo(np.int32).max), axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    np.testing.assert_array_equal(eligible & (rank < room[:, None]), trace["birth"])
    if arm == "distal_quota":
        quota = np.minimum(room, (can & q & ~(active & (z > 4.))).sum(1))
        np.testing.assert_array_equal(trace["births"], quota)
    np.testing.assert_array_equal(live.sum(1) + trace["births"] - trace["deaths"], trace["alive"].sum(1))
    for t in range(start, 256, 17):
        idx = np.flatnonzero(live[t])
        near, base, depth = geometry(trace["before"][t, idx])
        _, labels = connected_components(near, directed=False)
        actual = np.isin(labels, labels[base])
        np.testing.assert_array_equal(actual, ~masks["detached"][t, idx])
        top = depth[actual].max(initial=0.)
        np.testing.assert_array_equal(masks["apex"][t, idx], actual & (depth > 4.) & (depth >= top-1.))
        if t:
            cover = abs(dx(trace["before"][t, idx, 1, None], CENTERS)) <= .25*(1+2e-6)
            surfaces = np.max(np.where(cover & actual[:, None], depth[:, None], 0.), axis=0, initial=0.)
            sheet = np.median(np.maximum(.5, surfaces))
            np.testing.assert_allclose(max(0., top-sheet), trace["height"][t-1], atol=2e-6)


def count_regions(trace, start, stop):
    ready = trace["age"] >= 21
    q = trace["action"][:, :, 10] > .5
    survivors = ~trace["death"]
    events = dict(hours=trace["prev"], requests=q, ready=ready, ready_survivors=ready & survivors,
                  viable_requests=ready & survivors & q, divisions=trace["birth"], deaths=trace["death"])
    return {region: {name: int((mask[start:stop] & arr[start:stop]).sum()) for name, arr in events.items()}
            for region, mask in regions(trace).items()}


def metrics(trace, start):
    height = trace["height"][start:]
    root = trace["store_record"][start:, :, 14].astype(bool)
    z = (9.75-trace["before"][start:, :, 0]) % 10.
    top = np.where(root, z, 0.).max(1)
    stop = min(start+24, 255)
    frames = {t: dict(root=root[t-start], depth=z[t-start]) for t in range(start, stop+1)}
    early = balance(trace, frames, start, stop) if stop > start else None
    hits = np.flatnonzero(height >= 6.)
    crossing = None
    if hits.size:
        t = int(start + hits[0])
        pos = trace["pos"][t, trace["alive"][t]]
        near, foot, depth = geometry(pos)
        _, labels = connected_components(near, directed=False)
        attached = np.isin(labels, labels[foot])
        cover = abs(dx(pos[:, 1, None], CENTERS)) <= .25*(1+2e-6)
        surfaces = np.max(np.where(cover & attached[:, None], depth[:, None], 0.), axis=0, initial=0.)
        crest = float(depth[attached].max(initial=0.))
        sheet = float(np.median(np.maximum(.5, surfaces)))
        np.testing.assert_allclose(crest-sheet, height[hits[0]], atol=2e-6)
        crossing = dict(hour=t+1, crest=crest, sheet=sheet, crest_change=crest-float(top[0]),
                        sheet_change=sheet-float(top[0]-trace["height"][start-1]))
    return dict(six=int(height.max() >= 6.), tall=float(np.mean(height >= 4.05)),
                peak=float(height.max()), absolute_crest=float(top.mean()),
                first_six=crossing, early_balance=early, final_height=float(height[-1]),
                final24_tall=float(np.mean(height[-24:] >= 4.05)),
                population=float(trace["prev"][start:].sum(1).mean()),
                at_capacity=float((trace["prev"][start:].sum(1) == 128).mean()),
                daughters=int(trace["births"][start:].sum()), deaths=int(trace["deaths"][start:].sum()))


def balance(r, fs, lo, hi, cutoff=4.):
    """Event counts telescope exactly into change in rooted population above the cutoff."""
    events = dict(daughters=0, deaths=0, crossings_up=0, crossings_down=0, attachment=0, detachment=0)
    placement=dict(daughters_of_distal_mothers=0,daughters_placed_outside=0,daughters_from_outside=0)
    for t in range(lo, hi):
        a, b = fs[t], fs[t+1]
        old = a["root"] & (a["depth"] > cutoff)
        new = b["root"] & (b["depth"] > cutoff)
        unchanged = r["prev"][t] & r["prev"][t+1] & (r["life"][t] == r["life"][t+1])
        newborn = r["prev"][t+1] & ~unchanged
        entered = unchanged & new & ~old
        left = unchanged & old & ~new
        events["daughters"] += int((newborn & new).sum())
        mothers=r["parent"][t+1,newborn]
        np.testing.assert_array_equal(np.sort(mothers),np.sort(r["life"][t,r["birth"][t]]))
        distal_mother=np.isin(mothers,r["life"][t,old])
        placement["daughters_of_distal_mothers"]+=int(distal_mother.sum())
        placement["daughters_placed_outside"]+=int((distal_mother & ~new[newborn]).sum())
        placement["daughters_from_outside"]+=int((~distal_mother & new[newborn]).sum())
        events["deaths"] += int((old & ~unchanged).sum())
        events["crossings_up"] += int((entered & a["root"]).sum())
        events["crossings_down"] += int((left & b["root"]).sum())
        events["attachment"] += int((entered & ~a["root"]).sum())
        events["detachment"] += int((left & ~b["root"]).sum())
    start = int((fs[lo]["root"] & (fs[lo]["depth"] > cutoff)).sum())
    end = int((fs[hi]["root"] & (fs[hi]["depth"] > cutoff)).sum())
    assert end - start == events["daughters"] - events["deaths"] + events["crossings_up"] - events["crossings_down"] + events["attachment"] - events["detachment"]
    assert events["daughters"]==placement["daughters_of_distal_mothers"]-placement["daughters_placed_outside"]+placement["daughters_from_outside"]
    exposure = int(sum((fs[t]["root"] & (fs[t]["depth"] > cutoff)).sum() for t in range(lo, hi)))
    return dict(start=start, end=end, hours=int(hi-lo), cell_hours=exposure, **events, **placement)


def example(trace, start):
    t, mother = np.argwhere((regions(trace)["apex"] & trace["birth"])[start:-3])[0]
    t = int(t + start)
    mother_id = trace["life"][t, mother]
    is_new = trace["prev"][t+1] & ~np.isin(trace["life"][t+1], trace["life"][t, trace["prev"][t]])
    newborn = np.flatnonzero(is_new & (trace["parent"][t+1] == mother_id)).item()
    pos = trace["before"][t]
    separation = np.linalg.norm((pos-pos[mother]+5.) % 10.-5., axis=1)
    neighbor = np.argmin(np.where(trace["prev"][t] & (trace["life"][t] != mother_id), separation, np.inf))
    roles = dict(mother=int(mother_id), daughter=int(trace["life"][t+1, newborn]),
                 neighbor=int(trace["life"][t, neighbor]))
    rows = []
    for hour in range(t-3, t+4):
        for role, ident in roles.items():
            slots = np.flatnonzero(trace["prev"][hour] & (trace["life"][hour] == ident))
            if slots.size:
                i = slots.item()
                rows.append(dict(hour=hour, role=role, depth=float((9.75-trace["before"][hour,i,0]) % 10.),
                                 clock=float(trace["age"][hour,i]), request=int(trace["action"][hour,i,10]),
                                 divides=int(trace["birth"][hour,i]), dies=int(trace["death"][hour,i])))
    return dict(identities=roles, hour=t, neighbor_distance=float(separation[neighbor]), records=rows)


def process(run, seed):
    native = run(seed, "native", 0, 256)
    verify(native, "native", 0)
    hits = np.flatnonzero(native["height"] >= 4.05)
    start = int(hits[0]+1) if hits.size else 256
    row = dict(seed=seed, start=start, flat_to_fork=count_regions(native, 0, start))
    if start == 256:
        return row
    row.update(first24=count_regions(native, start, min(256, start+24)),
               remaining=count_regions(native, start, 256), fork_height=float(native["height"][start-1]),
               arms={"native": metrics(native, start)})
    if seed == 3:
        row.update(example=example(native, start), anchor_score=float(native["reward"].mean(dtype=float)),
                   anchor_peak=float(native["height"].max()))
        return row
    for arm in ARMS:
        trace = run(seed, arm, start, 256)
        for k in ("before", "prev", "obs", "life", "age", "store", "base_action", "store_record"):
            np.testing.assert_array_equal(native[k][:start+1], trace[k][:start+1])
        for k in ("pos", "action", "birth", "death", "height"):
            np.testing.assert_array_equal(native[k][:start], trace[k][:start])
        verify(trace, arm, start)
        row["arms"][arm] = metrics(trace, start)
    return row


def start_worker():
    global runner
    runner = make_runner()


def measure(seed):
    row = process(runner, seed)
    print(seed, row["start"], flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written file")
    parser.add_argument("--processes", type=int, default=4)
    args = parser.parse_args()
    # Seed 3 is the best rollout of the policy among seeds 0-15.
    with ProcessPoolExecutor(args.processes, multiprocessing.get_context("spawn"), start_worker) as pool:
        movie, *rows = pool.map(measure, (3, *range(39400, 39448)))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "seeds.json").write_text(json.dumps(dict(seeds=rows, movie=movie), separators=(",", ":"), allow_nan=False) + "\n")
