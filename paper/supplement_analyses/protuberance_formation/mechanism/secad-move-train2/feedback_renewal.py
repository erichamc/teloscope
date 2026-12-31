# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Paired replay with a fixed native schedule of realized deaths and daughters.

Baseline uses replay.build. The fork reuses its saved policy sampler, keys, stepping and reward calculation.
Event selection is the only change; native controls verify matching trajectories.
Writes feedback_renewal_confirmation.json. Extended Data Fig. 5D reads its native and shuffle_deaths arms.

    uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_renewal.py
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

import replay
from shape_test import branches

START, STOP = 144, 168
NAMES = ("native", "shuffle_deaths", "lottery_births", "withhold_recycling", "delay_one_hour")


def selected(allowed, order, n):
    """First n allowed slots in ascending order, including ties stably."""
    ordered = jnp.argsort(jnp.where(allowed, order, jnp.inf), stable=True)
    rank = jnp.zeros_like(ordered).at[ordered].set(jnp.arange(ordered.size))
    return allowed & (rank < n)


def commanded(action, pop, key, arm, nb, nd, deaths_by_age):
    live = pop.alive[0]
    old = pop.division_elapsed[0] >= 21
    age_order = pop.life_id[0].astype(jnp.float32)
    request = action[0, :, 10] > .5
    original = action[0, :, 11] > .5
    rand_death, rand_birth = jax.random.uniform(jax.random.fold_in(key, 80234),
                                                (2, live.size))
    # Make the smallest death-count correction, randomizing only necessary ties.
    dying = selected(live, (~original) * 2. + rand_death, nd)
    # At matched births/deaths, preserving deaths per clock bin preserves the
    # entire future supply of ready cells. Each birth resets both clocks.
    group = jnp.where(live, jnp.minimum(pop.division_elapsed[0].astype(int), 21), 22)
    priority = jnp.where(arm == 1, rand_death, (~original)*2. + rand_death)
    order = jnp.lexsort((priority, group))
    rank = jnp.zeros_like(order).at[order].set(jnp.arange(live.size))
    counts = jnp.bincount(group, length=23)
    within_group = rank - (jnp.cumsum(counts) - counts)[group]
    by_age = within_group < jnp.append(deaths_by_age, 0)[group]
    dying = jnp.where(arm == 3, dying, by_age)
    dying = jnp.where(arm == 4, original & live, dying)
    # Native packed living order is birth order, with new daughters appended.
    # Requests have priority. Top up from other ready survivors only if required.
    can_divide = live & old & ~dying
    rank = jnp.where(arm == 2, rand_birth, age_order / 1000000.)
    parents = selected(can_divide, (~request)*2. + rank, nb)
    delay_parents = selected(can_divide & request, age_order, live.size - live.sum())
    parents = jnp.where(arm == 4, delay_parents, parents)
    return action.at[0,:,10].set(parents).at[0,:,11].set(dying)


def make_runner(seeds, schedules):
    """Read age and identity from the archived sampler's current physical state.

    The hook receives only live flags, so expose the pre-step population to it
    while the normal execute_batched_policy_step traces the archived sampler.
    The original module is restored on return; the replay source stays intact.
    """
    def keys_for_seed(seed):
        key, _ = jax.random.split(jax.random.PRNGKey(seed))
        def step(key, _):
            key, ka, _ = jax.random.split(key, 3)
            return key, ka
        return jax.lax.scan(step, key, None, length=256)[1]
    keys = jax.vmap(keys_for_seed)(jnp.array(seeds))
    schedule = jnp.array(schedules)
    context = {}
    original_step = replay.execute_batched_policy_step

    def wrapped_step(state, **kwargs):
        context["state"] = state
        try:
            return original_step(state, **kwargs)
        finally:
            context.clear()

    def change(index, action, obs, choose, live, key):
        state = context["state"]
        t = state.step_idx[0]
        matched = (keys[:, t, :] == key).all(axis=1)
        row = jnp.argmax(matched)
        nb, nd, restricted = schedule[row, t, :3]
        # A missing key in the withholding arm trips the exact mortality check.
        nd = jnp.where(matched.any(), nd, live.sum())
        nb = jnp.where(index == 3, restricted, nb)
        changed = commanded(action, state.pops["A"], key, index, nb, nd, schedule[row,t,3:])
        return action.at[...,10:12].set(jnp.where(index >= 0, changed[...,10:12], action[...,10:12]))

    def probe(obs, choose):
        return choose(obs)[..., 10:12]

    run = replay.build("reference", True, action_intervention=change,
                       intervention_names=("clamp", *NAMES[1:]), fate_probe=probe)
    def episode(seed, arm):
        with patch.object(replay, "execute_batched_policy_step", wrapped_step):
            r = run(seed, ("clamp", *NAMES[1:])[arm], START, STOP)
        raw = r["probe"] > .5
        died = r["death"]
        r["corrections"] = np.column_stack((
            (died & ~raw[..., 1]).sum(1), (r["prev"] & raw[..., 1] & ~died).sum(1),
            (r["birth"] & ~raw[..., 0]).sum(1)))
        return r
    return episode


def supported(r, t):
    """Cells above 1.25 with a contact path down to a rooted basal cell."""
    mask = np.zeros(r["prev"].shape[1], bool)
    for b in branches(r, t):
        mask[b] = True
    return mask


def local_budget(r):
    measures = dict(births=0, deaths=0, recycled_now=0, recycled_supported=0,
                    births_supported=0, deaths_supported=0, random_births_supported=0.,
                    random_deaths_supported=0., blocked_requests=0)
    for t in range(START, STOP):
        live = r["prev"][t]
        died = r["death"][t]
        ready = live & (r["age"][t] >= 21) & (r["action"][t,:,10] > .5)
        rooted = supported(r, t)
        parents = np.flatnonzero(ready & ~died)
        parents = parents[np.argsort(r["life"][t, parents])]
        n_birth = int(r["births"][t])
        np.testing.assert_array_equal(np.sort(parents[:n_birth]), np.flatnonzero(r["birth"][t]))
        # On the same pre-step state, allowing only slots empty before this
        # hour leaves exactly the first (128 - N) native parents admitted.
        marginal = parents[128-int(live.sum()):n_birth]
        measures["births"] += n_birth
        measures["deaths"] += int(died.sum())
        measures["recycled_now"] += len(marginal)
        measures["recycled_supported"] += int(rooted[marginal].sum())
        measures["births_supported"] += int((r["birth"][t] & rooted).sum())
        measures["deaths_supported"] += int((died & rooted).sum())
        measures["random_births_supported"] += n_birth * (rooted[parents].mean() if len(parents) else 0.)
        for age_bin in np.unique(np.minimum(21, r["age"][t,live])):
            stratum = live & (np.minimum(21,r["age"][t]) == age_bin)
            if stratum.any():
                measures["random_deaths_supported"] += (died & stratum).sum()*rooted[stratum].mean()
        measures["blocked_requests"] += len(parents) - n_birth
    return measures


def summary(r):
    window=slice(START, STOP)
    return dict(height_end=float(r["height"][STOP-8:STOP].mean()),
                height_recovery=float(r["height"][STOP+8:STOP+24].mean()),
                height_late=float(r["height"][192:].mean()),
                reward_end=float(r["reward"][STOP-8:STOP].mean()),
                supported_end=float(np.mean([supported(r,t).sum() for t in range(STOP-7,STOP+1)])),
                n_end=int(r["alive"][STOP-1].sum()), births=int(r["birth"][window].sum()),
                deaths=int(r["death"][window].sum()), corrections=r["corrections"][window].sum(0).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage",choices=["development","confirmation"],nargs="?",default="confirmation")
    p.add_argument("--out",type=Path,default=replay.HERE,help="Folder of the written file")
    opt=p.parse_args()
    seeds=range(1680,1688) if opt.stage=="development" else range(1696,1728)
    reference=replay.build("reference",True)
    templates={}
    schedules=[]
    for seed in seeds:
        native=reference(seed,"native",0,256)
        births=native["births"]
        deaths=native["deaths"]
        empty=128-int(native["prev"][START].sum())
        remaining=empty-np.cumsum(np.r_[0,births[START:STOP-1]])
        withheld=births.copy()
        withheld[START:STOP]=np.minimum(births[START:STOP],np.maximum(0,remaining))
        templates[seed]=(births,deaths,empty,withheld)
        age_bins=np.minimum(native["age"].astype(int),21)
        by_age=np.stack([(native["death"] & (age_bins == b)).sum(1) for b in range(22)],axis=-1)
        schedules.append(np.column_stack((births,deaths,withheld,by_age)))
    runner=make_runner(list(seeds),schedules)
    output={}
    for seed in seeds:
        native=reference(seed,"native",0,256)
        births,deaths,empty,withheld=templates[seed]
        row=dict(initial_n=128-empty, initial_height=float(native["height"][START-1]),
                 local_budget=local_budget(native),
                 empty_at_fork=empty, blocked=int((births-withheld).sum()),arms={})
        for arm,name in enumerate(NAMES):
            schedule=withheld if arm==3 else births
            r=runner(seed,arm)
            for field in ("before","prev","life"):
                np.testing.assert_array_equal(native[field][:START+1],r[field][:START+1])
            if arm==0:
                for field in ("pos","alive","life","birth","death","height","reward"):
                    np.testing.assert_array_equal(native[field],r[field])
            win=slice(START,STOP)
            if arm != 4:
                np.testing.assert_array_equal(r["death"][win].sum(1),deaths[win])
            if arm in (0,1,2):
                for age_bin in range(22):
                    def age_mask(trace):
                        return trace["prev"][win] & (np.minimum(trace["age"][win],21)==age_bin)
                    np.testing.assert_array_equal(age_mask(native).sum(1),age_mask(r).sum(1))
                    np.testing.assert_array_equal((age_mask(native) & native["death"][win]).sum(1),
                                                  (age_mask(r) & r["death"][win]).sum(1))
            row["arms"][name]=summary(r)
            if arm == 4:
                actual = r["death"][win]
                np.testing.assert_array_equal(actual, r["probe"][win,:,1]>.5)
                viable = r["prev"][win] & ~actual & (r["age"][win]>=21) & (r["probe"][win,:,0]>.5)
                quota = np.minimum(128-r["prev"][win].sum(1), viable.sum(1))
            else:
                quota = schedule[win]
            np.testing.assert_array_equal(r["birth"][win].sum(1),quota)
            row["arms"][name]["trajectory"]=[float(r["height"][i]) for i in (143,151,159,167,175,191,223,255)]
        output[seed]=row
        print(seed,empty,row["blocked"],[round(v["height_end"],2) for v in row["arms"].values()],flush=True)
    opt.out.mkdir(parents=True,exist_ok=True)
    destination = opt.out / f"feedback_renewal_{opt.stage}.json"
    destination.write_text(json.dumps(output, indent=1) + "\n")


if __name__=="__main__":
    main()

