# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Matched motor-direction tests in established attached protrusions."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from replay import HERE, build


NAMES = ("swap_speed", "random_heading", "mirror_heading", "dominant_cue",
         "long_only", "short_only", "swap_heading_within_cue", "no_cross_heading",
         "mirror_if_long", "mirror_if_short")


def donors(labels, noise):
    destination = jnp.argsort(labels, stable=True)
    source = jnp.argsort(labels + noise, stable=True)
    return jnp.zeros_like(source).at[destination].set(source)


def intervene(index, action, obs, choose, live, key):
    del choose
    motor = action[..., -2:]
    speed = jnp.linalg.norm(motor, axis=-1, keepdims=True)
    heading = motor / jnp.maximum(speed, 1e-12)
    ga, gd, dot, cross = jnp.moveaxis(obs[..., 2:], -1, 0)
    pivot_a = ga >= gd
    zeros = jnp.zeros_like(ga)
    valid = live & (speed[0,:,0] > 1e-12)
    noise = .9 * jax.random.uniform(jax.random.fold_in(key, 764), live.shape)
    order = donors((~valid).astype(int), noise)
    within_pivot = donors(jnp.where(valid, pivot_a[0], 2), noise)
    phi = jax.random.uniform(jax.random.fold_in(key, 765), ga.shape, maxval=2*jnp.pi)
    denom = jnp.maximum(ga*gd, 1e-12)
    short = jnp.stack((jnp.where(pivot_a, 1., dot/denom),
                       jnp.where(pivot_a, zeros, -cross/denom)), -1)
    long = -jnp.stack((jnp.where(pivot_a, dot/denom, 1.),
                       jnp.where(pivot_a, cross/denom, zeros)), -1)
    reference = jnp.stack((jnp.where(pivot_a, 1., -1.), zeros), -1)
    for name, changed in (
        ("swap_speed", speed[:, order]*heading),
        ("random_heading", speed*jnp.stack((jnp.cos(phi), jnp.sin(phi)), -1)),
        ("mirror_heading", motor*jnp.array([1., -1.])),
        ("mirror_if_long", motor*jnp.stack((jnp.ones_like(ga),
                                 jnp.where(pivot_a, 1., -1.)), -1)),
        ("mirror_if_short", motor*jnp.stack((jnp.ones_like(ga),
                                 jnp.where(pivot_a, -1., 1.)), -1)),
        ("dominant_cue", speed*reference),
        ("long_only", speed*jnp.where((gd>1e-8)[...,None],long,heading)),
        ("short_only", speed*jnp.where((ga>1e-8)[...,None],short,heading)),
        ("swap_heading_within_cue", speed*heading[:,within_pivot]),
        ("no_cross_heading", speed*jnp.stack((jnp.sign(motor[...,0]), zeros), -1)),
    ):
        action = action.at[..., -2:].set(jnp.where(
            (index == NAMES.index(name)) & valid[None,:,None], changed, action[..., -2:]))
    return action


def metrics(r, start):
    h = r["height"]
    frac = lambda x: float(np.mean(x >= 4.05))
    return dict(score=float(r["reward"].mean(dtype=float)), fraction_tall=frac(h),
                reach3=int(h.max()>=3.), peak=float(h.max()),
                initial_height=float(h[start-1]) if start else None,
                treatment_fraction_tall=frac(h[start:]), early_fraction_tall=frac(h[start:start+32]),
                early_height=float(h[start:start+32].mean()),
                last_height=float(h[-32:].mean()), final_cells=int(r["alive"][-1].sum()),
                height_trace=h[max(0,start-1)::8].tolist(),
                births=int(r["births"][start:].sum()), deaths=int(r["deaths"][start:].sum()))


def experiment(actor, seeds, names, start, output):
    # Including the full trajectory reproduces the archived reference checkpoint
    # on its seed-3 positive control. Dropping the outputs changes this runtime's
    # numerical trajectory, even with the identical native policy action.
    run = build(actor, True, action_intervention=intervene, intervention_names=NAMES)
    if actor=="reference":
        run(3,"native",start,256)
    rows = []
    for seed in seeds:
        native = run(seed, "native", start, 256)
        row = {"native": metrics(native, start)}
        for name in names:
            r = run(seed, name, start, 256)
            np.testing.assert_array_equal(native["pos"][:start], r["pos"][:start])
            check_first_action(native,r,start,name)
            row[name] = metrics(r, start)
        rows.append(dict(seed=seed, arms=row))
        print(actor,seed,' '.join(f'{name}={v["treatment_fraction_tall"]:.3f}'
                                  for name,v in row.items()),flush=True)
    (HERE/output).write_text(json.dumps(dict(actor=actor,start=start,rows=rows),indent=1)+'\n')


def check_first_action(native,changed,start,name):
    live=native["prev"][start]
    a=native["action"][start,live]
    b=changed["action"][start,live]
    np.testing.assert_array_equal(a[:,:-2],b[:,:-2])
    if name=="no_move":
        np.testing.assert_array_equal(b[:,-2:],0.)
        return
    s=np.linalg.norm(a[:,-2:],axis=-1)
    s2=np.linalg.norm(b[:,-2:],axis=-1)
    if name=="swap_speed":
        np.testing.assert_allclose(np.sort(s),np.sort(s2),atol=1e-6)
    else:
        np.testing.assert_allclose(s,s2,atol=1e-6)
    if name.startswith("mirror_"):
        np.testing.assert_array_equal(a[:,-2],b[:,-2])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor",choices=("reference","symbolic"))
    p.add_argument("first",type=int)
    p.add_argument("count",type=int)
    p.add_argument("output",type=Path)
    p.add_argument("--start",type=int,default=128)
    p.add_argument("--arms",choices=(*NAMES,"no_move"),nargs="+",default=NAMES)
    args = p.parse_args()
    experiment(args.actor,range(args.first,args.first+args.count),args.arms,args.start,args.output)
