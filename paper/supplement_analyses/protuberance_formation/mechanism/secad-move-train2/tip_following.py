# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Isolate the short-range directional cue in a cell immediately behind an advancing tip."""
import json

import jax.numpy as jnp
import numpy as np

from confirm import dx
from replay import HERE, build
from shape_test import branches


def motor_probe(obs, choose):
    # Removing only grad A leaves the physical grad D as the new cue basis.
    # Rotate the altered command back to the original local frame before comparison.
    ga, gd, dot, cross = jnp.moveaxis(obs[..., 2:], -1, 0)
    norm_product = jnp.maximum(ga*gd, 1e-12)
    cs = jnp.where(ga >= gd, dot/norm_product, 1.)
    sn = jnp.where(ga >= gd, cross/norm_product, 0.)
    changed = obs.at[..., 2].set(0.).at[..., 4:].set(0.)
    p, q = jnp.moveaxis(choose(changed)[..., -2:], -1, 0)
    absent = jnp.stack((p*cs-q*sn, p*sn+q*cs), axis=-1)
    return jnp.where((gd > 1e-8)[..., None], absent, 0.)


def measure(r):
    records = {"touching": [], "small_gap": []}
    for t in range(128, 160):
        b = max(branches(r,t), key=len, default=[])
        if not len(b):
            continue
        y,x = r["before"][t].T
        z = 9.75-y
        if z[b].max()<3:
            continue
        axes = r["axis_xy"][t]
        perp = np.column_stack((-axes[:,1],axes[:,0]))

        def world(local):
            return local[:,:1]*axes+local[:,1:]*perp

        baseline = world(r["action"][t,:,-2:])
        blinded = world(r["probe"][t])
        ga,gd,dot,cross = r["obs"][t,:,2:].T
        gd_safe = np.maximum(gd,1e-8)
        local_a = np.column_stack((np.where(ga>=gd,ga,dot/gd_safe),
                                   np.where(ga>=gd,0.,-cross/gd_safe)))
        grad_a = world(local_a)
        # Restrict displacements to the same surviving adult in both one-hour
        # futures. Division may change a parent's position during daughter placement.
        same = (r["alive"][t] & r["probe_live"][t] & ~r["birth"][t].astype(bool)
                & ~r["probe_birth"][t].astype(bool)
                & (r["life"][t+1] == r["life"][t])
                & (r["probe_life"][t] == r["life"][t]))
        native_step = dx(r["pos"][t],r["before"][t])[:,::-1]
        blind_step = dx(r["probe_pos"][t],r["before"][t])[:,::-1]
        for tip in b[z[b]>z[b].max()-.5]:
            if r["vel"][t,tip,0]>=0:
                continue
            toward = np.column_stack((dx(x[tip],x[b]),y[tip]-y[b]))
            dist = np.linalg.norm(toward,axis=1)
            for j in np.flatnonzero((z[b]<z[tip]) & (dist<=.75) & same[b]):
                i = b[j]
                # A separated follower must still touch someone to propel itself.
                if np.linalg.norm(r["vel"][t,i])<1e-6:
                    continue
                np.testing.assert_allclose(r["vel"][t,i,::-1],baseline[i],atol=2e-6)
                unit = toward[j]/dist[j]
                if abs(dist[j]-.5)<=1e-6:
                    continue
                key = "touching" if dist[j]<.5 else "small_gap"
                records[key].append([grad_a[i]@unit, baseline[i]@unit,
                    blinded[i]@unit, native_step[i]@unit, blind_step[i]@unit])
    groups = {}
    for key, rows in records.items():
        if not rows:
            continue
        a = np.array(rows)
        groups[key] = {}
        for k,mask in (("all",np.ones(len(a),bool)),("toward",a[:,0]>0),("away",a[:,0]<0)):
            groups[key][k] = dict(n=int(mask.sum()), sums=a[mask,1:].sum(axis=0).tolist())
    return groups


if __name__ == "__main__":
    run=build("reference",True,shape_challenge=True,fate_probe=motor_probe,probe_motion=True)
    results={}
    for seed in range(1184,1216):
        results[seed]=measure(run(seed,"native",0,256))
    (HERE/'evidence/tip-following.json').write_text(json.dumps(results,indent=1)+'\n')
