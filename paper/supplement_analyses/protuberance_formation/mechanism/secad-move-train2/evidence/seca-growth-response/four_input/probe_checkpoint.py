# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Read the death probability of the trained policy for the cells of established buds.

Writes confirmation.npz: every attached cell above the sheet during the first 24 hours of the established
buds among seeds 58200-58247, whether other cells depend on it for their contact path to the base, and its
death probability with each of its four signal readings unaltered and rescaled. Figure 3G, H read it.

    uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/evidence/seca-growth-response/four_input/probe_checkpoint.py
"""

import argparse
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from feedback_neck import geometry
import replay

SCALES = (.5, .65, .75, .85, .9, 1., 1.1, 1.25)
EXTRA = tuple((axis, factor) for axis in ("A", "D", "gD") for factor in (.8, 1.2))
CONDITIONS = [("gA", s) for s in SCALES] + list(EXTRA)


def rooted_links(pos, alive):
    """For each cell, how many others lose their contact path to the base if it is removed, and whether it has one.

    A low-link traversal from a virtual basal root. The removed cell is not counted.
    """
    ids = np.flatnonzero(alive)
    near, base, _ = geometry(pos[ids])
    n = len(ids)
    adj = np.zeros((n+1, n+1), dtype=bool)
    adj[:n, :n] = near
    np.fill_diagonal(adj, False)
    adj[n, :n] = adj[:n, n] = base
    neighbors = [np.flatnonzero(row).tolist() for row in adj]
    order = np.full(n+1, -1)
    low = np.zeros(n+1, int)
    lost = np.zeros(n+1, int)
    clock = 0

    def visit(i, parent):
        nonlocal clock
        order[i] = low[i] = clock
        clock += 1
        size = 1
        for j in neighbors[i]:
            if j == parent:
                continue
            if order[j] < 0:
                subtree = visit(j, i)
                size += subtree
                low[i] = min(low[i], low[j])
                if low[j] >= order[i]:
                    lost[i] += subtree
            else:
                low[i] = min(low[i], order[j])
        return size

    visit(n, -1)
    severed = np.zeros(len(alive), np.int32)
    attached = np.zeros(len(alive), bool)
    severed[ids], attached[ids] = lost[:n], order[:n] >= 0
    return severed, attached


def establishment(trace):
    crossing = np.flatnonzero(trace["height"] >= 4.05)
    return int(crossing[0]+1) if len(crossing) else 256


def check_deletions(pos, live, selected, lost):
    """Remove each selected cell and count surviving cells disconnected from basal contact."""
    slots = np.flatnonzero(live)
    adjacency, anchors, _ = geometry(pos[slots])

    def attached(graph, roots):
        _, groups = connected_components(graph, directed=False)
        return np.isin(groups, groups[roots])

    original = attached(adjacency, anchors)
    for i in np.flatnonzero(selected[slots]):
        cut = adjacency.copy()
        cut[i, :] = cut[:, i] = False
        remaining_anchors = anchors.copy()
        remaining_anchors[i] = False
        missing = original & ~attached(cut, remaining_anchors)
        missing[i] = False
        assert missing.sum() == lost[slots[i]]


def death_logit():
    """The log odds of death that the trained policy gives to each observation of a type A cell."""
    saved, env = replay.load_policy()
    module = replay._policy_ctor_from_metadata(saved)(env, "A")
    params = {"params": saved.params_by_type["A"]}

    def apply(self, obs):
        tf = jnp.broadcast_to(jnp.array([1., 0.]), (len(obs), 2))
        latent, _ = self._actor_latent(obs, tf, jnp.zeros((len(obs), 0)))
        return self._actor_heads(latent)[4][:, 1]

    return lambda obs: module.apply(params, obs, method=apply)


def cells():
    run = replay.build("reference", True)
    features, labels, ids = [], [], []
    for seed in range(58200, 58248):
        trace = run(seed, "native", 0, 256)
        start = establishment(trace)
        if start + 24 > 256:
            continue
        for t in range(start, start + 24):
            pos, live = trace["before"][t], trace["prev"][t]
            lost, attached = rooted_links(pos, live)
            chosen = attached & (((9.75-pos[:,0]) % 10) > 1.5)
            if t == start:
                check_deletions(pos, live, chosen, lost)
            slots = np.flatnonzero(chosen)
            features.append(trace["obs"][t, slots])
            labels.append(lost[slots] > 0)
            ids.append(np.column_stack([np.full(len(slots),seed),np.full(len(slots),t),slots]))
    return tuple(map(np.concatenate, (features, labels, ids)))


def main(out):
    obs, link, ids = cells()
    head = jax.jit(death_logit())
    def risk(x):
        return expit(np.asarray(head(x)).astype(float))
    all_p = []
    columns = dict(A=[0], D=[1], gA=[2,4,5], gD=[3,4,5])
    for axis, factor in CONDITIONS:
        x = obs.copy()
        x[:,columns[axis]] *= factor
        np.testing.assert_allclose(np.hypot(x[:,4],x[:,5]), x[:,2]*x[:,3], atol=3e-6,rtol=1e-6)
        all_p.append(risk(x))
    # Four identical scalar inputs at two different relative angles.
    aligned = obs.copy()
    product = obs[:,2]*obs[:,3]
    aligned[:,4],aligned[:,5] = product,0
    perpendicular = aligned.copy()
    perpendicular[:,4],perpendicular[:,5] = 0,product
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"confirmation.npz", obs=obs, ids=ids, link=link,
                        probes=np.asarray(all_p,dtype=np.float32), aligned=risk(aligned),
                        perpendicular=risk(perpendicular), axes=[c[0] for c in CONDITIONS],
                        scales=[c[1] for c in CONDITIONS])
    print(len(obs), "cell-hours in", len(np.unique(ids[:,0])), "buds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written file")
    main(parser.parse_args().out)
