# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Exchange of the spot markers in encounters of an old and a new spot (Spot spacing, trained policy).

    python pages/analysis/exchange_spot_spacing.py

An encounter is a pair of touching interior spots at hours 128-254, one a spot for at least eight hours and alone until
then, the other a spot for its first hour, neither touching a third spot. At the next decision the policy is evaluated
twice on the same state, as it is ("original") and with each cell shown the marker its partner sees ("swapped"). The
simulation itself is not changed. Writes exchange.csv in the task's replay folder: per encounter, partner and condition, the
probability that the spot withdraws and the spot marker it reads.
"""
import argparse
import csv
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import sim

SEEDS, SITES, REACH = range(2121, 2133), 127, .81


def encounters(spots, near):
    """(hour, old spot, new spot) of every encounter, from the fates after each hour."""
    import numpy as np
    interior = near.sum(axis=1) == 6
    touching = spots.astype(int) @ near.astype(int)
    for t in range(128, 255):
        paired = interior & (touching[t] == 1)
        old = paired & spots[t - 8:t + 1].all(axis=0) & (touching[t - 1] == 0)
        new = paired & spots[t] & ~spots[t - 1]
        for pair in zip(*np.nonzero(old[:, None] & new[None, :] & near)):
            yield t, *map(int, pair)


def run():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from biomarl.agents.policies.biopolicy import _dirichlet_alpha
    loaded = sim.load("017")
    actor = loaded.simulation.actor(loaded.env, loaded.artifact, "B")
    params = {"params": loaded.artifact.params_by_type["B"]}

    def fate(model, obs, tf, rec):
        return _dirichlet_alpha(model._actor_heads(model._actor_latent(obs, tf, rec)[0])[5])

    def by_site(pop, values):
        return jnp.zeros((SITES,), values.dtype).at[jnp.clip(pop.clone_id, 0, SITES - 1)].max(jnp.where(pop.alive, values, 0))

    def measure(env, state, nxt, obs, actions):
        pop = state.pops["B"]
        apart = pop.pos[:, None] - pop.pos[None, :]
        distance = jnp.linalg.norm(apart - 10*jnp.round(apart/10), axis=2)
        near = (distance > 0) & (distance <= REACH) & pop.alive[:, None] & pop.alive[None, :]

        def read(seen):
            alpha = actor.apply(params, seen, pop.biochem.tf, pop.biochem.rec, method=fate)
            return jnp.stack([by_site(pop, v) for v in (alpha[:, 0], alpha[:, 1], seen[:, 1])], axis=-1)

        shown = pop.biochem.surf[:, 1]
        swapped = pop.replace(biochem=pop.biochem.replace(surf=pop.biochem.surf.at[:, 1].set(near @ shown)))
        first = state.pops["A"]
        return {"original": read(obs["B"]), "swapped": read(env._observe_pack(state.replace(pops={**state.pops, "B": swapped}))["B"]),
                "spot": by_site(nxt.pops["B"], nxt.pops["B"].alive.astype(jnp.int16)),
                "site": first.clone_id, "alive": first.alive, "position": first.pos}

    simulate = loaded.simulation.make_simulation(loaded.env, loaded.artifact, SimpleNamespace(measure=measure), "native", None,
                                                 int(loaded.artifact.training_config.horizon))
    rows = []
    for seed in SEEDS:
        series = {k: np.asarray(v) for k, v in jax.device_get(simulate(seed)).items()}
        present = series["alive"][0].astype(bool)
        lattice = series["position"][0][present][np.argsort(series["site"][0][present])]
        apart = lattice[:, None] - lattice[None, :]
        distance = np.linalg.norm(apart - 10*np.round(apart/10), axis=2)
        for t, old, new in encounters(series["spot"].astype(bool), (distance > 0) & (distance <= REACH)):
            for condition in ("original", "swapped"):
                stay, leave, marker = series[condition][t + 1, [old, new]].T.astype(float)
                rows.append(dict(world=seed, hour=t + 1, old=old, new=new, condition=condition,
                                 old_exit=leave[0]/(stay[0] + leave[0]), new_exit=leave[1]/(stay[1] + leave[1]),
                                 old_spot_contact=marker[0], new_spot_contact=marker[1]))
    path = sim.REPLAYS / "017/exchange.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print("spot_spacing", len(rows)//2, "encounters", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    if parser.parse_args().worker:
        run()
    else:
        sys.exit(sim.start("017", __file__, []))
