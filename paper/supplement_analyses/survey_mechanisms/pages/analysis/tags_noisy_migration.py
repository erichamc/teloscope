# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Steering of Noisy migration on ligand tagged by the cell that released it (trained policy).

    python pages/analysis/tags_noisy_migration.py

Every molecule of B and D carries the identity of the cell that released it. The 64 tagged fields diffuse, decay and are
taken up like the untagged ones: uptake removes the same fraction of every tag in a grid cell. The movement command is then
read from an observation whose B and D levels and slopes come from the other cells' ligand alone ("others_all") or from the
cell's own ligand alone ("self_all"). Every other command reads the ordinary observation. "native" changes nothing.
Writes tags/<condition>.npz in the task's replay folder: the share of cells within two length units of the source every
hour ("near", worlds x hours) and the largest difference between the summed tags and the field ("field_error").
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import sim

SEEDS, HOURS, CELLS = range(2121, 2129), 256, 32
CONDITIONS = ("native", "others_all", "self_all")


def simulation(loaded, condition):
    import jax
    import jax.numpy as jnp
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.envs.adapter.marl_env import _world_pos_to_grid_stencil
    from biomarl.envs.core.fields import central_grad_2d, spectral_neumann_decay_2d_with_coefficients
    tools, env, artifact = loaded.simulation, loaded.env, loaded.artifact
    actor, fixed = tools.actor(env, artifact, "A"), artifact.training_config.deterministic_birth_death
    types = tuple(env.types)
    ops = tools.build_rollout_ops(env, all_types=types, sampled_types=("A",))
    dims = {t: sum(env.type_static[t].action_dims.values()) for t in types}
    ligands = jnp.array([1, 3])                                      # B and D among the four fields
    seen = jnp.array([9, 10, 11, 15, 16, 17])                        # their levels and slopes in the observation
    size = env.world_static.grid_over_size
    volume = env.world_static.voxel_measure
    (cy, cx, kernel), _ = env._field_solver_precomputed
    medium = (cy, cx, jnp.tile(kernel[ligands], (CELLS, 1, 1)))
    first = lambda tree: jax.tree_util.tree_map(lambda v: v[0], tree)

    def stencil(positions):
        return _world_pos_to_grid_stencil(positions, env.cfg.world.grid, size, boundary=env.cfg.world.boundary)

    def own_reading(tagged, positions):
        """B and D that each cell senses of its own release: level, x slope and y slope of each."""
        n, f, h, w = tagged.shape
        (iy, ix), weight = stencil(positions)
        gather = lambda grid: jax.vmap(lambda g, i, j, a: (g[:, i, j]*a[None, :]).sum(-1))(grid, iy, ix, weight)
        gy, gx = central_grad_2d(tagged.reshape(n*f, h, w), boundary="clamp", spacing=10/64)
        return jnp.stack((gather(tagged), gather(gx.reshape(n, f, h, w)), gather(gy.reshape(n, f, h, w))), axis=-1).reshape(n, 6)

    def removed_share(state, nxt, released):
        """Share of B and D that uptake takes from every grid cell this hour (at most what it holds)."""
        (iy, ix), weight = stencil(nxt.pops["A"].pos)
        h, w = state.fields.shape[1:]
        spread = lambda amount: jnp.zeros((h*w, 2), amount.dtype).at[iy*w + ix].add(
            weight[:, :, None]*amount[:, None, :]).reshape(h, w, 2)
        held = state.fields[ligands].transpose(1, 2, 0)*volume + spread(released)
        level = jnp.sum(weight[:, :, None]*held[iy, ix], axis=1)/volume
        demand = spread(nxt.endocytosis_rates["A"][:, ligands]*level*env.step_duration)
        return jnp.where(held > 0, jnp.minimum(held, jnp.maximum(0, demand))/jnp.maximum(held, 1e-20), 0)

    def step(carry, _):
        batch, key, tagged = carry
        state, keys = first(batch), jax.random.split(key, 2)
        own = own_reading(tagged, state.pops["A"].pos)

        def call(variables, obs, tf, rec, *, rng, method=None, **options):
            command = lambda o: actor.apply(variables, o, tf, rec, rng=rng, method=GenericPolicy.actor_sample, **options)
            action, extra = command(obs)
            if condition != "native":
                read = obs.at[:, seen].set(own if condition == "self_all" else obs[:, seen] - own)
                action = action.at[:, -2:].set(command(read)[0][:, -2:])
            return action, extra

        sampler = tools.build_batched_policy_sampler(call, use_policy_mutation=False, deterministic_birth_death=fixed,
                                                     actor_only_method=GenericPolicy.actor_sample)
        out = tools.execute_batched_policy_step(batch, ops=ops, types_all=types, sampled_types=("A",), action_dims=dims,
                                                samplers={"A": sampler}, params_by_type=artifact.params_by_type,
                                                keys_by_type={"A": keys[1][None]}, dtype=jnp.float32)
        nxt = first(out["next_state"])
        released = nxt.field_efflux["A"][:, ligands]
        (iy, ix), weight = stencil(nxt.pops["A"].pos)
        tagged = jax.vmap(lambda tag, q, i, j, a: tag.at[:, i, j].add(q[:, None]*a[None, :]/volume))(tagged, released, iy, ix, weight)
        tagged = tagged*(1 - removed_share(state, nxt, released).transpose(2, 0, 1))[None]
        tagged = spectral_neumann_decay_2d_with_coefficients(tagged.reshape(2*CELLS, 64, 64), medium).reshape(CELLS, 2, 64, 64)
        distance = jnp.linalg.norm(state.pops["emitter"].pos[0] - nxt.pops["A"].pos, axis=-1)
        return (out["next_state"], keys[0], tagged), ((distance <= 2).astype(float).mean(),
                                                      jnp.max(jnp.abs(tagged.sum(0) - nxt.fields[ligands])))

    def simulate(seed):
        key, reset = jax.random.split(jax.random.PRNGKey(seed))
        _, state = env.reset(reset)
        batch = jax.tree_util.tree_map(lambda v: v[None], state)
        return jax.lax.scan(step, (batch, key, jnp.zeros((CELLS, 2, 64, 64), state.fields.dtype)), jnp.arange(HOURS))[1]

    return jax.jit(simulate)


def run():
    import numpy as np
    loaded = sim.load("109")
    folder = sim.REPLAYS / "109/tags"
    folder.mkdir(parents=True, exist_ok=True)
    for condition in CONDITIONS:
        if (folder / f"{condition}.npz").is_file():
            continue
        simulate = simulation(loaded, condition)
        near, error = map(np.stack, zip(*(map(np.asarray, simulate(seed)) for seed in SEEDS)))
        sim.save(folder / f"{condition}.npz", near=near, field_error=error.max(axis=1), seeds=np.array(SEEDS))
        print("noisy_migration", condition, near[:, 128:].mean(axis=1).round(3).tolist(), f"{error.max():.2g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    if parser.parse_args().worker:
        run()
    else:
        sys.exit(sim.start("109", __file__, []))
