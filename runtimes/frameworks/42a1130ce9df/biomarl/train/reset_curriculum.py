# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Optional MAPPO training resets with scheduled, spatially sampled fate seeds.

Ordinary environment reset/replay remains unchanged. The absent/zero-probability
path returns the exact original reset, including its random key and caches.
"""
import jax
import jax.numpy as jnp
import numpy as np

from biomarl.envs.adapter.marl_env import _build_step_cache
from biomarl.utils.schedules import scheduled_scalar


def build_fate_reset(env, config):
    def ordinary(key, update):
        del update
        return env.reset(key)[1]

    if config is None:
        return ordinary
    source, target = config["source_type"], config["target_type"]
    centers = np.asarray(config["centers"], dtype=np.float32)
    radius = float(config["radius"])
    schedule = dict(config["probability_schedule"])
    if (source == target or source not in env.types or target not in env.types
            or env.world_static.dim != 2 or centers.ndim != 2 or centers.shape[1] != 2
            or not len(centers) or radius <= 0):
        raise ValueError("Invalid spatial fate reset specification")
    if env.cfg.world.boundary != "wrap":
        raise ValueError("Spatial fate reset currently requires periodic boundaries")
    if source not in env._policy_replacement_differentiation_types:
        raise ValueError("Source must support replacement differentiation")
    if target not in env.type_static[source].differentiate_child_types:
        raise ValueError("Target must be a permitted differentiation fate")
    if env.cfg.types[target].max_initial != 0:
        raise ValueError("Target type must initially be empty")
    if env.type_static[target].N < len(centers):
        raise ValueError("Insufficient target capacity")
    size = np.asarray(env.cfg.world.size[:2], dtype=np.float32)
    separation = centers[:, None, :] - centers[None, :, :]
    separation -= size * np.round(separation / size)
    distance = np.linalg.norm(separation, axis=-1)
    if np.any(distance[np.triu_indices(len(centers), 1)] <= 2 * radius):
        raise ValueError("Fate reset regions must not overlap")
    for value in (schedule.get("start", 1.0), schedule.get("end", 0.0)):
        if not 0 <= float(value) <= 1:
            raise ValueError("Reset probability endpoints must lie in [0, 1]")
    scheduled_scalar(1.0, schedule, 0, schedule_name="reset probability")
    centers_j = jnp.asarray(centers)
    size_j = jnp.asarray(size)

    def seed_fates(state, key):
        choose_key, replace_key = jax.random.split(key)
        pop = state.pops[source]
        delta = pop.pos[:, None, :] - centers_j[None, :, :]
        delta -= size_j * jnp.round(delta / size_j)
        eligible = (jnp.sum(delta ** 2, axis=-1) <= radius ** 2) & pop.alive[:, None]
        scores = jax.random.uniform(choose_key, eligible.shape)
        selected = jnp.argmax(jnp.where(eligible, scores, -1.0), axis=0)
        # Empty regions are rejected by the integration tests for the selected
        # task; never convert an arbitrary cell if another task has an empty region.
        selected_mask = jnp.any(
            (jnp.arange(pop.alive.shape[0])[:, None] == selected[None, :])
            & jnp.any(eligible, axis=0)[None, :], axis=1)
        indices = jnp.nonzero(selected_mask, size=pop.alive.shape[0],
                              fill_value=pop.alive.shape[0])[0]
        count = jnp.sum(selected_mask.astype(jnp.int32))
        child, child_free, realized, life_counter = env._realize_cross_type_births_from_indices(
            state.pops[target], state.freelist[target], pop, indices, count,
            replace_key, state.next_life_id, child_type=target,
            tf_type_init=state.tf_type_init[target], inherit_parent_position=True)
        removed = jnp.zeros_like(pop.alive).at[realized].set(True, mode="drop")
        parent, parent_free, _ = env._remove_population_slots(pop, state.freelist[source], removed)
        pops = dict(state.pops); pops[source] = parent; pops[target] = child
        freelist = dict(state.freelist); freelist[source] = parent_free; freelist[target] = child_free
        seeded = state.replace(pops=pops, freelist=freelist, next_life_id=life_counter,
            initial_alive={t: pops[t].alive for t in env.types},
            prev_alive={t: pops[t].alive for t in env.types}, cache=None)
        return seeded.replace(cache=_build_step_cache(env, seeded))

    def reset(key, update):
        state = ordinary(key, update)
        # Use a separate deterministic stream, leaving baseline environment RNG intact.
        gate_key, seed_key = jax.random.split(jax.random.fold_in(key, 1401))
        probability = scheduled_scalar(1.0, schedule, jnp.maximum(update - 1, 0),
                                       schedule_name="reset probability")
        active = jax.random.bernoulli(gate_key, probability)
        return jax.lax.cond(active, lambda s: seed_fates(s, seed_key), lambda s: s, state)

    return reset
