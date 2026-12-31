# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Small untrained controls and runtime diagnostics; never used by the actor."""
import jax
import jax.numpy as jnp

from biomarl.agents.policies.packer import pack_actions


def actions(env, state, mode="static", *, uptake=0.0, signaling=0.0):
    """Supply known controls. Oracle sees target position only for calibration."""
    ts = env.type_static["A"]
    parts = {name: jnp.full((ts.N, width), signaling, dtype=jnp.float32)
             for name, width in ts.action_dims.items() if width}
    parts["field_endocytosis"] = jnp.full((ts.N, 4), uptake, dtype=jnp.float32)
    delta = state.pops["emitter"].pos[0] - state.pops["A"].pos
    if mode == "oracle":
        vel = delta / jnp.maximum(jnp.linalg.norm(delta, axis=-1, keepdims=True), 1e-8)
    elif mode == "gradient":
        obs = env._observe_pack(state)["A"]
        features = env.cfg.types["A"].observables.features
        # Runtime coordinates are [y, x].
        vel = obs[:, [features.index("grad:secA:y"), features.index("grad:secA:x")]]
        vel = vel / jnp.maximum(jnp.linalg.norm(vel, axis=-1, keepdims=True), 1e-8)
    elif mode == "random":
        vel = jax.random.uniform(jax.random.fold_in(state.rng_key, 109), (ts.N, 2), minval=-1., maxval=1.)
    elif mode == "static":
        vel = jnp.zeros((ts.N, 2))
    else:
        raise ValueError(f"Unknown control: {mode}")
    parts["vel"] = vel * env.cfg.types["A"].physics.vmax
    return {"A": pack_actions(parts, ts.action_dims)}


def metrics(env, state):
    pos = state.pops["A"].pos
    delta = state.pops["emitter"].pos[0] - pos
    distance = jnp.linalg.norm(delta, axis=-1)
    pair_distance = jnp.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
    reach = 2 * env.cfg.types["A"].physics.cell_radius + env.cfg.biophysics.adhesion_pad
    neighbors = (pair_distance < reach) & ~jnp.eye(pos.shape[0], dtype=bool)
    obs = env._observe_pack(state)["A"]
    features = env.cfg.types["A"].observables.features
    gradient = obs[:, [features.index("grad:secA:y"), features.index("grad:secA:x")]]
    norm = jnp.linalg.norm(gradient, axis=-1)
    cosine = jnp.sum(gradient * delta, axis=-1) / jnp.maximum(norm * distance, 1e-8)
    return {
        "mean_distance": jnp.mean(distance),
        "arrival_fraction_r2": jnp.mean(distance <= 2.),
        "radius_of_gyration": jnp.sqrt(jnp.mean(jnp.sum((pos - jnp.mean(pos, axis=0)) ** 2, axis=-1))),
        "mean_contact_neighbors": jnp.mean(jnp.sum(neighbors, axis=-1)),
        "global_reward": env._compute_global_reward(state),
        "secA_at_cells_mean": jnp.mean(obs[:, features.index("field:secA:mean")]),
        "gradient_cosine_mean": jnp.mean(cosine),
        "gradient_toward_fraction": jnp.mean((cosine > 0) & (norm > 1e-8)),
        "secA_grid_mean": jnp.mean(state.fields[0]),
        "secA_grid_max": jnp.max(state.fields[0]),
        "alive_A": jnp.sum(state.pops["A"].alive),
        "alive_emitter": jnp.sum(state.pops["emitter"].alive),
    }


def rollout(env, state, *, steps=256, mode="static"):
    def body(current, _):
        nxt = env.step_core_trusted(current, actions(env, current, mode))
        return nxt, metrics(env, nxt)
    return jax.lax.scan(body, state, None, length=steps)
