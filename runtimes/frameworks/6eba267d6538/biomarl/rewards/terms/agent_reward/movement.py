# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax.numpy as jnp

from ..common import term_types, term_weight


def chemotaxis_reward(grad_xy, vel_xy):
    m = min(grad_xy.shape[-1], vel_xy.shape[-1])
    return jnp.sum(grad_xy[..., :m] * vel_xy[..., :m], axis=-1)


def energy_cost(vel_xy, scale=1e-3):
    return -scale * jnp.sum(vel_xy**2, axis=-1)


def chemotaxis_term(term, signals, types):
    weight = term_weight(term)
    outputs = []
    for t in term_types(term, types):
        grad = signals["grad"][t]
        vel = signals["vel"][t]
        rewards = weight * chemotaxis_reward(grad, vel)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def energy_term(term, signals, types):
    weight = term_weight(term)
    outputs = []
    for t in term_types(term, types):
        vel = signals.get("active_vel", signals["vel"]).get(t, signals["vel"][t])
        rewards = weight * energy_cost(vel, scale=1.0)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def directional_drift_term(term, signals, types):
    """Penalize coherent type-level movement without penalizing balanced motion."""
    weight = term_weight(term)
    outputs = []
    for t in term_types(term, types):
        vel = jnp.asarray(
            signals.get("active_vel", signals["vel"]).get(t, signals["vel"][t]),
            dtype=jnp.float32,
        )
        alive = signals.get("alive_prev", {}).get(t)
        if alive is None:
            alive = signals["alive"][t]
        alive_f = jnp.asarray(alive, dtype=jnp.float32)
        alive_count = jnp.sum(alive_f)
        safe_alive_count = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
        has_alive = jnp.asarray(alive_count > 0.0, dtype=jnp.float32)
        mean_vel = jnp.sum(vel * alive_f[:, None], axis=0) / safe_alive_count
        penalty = -weight * jnp.sum(mean_vel**2) * has_alive
        rewards = penalty * alive_f
        outputs.append((signals["agent_names"][t], rewards))
    return outputs
