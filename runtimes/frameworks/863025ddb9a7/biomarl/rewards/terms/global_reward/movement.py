# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax.numpy as jnp

from ..agent_reward.movement import energy_cost
from ..common import term_types, term_weight


def energy_term(term, signals, types):
    weight = term_weight(term)
    reward_sum = jnp.asarray(0.0, dtype=jnp.float32)
    alive_count = jnp.asarray(0.0, dtype=jnp.float32)

    for t in term_types(term, types):
        vel = jnp.asarray(signals.get("active_vel", signals["vel"]).get(t, signals["vel"][t]), dtype=jnp.float32)
        alive = signals.get("alive_prev", {}).get(t)
        if alive is None:
            alive = signals["alive"][t]
        alive_f = jnp.asarray(alive, dtype=jnp.float32)
        per_agent = energy_cost(vel, scale=1.0)
        reward_sum = reward_sum + jnp.sum(per_agent * alive_f)
        alive_count = alive_count + jnp.sum(alive_f)

    safe_alive_count = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(alive_count > 0.0, dtype=jnp.float32)
    return weight * (reward_sum / safe_alive_count) * has_alive
