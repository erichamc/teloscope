# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax.numpy as jnp

from ..agent_reward.expression import expression_target_term as agent_expression_target_term
from ..common import term_types


def expression_target_term(term, signals, types):
    selected_types = list(term_types(term, types))
    if not selected_types:
        return jnp.asarray(0.0, dtype=jnp.float32)

    outputs = agent_expression_target_term(term, signals, types)
    name_to_type = {id(signals["agent_names"][t]): t for t in selected_types}

    reward_sum = jnp.asarray(0.0, dtype=jnp.float32)
    alive_count = jnp.asarray(0.0, dtype=jnp.float32)

    for agent_names, per_agent_rewards in outputs:
        type_name = name_to_type.get(id(agent_names))
        if type_name is None:
            for candidate in selected_types:
                if agent_names == signals["agent_names"][candidate]:
                    type_name = candidate
                    break
        if type_name is None:
            raise ValueError("expression_target global reward received agents outside configured types")

        reward_sum = reward_sum + jnp.sum(jnp.asarray(per_agent_rewards, dtype=jnp.float32))
        alive_prev = signals.get("alive_prev", {}).get(type_name)
        if alive_prev is None:
            alive_prev = signals["alive"][type_name]
        alive_count = alive_count + jnp.sum(jnp.asarray(alive_prev, dtype=jnp.float32))

    safe_alive = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(alive_count > 0.0, dtype=jnp.float32)
    return (reward_sum / safe_alive) * has_alive
