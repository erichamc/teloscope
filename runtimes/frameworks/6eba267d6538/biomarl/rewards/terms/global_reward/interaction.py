# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax.numpy as jnp

from ..agent_reward.interaction import (
    _compatible_pair_map,
    _get_term_attr,
    _paired_aggregation_type_score,
    _pairwise_exp_kernel_mean,
)
from ..common import resolve_mapping, term_types, term_weight


def global_homotypic_aggregation_term(term, signals, types):
    """Global scalar version of the homotypic aggregation objective."""
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    if len(selected_types) < 2:
        raise ValueError("global_homotypic_aggregation reward requires at least two configured types")

    same_radius_cfg = _get_term_attr(term, "same_radius")
    if same_radius_cfg is None:
        same_radius_cfg = _get_term_attr(term, "radius")
    different_radius_cfg = _get_term_attr(term, "different_radius")
    if different_radius_cfg is None:
        different_radius_cfg = same_radius_cfg
    if same_radius_cfg is None or different_radius_cfg is None:
        raise ValueError(
            "global_homotypic_aggregation reward requires radius or same_radius/different_radius"
        )

    heterotypic_weight_cfg = _get_term_attr(term, "heterotypic_weight")
    heterotypic_weight = jnp.asarray(
        1.0 if heterotypic_weight_cfg is None else heterotypic_weight_cfg,
        dtype=jnp.float32,
    )
    use_periodic = bool(_get_term_attr(term, "periodic"))
    world_size = None
    if use_periodic:
        world_size_tuple = tuple(signals.get("world_size", ()))
        first_type = selected_types[0]
        dim = signals["pos"][first_type].shape[1]
        if len(world_size_tuple) < dim:
            raise KeyError("global_homotypic_aggregation periodic reward requires world_size signal")
        world_size = jnp.asarray(world_size_tuple[:dim], dtype=jnp.float32)

    reward_sum = jnp.asarray(0.0, dtype=jnp.float32)
    alive_count = jnp.asarray(0.0, dtype=jnp.float32)
    for type_name in selected_types:
        if type_name not in signals.get("pos", {}):
            raise KeyError(
                f"global_homotypic_aggregation reward missing position signals for type '{type_name}'"
            )
        if type_name not in signals.get("alive", {}):
            raise KeyError(
                f"global_homotypic_aggregation reward missing alive signals for type '{type_name}'"
            )

        actor_pos = jnp.asarray(signals["pos"][type_name], dtype=jnp.float32)
        actor_alive = jnp.asarray(signals["alive"][type_name], dtype=jnp.bool_)
        actor_cell_radius = signals.get("cell_radius", {}).get(type_name)
        same_radius = resolve_mapping(same_radius_cfg, type_name, default=None)
        different_radius = resolve_mapping(different_radius_cfg, type_name, default=None)
        if same_radius is None or different_radius is None:
            raise ValueError(
                f"global_homotypic_aggregation reward requires radii for type '{type_name}'"
            )

        same_score = _pairwise_exp_kernel_mean(
            actor_pos,
            actor_pos,
            actor_alive,
            actor_alive,
            float(same_radius),
            world_size=world_size,
            exclude_self=True,
            actor_cell_radius=actor_cell_radius,
            source_cell_radius=actor_cell_radius,
        )
        other_pos_parts = []
        other_alive_parts = []
        other_cell_radius_parts = []
        for other_type in selected_types:
            if other_type == type_name or other_type not in signals.get("pos", {}):
                continue
            other_pos_parts.append(jnp.asarray(signals["pos"][other_type], dtype=jnp.float32))
            other_alive_parts.append(jnp.asarray(signals["alive"][other_type], dtype=jnp.bool_))
            other_cell_radius = signals.get("cell_radius", {}).get(other_type)
            if other_cell_radius is not None:
                other_cell_radius_parts.append(jnp.asarray(other_cell_radius, dtype=jnp.float32))
        if other_pos_parts:
            other_pos = jnp.concatenate(other_pos_parts, axis=0)
            other_alive = jnp.concatenate(other_alive_parts, axis=0)
            other_cell_radius = (
                jnp.concatenate(other_cell_radius_parts, axis=0)
                if len(other_cell_radius_parts) == len(other_pos_parts)
                else None
            )
            hetero_score = _pairwise_exp_kernel_mean(
                actor_pos,
                other_pos,
                actor_alive,
                other_alive,
                float(different_radius),
                world_size=world_size,
                exclude_self=False,
                actor_cell_radius=actor_cell_radius,
                source_cell_radius=other_cell_radius,
            )
        else:
            hetero_score = jnp.zeros_like(same_score)

        per_agent = same_score - heterotypic_weight * hetero_score
        alive_f = actor_alive.astype(jnp.float32)
        reward_sum = reward_sum + jnp.sum(per_agent * alive_f)
        alive_count = alive_count + jnp.sum(alive_f)

    safe_alive_count = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(alive_count > 0.0, dtype=jnp.float32)
    return weight * (reward_sum / safe_alive_count) * has_alive


def global_paired_aggregation_term(term, signals, types):
    """Global scalar version of the paired compatible/incompatible aggregation objective."""
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    if len(selected_types) < 2:
        raise ValueError("global_paired_aggregation reward requires at least two configured types")
    compatible_map = _compatible_pair_map(term, selected_types)

    use_periodic = bool(_get_term_attr(term, "periodic"))
    world_size = None
    if use_periodic:
        world_size_tuple = tuple(signals.get("world_size", ()))
        first_type = selected_types[0]
        dim = signals["pos"][first_type].shape[1]
        if len(world_size_tuple) < dim:
            raise KeyError("global_paired_aggregation periodic reward requires world_size signal")
        world_size = jnp.asarray(world_size_tuple[:dim], dtype=jnp.float32)

    heterotypic_weight_cfg = _get_term_attr(term, "heterotypic_weight")
    heterotypic_weight = jnp.asarray(
        1.0 if heterotypic_weight_cfg is None else heterotypic_weight_cfg,
        dtype=jnp.float32,
    )
    reward_sum = jnp.asarray(0.0, dtype=jnp.float32)
    alive_count = jnp.asarray(0.0, dtype=jnp.float32)
    for type_name in selected_types:
        positive_score, negative_score = _paired_aggregation_type_score(
            term,
            signals,
            selected_types,
            compatible_map,
            type_name,
            world_size,
        )
        per_agent = positive_score - heterotypic_weight * negative_score
        alive_f = jnp.asarray(signals["alive"][type_name], dtype=jnp.float32)
        reward_sum = reward_sum + jnp.sum(per_agent * alive_f)
        alive_count = alive_count + jnp.sum(alive_f)

    safe_alive_count = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(alive_count > 0.0, dtype=jnp.float32)
    return weight * (reward_sum / safe_alive_count) * has_alive
