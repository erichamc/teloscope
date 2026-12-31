# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""SecA-efflux regular-spot reward for Spot spacing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from biomarl.rewards import (
    REWARD_SIGNAL_FIELD_VALUES,
    REWARD_SIGNAL_PREVIOUS_NEIGHBORS,
    RewardDefinition,
    RewardProvider,
)

from .persistence import (
    persistent_binary_pattern_reward,
    secreted_release_action_index,
    temporally_consistent_pattern_reward,
    temporally_penalized_pattern_reward,
)


TASK_PROVIDER = "teloscope.spot-spacing"
TASK_KIND = f"{TASK_PROVIDER}.regular_spots_seca_v2"
TASK_KIND_PERSISTENT = f"{TASK_PROVIDER}.regular_spots_seca_v3"
TASK_KIND_TEMPORAL = f"{TASK_PROVIDER}.regular_spots_seca_v4"
TASK_KIND_CHECKERBOARD_FIELD_V2 = f"{TASK_PROVIDER}.checkerboard_field_seca_v2"
TASK_KIND_CHECKERBOARD_FIELD_V3 = f"{TASK_PROVIDER}.checkerboard_field_seca_v3"
TASK_KIND_CHECKERBOARD_FIELD = f"{TASK_PROVIDER}.checkerboard_field_seca_v4"
TASK_KIND_ISOLATED_B_SPOTS = f"{TASK_PROVIDER}.isolated_b_spots_v1"


@dataclass(frozen=True)
class RegularSpotsParams:
    type_name: str = "A"
    field_name: str = "secA"
    secretion_scale: float = 0.5
    target_mass: float = 4.0
    mass_relative_width: float = 0.35
    collision_radius: float = 2.5
    coverage_radius: float = 3.0
    persistence_acquisition_score: float = 0.05
    persistence_activity_threshold: float = 0.5
    temporal_change_cost: float = 2.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_name", str(self.type_name))
        object.__setattr__(self, "field_name", str(self.field_name))
        for name in (
            "secretion_scale", "target_mass", "mass_relative_width",
            "collision_radius", "coverage_radius",
            "persistence_acquisition_score", "persistence_activity_threshold",
            "temporal_change_cost",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class CheckerboardFieldParams:
    """Dense concentration-defined independent-set skill on the contact graph."""

    type_name: str = "A"
    field_name: str = "secA"
    concentration_threshold: float = 6.7
    concentration_width: float = 1.0
    target_on_fraction: float = 1.0 / 3.0
    fraction_width: float = 0.10
    contact_padding: float = 0.27
    exclusion_strength: float = 10.0
    coverage_strength: float = 4.0
    coverage_scale: float = 0.35
    ambiguity_strength: float = 2.0
    temporal_change_cost: float = 0.25

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_name", str(self.type_name))
        object.__setattr__(self, "field_name", str(self.field_name))
        for name in (
            "concentration_threshold",
            "concentration_width",
            "target_on_fraction",
            "fraction_width",
            "contact_padding",
            "exclusion_strength",
            "coverage_strength",
            "coverage_scale",
            "ambiguity_strength",
            "temporal_change_cost",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))


@dataclass(frozen=True)
class IsolatedBSpotsParams:
    """Count B-state cells whose physical neighbors are all A-state cells."""

    type_a: str = "A"
    type_b: str = "B"
    contact_padding: float = 0.27
    temporal_change_cost: float = 0.05

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_a", str(self.type_a))
        object.__setattr__(self, "type_b", str(self.type_b))
        object.__setattr__(self, "contact_padding", float(self.contact_padding))
        object.__setattr__(
            self, "temporal_change_cost", float(self.temporal_change_cost)
        )


def _seca_activity(params: RegularSpotsParams, signals: Any) -> tuple[jnp.ndarray, jnp.ndarray]:
    field_index = tuple(signals["field_names"]).index(params.field_name)
    efflux = jnp.asarray(signals["field_efflux"][params.type_name], dtype=jnp.float32)[:, field_index]
    alive = jnp.asarray(signals["alive"][params.type_name], dtype=jnp.float32)
    return jnp.clip(efflux / params.secretion_scale, 0.0, 1.0) * alive, alive


def _components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    params = term.params
    p, alive = _seca_activity(params, signals)
    positions = jax.lax.stop_gradient(jnp.asarray(signals["pos"][params.type_name], dtype=jnp.float32))
    world_size = jnp.asarray(signals["world_size"][:2], dtype=jnp.float32)
    delta = positions[:, None, :] - positions[None, :, :]
    delta = delta - world_size * jnp.round(delta / world_size)
    distance = jnp.sqrt(jnp.sum(jnp.square(delta), axis=-1) + 1.0e-12)
    pair_mask = alive[:, None] * alive[None, :] * (1.0 - jnp.eye(p.shape[0], dtype=jnp.float32))

    mass = jnp.sum(p)
    mass_width = params.mass_relative_width * params.target_mass + 0.5
    q_mass = jnp.exp(-jnp.square((mass - params.target_mass) / mass_width))
    ambiguity = jnp.sum(p * (1.0 - p)) / (mass + 1.0)
    q_binary = jnp.exp(-4.0 * ambiguity)

    collision_kernel = jnp.exp(-jnp.power(distance / params.collision_radius, 4.0)) * pair_mask
    collision = 0.5 * jnp.sum(p[:, None] * p[None, :] * collision_kernel) / (mass + 1.0)
    q_separation = jnp.exp(-3.0 * collision)

    coverage_kernel = jnp.exp(-jnp.power(distance / params.coverage_radius, 4.0))
    local_high_mass = coverage_kernel @ p
    live_count = jnp.maximum(jnp.sum(alive), 1.0)
    q_coverage = jnp.sum(alive * (1.0 - jnp.exp(-local_high_mass / 0.25))) / live_count
    valid = jnp.asarray(jnp.sum(alive) >= 4.0, dtype=jnp.float32)
    score = jnp.clip(q_mass * q_binary * q_separation * q_coverage * valid, 0.0, 1.0)
    return {"mass": mass, "q_mass": q_mass, "q_binary": q_binary, "collision": collision,
            "q_separation": q_separation, "q_coverage": q_coverage, "score": score}


def _checkerboard_activity(
    params: CheckerboardFieldParams,
    signals: Any,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    field_index = tuple(signals["field_names"]).index(params.field_name)
    concentration = jnp.asarray(
        signals["field_values"][params.type_name], dtype=jnp.float32
    )[:, field_index]
    alive = jnp.asarray(signals["alive"][params.type_name], dtype=jnp.float32)
    threshold = jnp.asarray(params.concentration_threshold, dtype=jnp.float32)
    width = jnp.asarray(params.concentration_width, dtype=jnp.float32)
    null_activity = jax.nn.sigmoid(-threshold / width)
    raw_activity = jax.nn.sigmoid((concentration - threshold) / width)
    activity = (raw_activity - null_activity) / (0.5 - null_activity)
    activity = jnp.minimum(activity, 1.0) * alive
    return activity, alive, concentration


def _checkerboard_components_v2(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    params = term.params
    p, alive, concentration = _checkerboard_activity(params, signals)
    positions = jax.lax.stop_gradient(
        jnp.asarray(signals["pos"][params.type_name], dtype=jnp.float32)
    )
    radii = jax.lax.stop_gradient(
        jnp.asarray(signals["cell_radius"][params.type_name], dtype=jnp.float32)
    )
    world_size = jnp.asarray(signals["world_size"][:2], dtype=jnp.float32)
    delta = positions[:, None, :] - positions[None, :, :]
    delta = delta - world_size * jnp.round(delta / world_size)
    distance = jnp.sqrt(jnp.sum(jnp.square(delta), axis=-1) + 1.0e-12)
    pair_mask = alive[:, None] * alive[None, :] * (
        1.0 - jnp.eye(p.shape[0], dtype=jnp.float32)
    )
    reach = radii[:, None] + radii[None, :] + params.contact_padding
    adjacency = jax.lax.stop_gradient(
        (distance <= reach).astype(jnp.float32) * pair_mask
    )
    upper = jnp.triu(adjacency, 1)
    edge_count = jnp.sum(upper)
    live_count = jnp.maximum(jnp.sum(alive), 1.0)
    on_fraction = jnp.sum(p) / live_count
    fraction_error = jnp.square(
        (on_fraction - params.target_on_fraction) / params.fraction_width
    )
    on_on_edges = jnp.sum(upper * p[:, None] * p[None, :])
    on_on_edge_fraction = on_on_edges / jnp.maximum(edge_count, 1.0)
    high_neighbor_mass = adjacency @ p
    off_mass = (1.0 - p) * alive
    uncovered = jnp.sum(
        off_mass * jnp.exp(-high_neighbor_mass / params.coverage_scale)
    ) / jnp.maximum(jnp.sum(off_mass), 1.0)
    exclusion_penalty = params.exclusion_strength * on_on_edge_fraction
    coverage_penalty = params.coverage_strength * uncovered
    energy = fraction_error + exclusion_penalty + coverage_penalty
    null_energy = (
        jnp.square(params.target_on_fraction / params.fraction_width)
        + params.coverage_strength
    )
    score = (null_energy - energy) / null_energy
    score = score * jnp.asarray(edge_count > 0.0, dtype=jnp.float32)
    return {
        "mean_concentration": jnp.sum(concentration * alive) / live_count,
        "on_fraction": on_fraction,
        "edge_count": edge_count,
        "on_on_edges": on_on_edges,
        "on_on_edge_fraction": on_on_edge_fraction,
        "uncovered_off_fraction": uncovered,
        "fraction_error": fraction_error,
        "exclusion_penalty": exclusion_penalty,
        "coverage_penalty": coverage_penalty,
        "energy": energy,
        "null_energy": null_energy,
        "score": score,
    }


def _checkerboard_components_v3(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    """Score graph structure relative to the strongest constant-field policy."""
    params = term.params
    base = _checkerboard_components_v2(term, signals)
    p, alive, _ = _checkerboard_activity(params, signals)
    live_count = jnp.maximum(jnp.sum(alive), 1.0)
    ambiguity = jnp.sum(alive * 4.0 * p * (1.0 - p)) / live_count
    raw_skill = base["score"] - params.ambiguity_strength * ambiguity

    positions = jax.lax.stop_gradient(
        jnp.asarray(signals["pos"][params.type_name], dtype=jnp.float32)
    )
    radii = jax.lax.stop_gradient(
        jnp.asarray(signals["cell_radius"][params.type_name], dtype=jnp.float32)
    )
    world_size = jnp.asarray(signals["world_size"][:2], dtype=jnp.float32)
    delta = positions[:, None, :] - positions[None, :, :]
    delta = delta - world_size * jnp.round(delta / world_size)
    distance = jnp.sqrt(jnp.sum(jnp.square(delta), axis=-1) + 1.0e-12)
    pair_mask = alive[:, None] * alive[None, :] * (
        1.0 - jnp.eye(p.shape[0], dtype=jnp.float32)
    )
    reach = radii[:, None] + radii[None, :] + params.contact_padding
    adjacency = jax.lax.stop_gradient(
        (distance <= reach).astype(jnp.float32) * pair_mask
    )
    upper = jnp.triu(adjacency, 1)
    edge_count = jnp.sum(upper)

    constant_activity = jnp.linspace(0.0, 1.0, 257, dtype=jnp.float32)
    fraction_error = jnp.square(
        (constant_activity - params.target_on_fraction) / params.fraction_width
    )
    degree = jnp.sum(adjacency, axis=-1)
    constant_uncovered = jnp.sum(
        alive[:, None]
        * (1.0 - constant_activity[None, :])
        * jnp.exp(
            -degree[:, None]
            * constant_activity[None, :]
            / params.coverage_scale
        ),
        axis=0,
    ) / jnp.maximum(live_count * (1.0 - constant_activity), 1.0)
    constant_energy = (
        fraction_error
        + params.exclusion_strength * jnp.square(constant_activity)
        + params.coverage_strength * constant_uncovered
    )
    constant_spatial_score = (base["null_energy"] - constant_energy) / base[
        "null_energy"
    ]
    constant_ambiguity = 4.0 * constant_activity * (1.0 - constant_activity)
    constant_skill = (
        constant_spatial_score
        - params.ambiguity_strength * constant_ambiguity
    )
    constant_baseline = jnp.max(constant_skill) + jnp.asarray(1.0e-4, jnp.float32)
    score = (raw_skill - constant_baseline) * jnp.asarray(
        edge_count > 0.0, dtype=jnp.float32
    )
    return {
        **base,
        "ambiguity": ambiguity,
        "raw_skill": raw_skill,
        "constant_baseline": constant_baseline,
        "score": score,
    }


def _checkerboard_components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    """Conjoin occupancy, exclusion, coverage, and binarity qualities."""
    params = term.params
    base = _checkerboard_components_v2(term, signals)
    p, alive, _ = _checkerboard_activity(params, signals)
    live_count = jnp.maximum(jnp.sum(alive), 1.0)
    ambiguity = jnp.sum(alive * 4.0 * p * (1.0 - p)) / live_count
    binarity_penalty = params.ambiguity_strength * ambiguity

    q_occupancy = 1.0 / (1.0 + base["fraction_error"])
    q_exclusion = 1.0 / (1.0 + base["exclusion_penalty"])
    q_coverage = 1.0 / (1.0 + base["coverage_penalty"])
    q_binarity = 1.0 / (1.0 + binarity_penalty)
    conjunctive_score = q_occupancy * q_exclusion * q_coverage * q_binarity

    positions = jax.lax.stop_gradient(
        jnp.asarray(signals["pos"][params.type_name], dtype=jnp.float32)
    )
    radii = jax.lax.stop_gradient(
        jnp.asarray(signals["cell_radius"][params.type_name], dtype=jnp.float32)
    )
    world_size = jnp.asarray(signals["world_size"][:2], dtype=jnp.float32)
    delta = positions[:, None, :] - positions[None, :, :]
    delta = delta - world_size * jnp.round(delta / world_size)
    distance = jnp.sqrt(jnp.sum(jnp.square(delta), axis=-1) + 1.0e-12)
    pair_mask = alive[:, None] * alive[None, :] * (
        1.0 - jnp.eye(p.shape[0], dtype=jnp.float32)
    )
    reach = radii[:, None] + radii[None, :] + params.contact_padding
    adjacency = jax.lax.stop_gradient(
        (distance <= reach).astype(jnp.float32) * pair_mask
    )
    edge_count = jnp.sum(jnp.triu(adjacency, 1))

    constant_activity = jnp.linspace(0.0, 1.0, 257, dtype=jnp.float32)
    constant_fraction_error = jnp.square(
        (constant_activity - params.target_on_fraction) / params.fraction_width
    )
    degree = jnp.sum(adjacency, axis=-1)
    constant_uncovered = jnp.sum(
        alive[:, None]
        * (1.0 - constant_activity[None, :])
        * jnp.exp(
            -degree[:, None]
            * constant_activity[None, :]
            / params.coverage_scale
        ),
        axis=0,
    ) / jnp.maximum(live_count * (1.0 - constant_activity), 1.0)
    constant_ambiguity = 4.0 * constant_activity * (1.0 - constant_activity)
    constant_conjunctive_score = (
        1.0 / (1.0 + constant_fraction_error)
        * 1.0
        / (1.0 + params.exclusion_strength * jnp.square(constant_activity))
        * 1.0
        / (1.0 + params.coverage_strength * constant_uncovered)
        * 1.0
        / (1.0 + params.ambiguity_strength * constant_ambiguity)
    )
    constant_baseline = (
        jnp.max(constant_conjunctive_score)
        + jnp.asarray(1.0e-4, dtype=jnp.float32)
    )
    valid = jnp.asarray(edge_count > 0.0, dtype=jnp.float32)
    score = jnp.clip(conjunctive_score - constant_baseline, -1.0, 1.0) * valid
    return {
        **base,
        "ambiguity": ambiguity,
        "binarity_penalty": binarity_penalty,
        "q_occupancy": q_occupancy,
        "q_exclusion": q_exclusion,
        "q_coverage": q_coverage,
        "q_binarity": q_binarity,
        "conjunctive_score": conjunctive_score,
        "constant_conjunctive_score": constant_conjunctive_score,
        "constant_baseline": constant_baseline,
        "score": score,
    }


def _isolated_b_spot_components(
    term: Any,
    signals: Any,
) -> dict[str, jnp.ndarray]:
    """Return the total-normalized number of B cells with only A neighbors."""
    params = term.params
    type_names = (params.type_a, params.type_b)
    positions = jax.lax.stop_gradient(
        jnp.concatenate(
            [
                jnp.asarray(signals["pos"][type_name], dtype=jnp.float32)
                for type_name in type_names
            ],
            axis=0,
        )
    )
    alive_parts = [
        jnp.asarray(signals["alive"][type_name], dtype=jnp.float32)
        for type_name in type_names
    ]
    alive = jnp.concatenate(alive_parts, axis=0)
    radii = jax.lax.stop_gradient(
        jnp.concatenate(
            [
                jnp.asarray(
                    signals["cell_radius"][type_name], dtype=jnp.float32
                )
                for type_name in type_names
            ],
            axis=0,
        )
    )
    is_b = jnp.concatenate(
        [jnp.zeros_like(alive_parts[0]), jnp.ones_like(alive_parts[1])], axis=0
    ) * alive

    world_size = jnp.asarray(signals["world_size"][:2], dtype=jnp.float32)
    delta = positions[:, None, :] - positions[None, :, :]
    delta = delta - world_size * jnp.round(delta / world_size)
    distance = jnp.sqrt(jnp.sum(jnp.square(delta), axis=-1) + 1.0e-12)
    pair_mask = alive[:, None] * alive[None, :] * (
        1.0 - jnp.eye(alive.shape[0], dtype=jnp.float32)
    )
    reach = radii[:, None] + radii[None, :] + params.contact_padding
    adjacency = jax.lax.stop_gradient(
        (distance <= reach).astype(jnp.float32) * pair_mask
    )
    neighbor_count = jnp.sum(adjacency, axis=-1)
    b_neighbor_count = adjacency @ is_b
    all_neighbors_are_a = (neighbor_count > 0.0) & (b_neighbor_count < 0.5)
    isolated_b = is_b * all_neighbors_are_a.astype(jnp.float32)
    total_count = jnp.sum(alive)
    spot_count = jnp.sum(isolated_b)
    spot_fraction = spot_count / jnp.maximum(total_count, 1.0)

    previous_neighbor_idx = jnp.asarray(
        signals["neighbors_prev_idx"][params.type_b], dtype=jnp.int32
    )
    previous_neighbor_mask = jnp.asarray(
        signals["neighbors_prev_mask"][params.type_b], dtype=jnp.bool_
    )
    b_start, b_stop = signals["type_slices"][params.type_b]
    previous_b_neighbor = (
        previous_neighbor_mask
        & (previous_neighbor_idx >= int(b_start))
        & (previous_neighbor_idx < int(b_stop))
    )
    previous_all_neighbors_are_a = jnp.any(
        previous_neighbor_mask, axis=-1
    ) & ~jnp.any(previous_b_neighbor, axis=-1)
    changed_qualifying_b = (
        jnp.asarray(signals["differentiate_parent"][params.type_b], dtype=jnp.bool_)
        & previous_all_neighbors_are_a
    )
    previous_total_count = sum(
        jnp.sum(
            jnp.asarray(signals["alive_prev"][type_name], dtype=jnp.float32)
        )
        for type_name in type_names
    )
    state_change_count = jnp.sum(changed_qualifying_b.astype(jnp.float32))
    state_change_penalty = (
        jnp.asarray(params.temporal_change_cost, dtype=jnp.float32)
        * state_change_count
        / jnp.maximum(previous_total_count, 1.0)
    )
    score = spot_fraction - state_change_penalty
    return {
        "total_count": total_count,
        "b_count": jnp.sum(is_b),
        "spot_count": spot_count,
        "spot_fraction": spot_fraction,
        "state_change_count": state_change_count,
        "state_change_penalty": state_change_penalty,
        "score": score,
    }


def _global_handler(term: Any, signals: Any, _types: Any):
    return jnp.asarray(term.weight, dtype=jnp.float32) * _components(term, signals)["score"]


def _checkerboard_global_handler(term: Any, signals: Any, _types: Any):
    return jnp.asarray(term.weight, dtype=jnp.float32) * _checkerboard_components(
        term, signals
    )["score"]


def _checkerboard_v3_global_handler(term: Any, signals: Any, _types: Any):
    return jnp.asarray(term.weight, dtype=jnp.float32) * _checkerboard_components_v3(
        term, signals
    )["score"]


def _checkerboard_v2_global_handler(term: Any, signals: Any, _types: Any):
    return jnp.asarray(term.weight, dtype=jnp.float32) * _checkerboard_components_v2(
        term, signals
    )["score"]


def _isolated_b_spot_global_handler(term: Any, signals: Any, _types: Any):
    return jnp.asarray(
        term.weight, dtype=jnp.float32
    ) * _isolated_b_spot_components(term, signals)["score"]


def _term_value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _episode_builder(experiment: Any, _term_name: str, term: Any, term_index: int):
    params = _term_value(term, "params", {})
    type_name = str(_term_value(params, "type_name", "A"))
    field_name = str(_term_value(params, "field_name", "secA"))
    action_index = secreted_release_action_index(
        experiment,
        type_name,
        field_name,
    )
    acquisition_score = float(
        _term_value(params, "persistence_acquisition_score", 0.05)
    )
    activity_threshold = float(
        _term_value(params, "persistence_activity_threshold", 0.5)
    )

    def _episode_reward(traj_by_t, traj_global, _env_state):
        cells = traj_by_t[type_name]
        raw_reward = traj_global.reward_terms[..., int(term_index)].astype(jnp.float32)
        persistent_reward, _ = persistent_binary_pattern_reward(
            raw_reward,
            cells.actions[..., action_index],
            cells.alive,
            traj_global.done_env,
            acquisition_score=acquisition_score,
            activity_threshold=activity_threshold,
        )
        reward_terms = traj_global.reward_terms.astype(jnp.float32)
        reward_terms = reward_terms.at[..., int(term_index)].set(persistent_reward)
        traj_global = traj_global.replace(
            rewards=(
                traj_global.rewards.astype(jnp.float32)
                - raw_reward
                + persistent_reward
            ),
            reward_terms=reward_terms,
        )
        return traj_by_t, traj_global

    return _episode_reward


def _temporal_episode_builder(experiment: Any, _term_name: str, term: Any, term_index: int):
    params = _term_value(term, "params", {})
    type_name = str(_term_value(params, "type_name", "A"))
    field_name = str(_term_value(params, "field_name", "secA"))
    action_index = secreted_release_action_index(experiment, type_name, field_name)
    activity_threshold = float(_term_value(params, "persistence_activity_threshold", 0.5))
    temporal_change_cost = float(_term_value(params, "temporal_change_cost", 2.0))

    def _episode_reward(traj_by_t, traj_global, _env_state):
        cells = traj_by_t[type_name]
        raw_reward = traj_global.reward_terms[..., int(term_index)].astype(jnp.float32)
        stable_reward, _, _ = temporally_consistent_pattern_reward(
            raw_reward,
            cells.actions[..., action_index],
            cells.alive,
            traj_global.done_env,
            activity_threshold=activity_threshold,
            temporal_change_cost=temporal_change_cost,
        )
        reward_terms = traj_global.reward_terms.astype(jnp.float32)
        reward_terms = reward_terms.at[..., int(term_index)].set(stable_reward)
        return traj_by_t, traj_global.replace(
            rewards=traj_global.rewards.astype(jnp.float32) - raw_reward + stable_reward,
            reward_terms=reward_terms,
        )

    return _episode_reward


def _field_temporal_episode_builder(
    experiment: Any,
    _term_name: str,
    term: Any,
    term_index: int,
):
    """Penalize changes in the observed realized secA high/low pattern."""
    params = _term_value(term, "params", {})
    type_name = str(_term_value(params, "type_name", "A"))
    field_name = str(_term_value(params, "field_name", "secA"))
    feature = f"field:{field_name}:mean"
    features = tuple(experiment.types[type_name].observables.features)
    observation_index = features.index(feature)
    concentration_threshold = float(
        _term_value(params, "concentration_threshold", 6.7)
    )
    temporal_change_cost = float(
        _term_value(params, "temporal_change_cost", 0.25)
    )

    def _episode_reward(traj_by_t, traj_global, _env_state):
        cells = traj_by_t[type_name]
        raw_reward = traj_global.reward_terms[..., int(term_index)].astype(jnp.float32)
        concentration = cells.obs[..., observation_index].astype(jnp.float32)
        stable_reward, _, _ = temporally_penalized_pattern_reward(
            raw_reward,
            concentration,
            cells.alive,
            traj_global.done_env,
            activity_threshold=concentration_threshold,
            temporal_change_cost=temporal_change_cost,
        )
        reward_terms = traj_global.reward_terms.astype(jnp.float32)
        reward_terms = reward_terms.at[..., int(term_index)].set(stable_reward)
        return traj_by_t, traj_global.replace(
            rewards=traj_global.rewards.astype(jnp.float32) - raw_reward + stable_reward,
            reward_terms=reward_terms,
        )

    return _episode_reward


def _validator(experiment: Any, instance_name: str, _term: Any, params: RegularSpotsParams) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2 or experiment.world.boundary != "wrap":
        raise ValueError(f"{context} requires a two-dimensional wrapped world")
    if params.type_name not in experiment.types:
        raise ValueError(f"{context}.type_name references an unknown type")
    if params.field_name not in experiment.world.fields:
        raise ValueError(f"{context}.field_name references an unknown field")
    if params.field_name not in experiment.types[params.type_name].actions.secreted_release_channels:
        raise ValueError(f"{context}.field_name must have release authority")
    for name in ("secretion_scale", "target_mass", "mass_relative_width", "collision_radius", "coverage_radius"):
        if getattr(params, name) <= 0.0:
            raise ValueError(f"{context}.{name} must be > 0")
    if not (0.0 <= params.persistence_acquisition_score <= 1.0):
        raise ValueError(f"{context}.persistence_acquisition_score must be in [0, 1]")
    if not (0.0 < params.persistence_activity_threshold < 1.0):
        raise ValueError(f"{context}.persistence_activity_threshold must be in (0, 1)")
    if params.temporal_change_cost < 0.0:
        raise ValueError(f"{context}.temporal_change_cost must be >= 0")


def _checkerboard_validator(
    experiment: Any,
    instance_name: str,
    _term: Any,
    params: CheckerboardFieldParams,
) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2 or experiment.world.boundary != "wrap":
        raise ValueError(f"{context} requires a two-dimensional wrapped world")
    if params.type_name not in experiment.types:
        raise ValueError(f"{context}.type_name references an unknown type")
    if params.field_name not in experiment.world.fields:
        raise ValueError(f"{context}.field_name references an unknown field")
    feature = f"field:{params.field_name}:mean"
    if feature not in experiment.types[params.type_name].observables.features:
        raise ValueError(f"{context} requires observable {feature!r}")
    for name in (
        "concentration_threshold",
        "concentration_width",
        "fraction_width",
        "coverage_scale",
    ):
        if getattr(params, name) <= 0.0:
            raise ValueError(f"{context}.{name} must be > 0")
    if not 0.0 < params.target_on_fraction < 1.0:
        raise ValueError(f"{context}.target_on_fraction must be in (0, 1)")
    if (
        params.contact_padding < 0.0
        or params.exclusion_strength < 0.0
        or params.coverage_strength < 0.0
        or params.ambiguity_strength < 0.0
        or params.temporal_change_cost < 0.0
    ):
        raise ValueError(
            f"{context}.contact_padding, exclusion_strength, coverage_strength, "
            "ambiguity_strength, and temporal_change_cost must be >= 0"
        )


def _isolated_b_spot_validator(
    experiment: Any,
    instance_name: str,
    _term: Any,
    params: IsolatedBSpotsParams,
) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2 or experiment.world.boundary != "wrap":
        raise ValueError(f"{context} requires a two-dimensional wrapped world")
    if params.type_a == params.type_b:
        raise ValueError(f"{context}.type_a and type_b must be distinct")
    unknown = [
        type_name
        for type_name in (params.type_a, params.type_b)
        if type_name not in experiment.types
    ]
    if unknown:
        raise ValueError(f"{context} references unknown types: {unknown}")
    if params.contact_padding < 0.0 or params.temporal_change_cost < 0.0:
        raise ValueError(
            f"{context}.contact_padding and temporal_change_cost must be >= 0"
        )
    a_actions = experiment.types[params.type_a].actions
    b_actions = experiment.types[params.type_b].actions
    if (
        not a_actions.differentiate
        or params.type_b not in a_actions.differentiate_targets
        or not b_actions.differentiate
        or params.type_a not in b_actions.differentiate_targets
        or a_actions.stem
        or b_actions.stem
    ):
        raise ValueError(
            f"{context} requires reciprocal non-stem {params.type_a}<->{params.type_b} "
            "replacement differentiation"
        )


def reward_provider() -> RewardProvider:
    return RewardProvider(
        name=TASK_PROVIDER,
        api_version=1,
        version="0.10.0",
        config_base="pkg://teloscope_spot_spacing.conf",
        definitions=(
            RewardDefinition(
                kind=TASK_KIND, provider=TASK_PROVIDER, provider_api_version=1,
                supported_scopes=frozenset({"global"}), global_handler=_global_handler,
                validator=_validator, signal_requirements=frozenset(),
                parameter_type=RegularSpotsParams, semantic_version="2",
            ),
            RewardDefinition(
                kind=TASK_KIND_PERSISTENT, provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}), global_handler=_global_handler,
                episode_builder=_episode_builder, minimum_horizon=2,
                validator=_validator, signal_requirements=frozenset(),
                parameter_type=RegularSpotsParams, semantic_version="3",
            ),
            RewardDefinition(
                kind=TASK_KIND_TEMPORAL, provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}), global_handler=_global_handler,
                episode_builder=_temporal_episode_builder, minimum_horizon=2,
                validator=_validator, signal_requirements=frozenset(),
                parameter_type=RegularSpotsParams, semantic_version="4",
            ),
            RewardDefinition(
                kind=TASK_KIND_CHECKERBOARD_FIELD_V2,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_checkerboard_v2_global_handler,
                validator=_checkerboard_validator,
                signal_requirements=frozenset({REWARD_SIGNAL_FIELD_VALUES}),
                parameter_type=CheckerboardFieldParams,
                semantic_version="2",
            ),
            RewardDefinition(
                kind=TASK_KIND_CHECKERBOARD_FIELD_V3,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_checkerboard_v3_global_handler,
                episode_builder=_field_temporal_episode_builder,
                minimum_horizon=2,
                validator=_checkerboard_validator,
                signal_requirements=frozenset({REWARD_SIGNAL_FIELD_VALUES}),
                parameter_type=CheckerboardFieldParams,
                semantic_version="3",
            ),
            RewardDefinition(
                kind=TASK_KIND_CHECKERBOARD_FIELD,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_checkerboard_global_handler,
                episode_builder=_field_temporal_episode_builder,
                minimum_horizon=2,
                validator=_checkerboard_validator,
                signal_requirements=frozenset({REWARD_SIGNAL_FIELD_VALUES}),
                parameter_type=CheckerboardFieldParams,
                semantic_version="4",
            ),
            RewardDefinition(
                kind=TASK_KIND_ISOLATED_B_SPOTS,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_isolated_b_spot_global_handler,
                validator=_isolated_b_spot_validator,
                signal_requirements=frozenset(
                    {REWARD_SIGNAL_PREVIOUS_NEIGHBORS}
                ),
                parameter_type=IsolatedBSpotsParams,
                semantic_version="1",
            ),
        ),
    )


__all__ = [
    "CheckerboardFieldParams",
    "IsolatedBSpotsParams",
    "RegularSpotsParams",
    "TASK_KIND",
    "TASK_KIND_PERSISTENT",
    "TASK_KIND_TEMPORAL",
    "TASK_KIND_CHECKERBOARD_FIELD",
    "TASK_KIND_CHECKERBOARD_FIELD_V2",
    "TASK_KIND_CHECKERBOARD_FIELD_V3",
    "TASK_KIND_ISOLATED_B_SPOTS",
    "_checkerboard_components",
    "_checkerboard_components_v2",
    "_checkerboard_components_v3",
    "_isolated_b_spot_components",
    "_components",
    "reward_provider",
]
