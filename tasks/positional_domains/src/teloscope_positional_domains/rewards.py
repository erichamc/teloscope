# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Positional-domain and transient-cue three-zone flag rewards for Positional domains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from biomarl.rewards import RewardDefinition, RewardProvider

from .persistence import (
    persistent_binary_pattern_reward,
    secreted_release_action_index,
    temporally_consistent_pattern_reward,
)


TASK_PROVIDER = "teloscope.positional-domains"
TASK_KIND = f"{TASK_PROVIDER}.positional_domains_seca_v2"
TASK_KIND_PERSISTENT = f"{TASK_PROVIDER}.positional_domains_seca_v3"
TASK_KIND_THREE_ZONE_FLAG = f"{TASK_PROVIDER}.three_zone_flag_v4"


@dataclass(frozen=True)
class PositionalDomainsParams:
    type_name: str = "Tissue"
    field_name: str = "secA"
    secretion_scale: float = 0.5
    axis: int = 1
    coordinate_min: float = 2.0
    coordinate_max: float = 6.0
    zones: int = 4
    persistence_acquisition_score: float = 0.60
    persistence_activity_threshold: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_name", str(self.type_name))
        object.__setattr__(self, "field_name", str(self.field_name))
        object.__setattr__(self, "secretion_scale", float(self.secretion_scale))
        object.__setattr__(self, "axis", int(self.axis))
        object.__setattr__(self, "coordinate_min", float(self.coordinate_min))
        object.__setattr__(self, "coordinate_max", float(self.coordinate_max))
        object.__setattr__(self, "zones", int(self.zones))
        object.__setattr__(self, "persistence_acquisition_score", float(self.persistence_acquisition_score))
        object.__setattr__(self, "persistence_activity_threshold", float(self.persistence_activity_threshold))


@dataclass(frozen=True)
class ThreeZoneFlagParams:
    """Direct one-hot A/B/C target with a simple one-step stability cost."""

    type_name: str = "Tissue"
    field_names: tuple[str, str, str] = ("secA", "secB", "secC")
    secretion_scale: float = 0.5
    axis: int = 1
    coordinate_min: float = 2.0
    coordinate_max: float = 6.0
    match_width: float = 0.10
    persistence_activity_threshold: float = 0.5
    temporal_change_cost: float = 2.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_name", str(self.type_name))
        object.__setattr__(self, "field_names", tuple(str(name) for name in self.field_names))
        object.__setattr__(self, "secretion_scale", float(self.secretion_scale))
        object.__setattr__(self, "axis", int(self.axis))
        object.__setattr__(self, "coordinate_min", float(self.coordinate_min))
        object.__setattr__(self, "coordinate_max", float(self.coordinate_max))
        object.__setattr__(self, "match_width", float(self.match_width))
        object.__setattr__(self, "persistence_activity_threshold", float(self.persistence_activity_threshold))
        object.__setattr__(self, "temporal_change_cost", float(self.temporal_change_cost))


def _components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    params = term.params
    field_index = tuple(signals["field_names"]).index(params.field_name)
    efflux = jnp.asarray(signals["field_efflux"][params.type_name], dtype=jnp.float32)[:, field_index]
    alive = jnp.asarray(signals["alive"][params.type_name], dtype=jnp.float32)
    p = jnp.clip(efflux / params.secretion_scale, 0.0, 1.0) * alive
    positions = jax.lax.stop_gradient(jnp.asarray(signals["pos"][params.type_name], dtype=jnp.float32))
    span = params.coordinate_max - params.coordinate_min
    coordinate = jnp.clip((positions[:, params.axis] - params.coordinate_min) / span, 0.0, 1.0 - 1.0e-7)
    zone_index = jnp.floor(coordinate * float(params.zones)).astype(jnp.int32)
    target = (1 - (zone_index % 2)).astype(jnp.float32)
    squared_error = jnp.square(p - target)
    local_match = jnp.exp(-squared_error / 0.10) * alive
    count = jnp.maximum(jnp.sum(alive), 1.0)
    accuracy = jnp.sum(local_match) / count
    ambiguity = jnp.sum(alive * 4.0 * p * (1.0 - p)) / count
    q_binary = jnp.exp(-2.0 * ambiguity)
    predicted_mass = jnp.sum(p) / count
    target_mass = jnp.sum(target * alive) / count
    q_balance = jnp.exp(-jnp.square(predicted_mass - target_mass) / 0.02)
    score = jnp.clip(jnp.power(jnp.maximum(accuracy, 1.0e-8), 0.80)
                     * jnp.power(jnp.maximum(q_binary, 1.0e-8), 0.10)
                     * jnp.power(jnp.maximum(q_balance, 1.0e-8), 0.10)
                     * jnp.asarray(jnp.sum(alive) > 0.0, dtype=jnp.float32), 0.0, 1.0)
    return {"activity": p, "coordinate": coordinate, "zone_index": zone_index,
            "target": target, "local_match": local_match, "accuracy": accuracy,
            "q_binary": q_binary, "q_balance": q_balance, "score": score}


def _individual_handler(term: Any, signals: Any, _types: Any):
    values = _components(term, signals)["local_match"]
    weighted = jnp.asarray(term.weight, dtype=jnp.float32) * values
    return [(signals["agent_names"][term.params.type_name], weighted)]


def _global_handler(term: Any, signals: Any, _types: Any):
    return jnp.asarray(term.weight, dtype=jnp.float32) * _components(term, signals)["score"]


def _three_zone_components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    params = term.params
    field_indices = tuple(tuple(signals["field_names"]).index(name) for name in params.field_names)
    efflux = jnp.asarray(signals["field_efflux"][params.type_name], dtype=jnp.float32)
    alive = jnp.asarray(signals["alive"][params.type_name], dtype=jnp.float32)
    activity = jnp.clip(
        efflux[:, jnp.asarray(field_indices, dtype=jnp.int32)] / params.secretion_scale,
        0.0,
        1.0,
    ) * alive[:, None]
    positions = jax.lax.stop_gradient(
        jnp.asarray(signals["pos"][params.type_name], dtype=jnp.float32)
    )
    span = params.coordinate_max - params.coordinate_min
    coordinate = jnp.clip(
        (positions[:, params.axis] - params.coordinate_min) / span,
        0.0,
        1.0 - 1.0e-7,
    )
    zone_index = jnp.floor(3.0 * coordinate).astype(jnp.int32)
    target = jax.nn.one_hot(zone_index, 3, dtype=jnp.float32)
    mean_squared_error = jnp.mean(jnp.square(activity - target), axis=-1)
    local_match = jnp.exp(-mean_squared_error / params.match_width) * alive
    count = jnp.maximum(jnp.sum(alive), 1.0)
    score = jnp.clip(
        jnp.sum(local_match) / count
        * jnp.asarray(jnp.sum(alive) > 0.0, dtype=jnp.float32),
        0.0,
        1.0,
    )
    return {
        "activity": activity,
        "coordinate": coordinate,
        "zone_index": zone_index,
        "target": target,
        "local_match": local_match,
        "score": score,
    }


def _three_zone_individual_handler(term: Any, signals: Any, _types: Any):
    values = _three_zone_components(term, signals)["local_match"]
    weighted = jnp.asarray(term.weight, dtype=jnp.float32) * values
    return [(signals["agent_names"][term.params.type_name], weighted)]


def _three_zone_global_handler(term: Any, signals: Any, _types: Any):
    return jnp.asarray(term.weight, dtype=jnp.float32) * _three_zone_components(term, signals)["score"]


def _term_value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _episode_builder(experiment: Any, _term_name: str, term: Any, term_index: int):
    # This hook updates both streams once; newer frameworks visit both scopes.
    if str(_term_value(term, "scope", "global")) != "global":
        return None
    params = _term_value(term, "params", {})
    type_name = str(_term_value(params, "type_name", "Tissue"))
    field_name = str(_term_value(params, "field_name", "secA"))
    action_index = secreted_release_action_index(experiment, type_name, field_name)
    acquisition_score = float(_term_value(params, "persistence_acquisition_score", 0.60))
    activity_threshold = float(_term_value(params, "persistence_activity_threshold", 0.5))

    terms = _term_value(_term_value(experiment, "rewards"), "terms", {})
    individual_names = sorted(
        name
        for name, candidate in terms.items()
        if str(_term_value(candidate, "scope", "individual")) == "individual"
    )
    individual_indices = tuple(
        index
        for index, name in enumerate(individual_names)
        if str(_term_value(terms[name], "kind", "")) == TASK_KIND_PERSISTENT
        and str(_term_value(_term_value(terms[name], "params", {}), "type_name", "")) == type_name
    )

    def _episode_reward(traj_by_t, traj_global, _env_state):
        cells = traj_by_t[type_name]
        raw_reward = traj_global.reward_terms[..., int(term_index)].astype(jnp.float32)
        persistent_reward, allowed = persistent_binary_pattern_reward(
            raw_reward,
            cells.actions[..., action_index],
            cells.alive,
            traj_global.done_env,
            acquisition_score=acquisition_score,
            activity_threshold=activity_threshold,
        )
        global_terms = traj_global.reward_terms.astype(jnp.float32)
        global_terms = global_terms.at[..., int(term_index)].set(persistent_reward)
        traj_global = traj_global.replace(
            rewards=traj_global.rewards.astype(jnp.float32) - raw_reward + persistent_reward,
            reward_terms=global_terms,
        )

        if individual_indices:
            type_terms = cells.reward_terms.astype(jnp.float32)
            type_rewards = cells.rewards.astype(jnp.float32)
            for individual_index in individual_indices:
                raw_individual = type_terms[..., individual_index]
                persistent_individual = raw_individual * allowed[..., None].astype(jnp.float32)
                type_rewards = type_rewards - raw_individual + persistent_individual
                type_terms = type_terms.at[..., individual_index].set(persistent_individual)
            updated_cells = cells.replace(
                rewards=type_rewards,
                reward_terms=type_terms,
            )
            traj_by_t = dict(traj_by_t)
            traj_by_t[type_name] = updated_cells
        return traj_by_t, traj_global

    return _episode_reward


def _three_zone_episode_builder(experiment: Any, _term_name: str, term: Any, term_index: int):
    # This hook updates both streams once; newer frameworks visit both scopes.
    if str(_term_value(term, "scope", "global")) != "global":
        return None
    params = _term_value(term, "params", {})
    type_name = str(_term_value(params, "type_name", "Tissue"))
    field_names = tuple(_term_value(params, "field_names", ("secA", "secB", "secC")))
    action_indices = tuple(
        secreted_release_action_index(experiment, type_name, field_name)
        for field_name in field_names
    )
    activity_threshold = float(_term_value(params, "persistence_activity_threshold", 0.5))
    temporal_change_cost = float(_term_value(params, "temporal_change_cost", 2.0))

    terms = _term_value(_term_value(experiment, "rewards"), "terms", {})
    individual_names = sorted(
        name
        for name, candidate in terms.items()
        if str(_term_value(candidate, "scope", "individual")) == "individual"
    )
    individual_indices = tuple(
        index
        for index, name in enumerate(individual_names)
        if str(_term_value(terms[name], "kind", "")) == TASK_KIND_THREE_ZONE_FLAG
        and str(_term_value(_term_value(terms[name], "params", {}), "type_name", "")) == type_name
    )

    def _episode_reward(traj_by_t, traj_global, _env_state):
        cells = traj_by_t[type_name]
        raw_reward = traj_global.reward_terms[..., int(term_index)].astype(jnp.float32)
        activity = jnp.stack(
            tuple(cells.actions[..., action_index] for action_index in action_indices),
            axis=-1,
        )
        stable_reward, _, per_agent_multiplier = temporally_consistent_pattern_reward(
            raw_reward,
            activity,
            cells.alive,
            traj_global.done_env,
            activity_threshold=activity_threshold,
            temporal_change_cost=temporal_change_cost,
        )
        global_terms = traj_global.reward_terms.astype(jnp.float32)
        global_terms = global_terms.at[..., int(term_index)].set(stable_reward)
        traj_global = traj_global.replace(
            rewards=traj_global.rewards.astype(jnp.float32) - raw_reward + stable_reward,
            reward_terms=global_terms,
        )

        if individual_indices:
            type_terms = cells.reward_terms.astype(jnp.float32)
            type_rewards = cells.rewards.astype(jnp.float32)
            for individual_index in individual_indices:
                raw_individual = type_terms[..., individual_index]
                stable_individual = raw_individual * per_agent_multiplier
                type_rewards = type_rewards - raw_individual + stable_individual
                type_terms = type_terms.at[..., individual_index].set(stable_individual)
            traj_by_t = dict(traj_by_t)
            traj_by_t[type_name] = cells.replace(
                rewards=type_rewards,
                reward_terms=type_terms,
            )
        return traj_by_t, traj_global

    return _episode_reward


def _validator(experiment: Any, instance_name: str, _term: Any, params: PositionalDomainsParams) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2:
        raise ValueError(f"{context} requires a two-dimensional world")
    if params.type_name not in experiment.types or params.field_name not in experiment.world.fields:
        raise ValueError(f"{context} references an unknown type or field")
    if params.secretion_scale <= 0.0 or params.coordinate_max <= params.coordinate_min:
        raise ValueError(f"{context} has an invalid secretion scale or coordinate interval")
    if params.axis not in (0, 1) or params.zones < 2:
        raise ValueError(f"{context} requires axis 0/1 and at least two zones")
    if not (0.0 <= params.persistence_acquisition_score <= 1.0):
        raise ValueError(f"{context}.persistence_acquisition_score must be in [0, 1]")
    if not (0.0 < params.persistence_activity_threshold < 1.0):
        raise ValueError(f"{context}.persistence_activity_threshold must be in (0, 1)")


def _three_zone_validator(
    experiment: Any,
    instance_name: str,
    _term: Any,
    params: ThreeZoneFlagParams,
) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2:
        raise ValueError(f"{context} requires a two-dimensional world")
    if params.type_name not in experiment.types:
        raise ValueError(f"{context}.type_name references an unknown type")
    if len(params.field_names) != 3 or len(set(params.field_names)) != 3:
        raise ValueError(f"{context}.field_names must contain three distinct fields")
    actions = experiment.types[params.type_name].actions
    for field_name in params.field_names:
        if field_name not in experiment.world.fields:
            raise ValueError(f"{context}.field_names references unknown field {field_name!r}")
        if field_name not in actions.secreted_release_channels:
            raise ValueError(f"{context}.field_names requires release authority for {field_name!r}")
    if params.secretion_scale <= 0.0 or params.coordinate_max <= params.coordinate_min:
        raise ValueError(f"{context} has an invalid secretion scale or coordinate interval")
    if params.axis not in (0, 1) or params.match_width <= 0.0:
        raise ValueError(f"{context} requires axis 0/1 and match_width > 0")
    if not (0.0 < params.persistence_activity_threshold < 1.0):
        raise ValueError(f"{context}.persistence_activity_threshold must be in (0, 1)")
    if params.temporal_change_cost < 0.0:
        raise ValueError(f"{context}.temporal_change_cost must be >= 0")


TASK_KIND_THREE_ZONE_CONCENTRATION = f"{TASK_PROVIDER}.three_zone_concentration_v5"


@dataclass(frozen=True)
class ThreeZoneConcentrationParams:
    """Direct one-hot A/B/C target with a simple one-step stability cost."""

    type_name: str = "Tissue"
    field_names: tuple[str, str, str] = ("secA", "secB", "secC")
    concentration_scale: float = 1.0
    axis: int = 1
    coordinate_min: float = 2.0
    coordinate_max: float = 6.0
    match_width: float = 0.10
    persistence_activity_threshold: float = 0.5
    temporal_change_cost: float = 2.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_name", str(self.type_name))
        object.__setattr__(self, "field_names", tuple(str(name) for name in self.field_names))
        object.__setattr__(self, "concentration_scale", float(self.concentration_scale))
        object.__setattr__(self, "axis", int(self.axis))
        object.__setattr__(self, "coordinate_min", float(self.coordinate_min))
        object.__setattr__(self, "coordinate_max", float(self.coordinate_max))
        object.__setattr__(self, "match_width", float(self.match_width))
        object.__setattr__(self, "persistence_activity_threshold", float(self.persistence_activity_threshold))
        object.__setattr__(self, "temporal_change_cost", float(self.temporal_change_cost))


def _concentration_components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    params = term.params
    field_indices = tuple(tuple(signals["field_names"]).index(name) for name in params.field_names)
    concentration = jnp.asarray(signals["field_values"][params.type_name], dtype=jnp.float32)
    alive = jnp.asarray(signals["alive"][params.type_name], dtype=jnp.float32)
    activity = concentration[:, jnp.asarray(field_indices, dtype=jnp.int32)] / params.concentration_scale * alive[:, None]
    positions = jax.lax.stop_gradient(
        jnp.asarray(signals["pos"][params.type_name], dtype=jnp.float32)
    )
    span = params.coordinate_max - params.coordinate_min
    coordinate = jnp.clip(
        (positions[:, params.axis] - params.coordinate_min) / span,
        0.0,
        1.0 - 1.0e-7,
    )
    zone_index = jnp.floor(3.0 * coordinate).astype(jnp.int32)
    target = jax.nn.one_hot(zone_index, 3, dtype=jnp.float32)
    mean_squared_error = jnp.mean(jnp.square(activity - target), axis=-1)
    local_match = jnp.exp(-mean_squared_error / params.match_width) * alive
    count = jnp.maximum(jnp.sum(alive), 1.0)
    score = jnp.clip(
        jnp.sum(local_match) / count
        * jnp.asarray(jnp.sum(alive) > 0.0, dtype=jnp.float32),
        0.0,
        1.0,
    )
    return {
        "activity": activity,
        "coordinate": coordinate,
        "zone_index": zone_index,
        "target": target,
        "local_match": local_match,
        "score": score,
    }


def _concentration_individual_handler(term: Any, signals: Any, _types: Any):
    values = _concentration_components(term, signals)["local_match"]
    weighted = jnp.asarray(term.weight, dtype=jnp.float32) * values
    return [(signals["agent_names"][term.params.type_name], weighted)]


def _concentration_global_handler(term: Any, signals: Any, _types: Any):
    return jnp.asarray(term.weight, dtype=jnp.float32) * _concentration_components(term, signals)["score"]


def _concentration_episode_builder(experiment: Any, _term_name: str, term: Any, term_index: int):
    # This hook updates both streams once; newer frameworks visit both scopes.
    if str(_term_value(term, "scope", "global")) != "global":
        return None
    params = _term_value(term, "params", {})
    type_name = str(_term_value(params, "type_name", "Tissue"))
    field_names = tuple(_term_value(params, "field_names", ("secA", "secB", "secC")))
    features = tuple(experiment.types[type_name].observables.features)
    observation_indices = tuple(features.index(f"field:{name}:mean") for name in field_names)
    concentration_scale = float(_term_value(params, "concentration_scale", 1.0))
    activity_threshold = float(_term_value(params, "persistence_activity_threshold", 0.5))
    temporal_change_cost = float(_term_value(params, "temporal_change_cost", 2.0))

    terms = _term_value(_term_value(experiment, "rewards"), "terms", {})
    individual_names = sorted(
        name
        for name, candidate in terms.items()
        if str(_term_value(candidate, "scope", "individual")) == "individual"
    )
    individual_indices = tuple(
        index
        for index, name in enumerate(individual_names)
        if str(_term_value(terms[name], "kind", "")) == TASK_KIND_THREE_ZONE_CONCENTRATION
        and str(_term_value(_term_value(terms[name], "params", {}), "type_name", "")) == type_name
    )

    def _episode_reward(traj_by_t, traj_global, _env_state):
        cells = traj_by_t[type_name]
        raw_reward = traj_global.reward_terms[..., int(term_index)].astype(jnp.float32)
        activity = jnp.stack(
            tuple(cells.obs[..., index] / concentration_scale for index in observation_indices),
            axis=-1,
        )
        stable_reward, _, per_agent_multiplier = temporally_consistent_pattern_reward(
            raw_reward,
            activity,
            cells.alive,
            traj_global.done_env,
            activity_threshold=activity_threshold,
            temporal_change_cost=temporal_change_cost,
        )
        global_terms = traj_global.reward_terms.astype(jnp.float32)
        global_terms = global_terms.at[..., int(term_index)].set(stable_reward)
        traj_global = traj_global.replace(
            rewards=traj_global.rewards.astype(jnp.float32) - raw_reward + stable_reward,
            reward_terms=global_terms,
        )

        if individual_indices:
            type_terms = cells.reward_terms.astype(jnp.float32)
            type_rewards = cells.rewards.astype(jnp.float32)
            for individual_index in individual_indices:
                raw_individual = type_terms[..., individual_index]
                stable_individual = raw_individual * per_agent_multiplier
                type_rewards = type_rewards - raw_individual + stable_individual
                type_terms = type_terms.at[..., individual_index].set(stable_individual)
            traj_by_t = dict(traj_by_t)
            traj_by_t[type_name] = cells.replace(
                rewards=type_rewards,
                reward_terms=type_terms,
            )
        return traj_by_t, traj_global

    return _episode_reward


def _concentration_validator(
    experiment: Any,
    instance_name: str,
    _term: Any,
    params: ThreeZoneConcentrationParams,
) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2:
        raise ValueError(f"{context} requires a two-dimensional world")
    if params.type_name not in experiment.types:
        raise ValueError(f"{context}.type_name references an unknown type")
    if len(params.field_names) != 3 or len(set(params.field_names)) != 3:
        raise ValueError(f"{context}.field_names must contain three distinct fields")
    actions = experiment.types[params.type_name].actions
    for field_name in params.field_names:
        if field_name not in experiment.world.fields:
            raise ValueError(f"{context}.field_names references unknown field {field_name!r}")
        if field_name not in actions.secreted_release_channels:
            raise ValueError(f"{context}.field_names requires release authority for {field_name!r}")
    if params.concentration_scale <= 0.0 or params.coordinate_max <= params.coordinate_min:
        raise ValueError(f"{context} has an invalid concentration scale or coordinate interval")
    if params.axis not in (0, 1) or params.match_width <= 0.0:
        raise ValueError(f"{context} requires axis 0/1 and match_width > 0")
    if not (0.0 < params.persistence_activity_threshold < 1.0):
        raise ValueError(f"{context}.persistence_activity_threshold must be in (0, 1)")
    if params.temporal_change_cost < 0.0:
        raise ValueError(f"{context}.temporal_change_cost must be >= 0")


    features = tuple(experiment.types[params.type_name].observables.features)
    for name in params.field_names:
        if f"field:{name}:mean" not in features:
            raise ValueError(f"{context} requires physical concentration observations for persistence")
    mutations = experiment.types[params.type_name].perturbations.mutations
    if mutations is not None and mutations.observations is not None:
        raise ValueError(f"{context} concentration persistence requires unmutated observations")


def reward_provider() -> RewardProvider:
    return RewardProvider(
        name=TASK_PROVIDER, api_version=1, version="0.5.0",
        config_base="pkg://teloscope_positional_domains.conf",
        definitions=(
            RewardDefinition(
                kind=TASK_KIND_THREE_ZONE_CONCENTRATION, provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"individual", "global"}),
                individual_handler=_concentration_individual_handler,
                global_handler=_concentration_global_handler,
                episode_builder=_concentration_episode_builder, minimum_horizon=2,
                validator=_concentration_validator, signal_requirements=frozenset({"field_values"}),
                parameter_type=ThreeZoneConcentrationParams, semantic_version="5",
            ),
            RewardDefinition(
                kind=TASK_KIND, provider=TASK_PROVIDER, provider_api_version=1,
                supported_scopes=frozenset({"individual", "global"}),
                individual_handler=_individual_handler, global_handler=_global_handler,
                validator=_validator, signal_requirements=frozenset(),
                parameter_type=PositionalDomainsParams, semantic_version="2",
            ),
            RewardDefinition(
                kind=TASK_KIND_PERSISTENT, provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"individual", "global"}),
                individual_handler=_individual_handler, global_handler=_global_handler,
                episode_builder=_episode_builder, minimum_horizon=2,
                validator=_validator, signal_requirements=frozenset(),
                parameter_type=PositionalDomainsParams, semantic_version="3",
            ),
            RewardDefinition(
                kind=TASK_KIND_THREE_ZONE_FLAG, provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"individual", "global"}),
                individual_handler=_three_zone_individual_handler,
                global_handler=_three_zone_global_handler,
                episode_builder=_three_zone_episode_builder, minimum_horizon=2,
                validator=_three_zone_validator, signal_requirements=frozenset(),
                parameter_type=ThreeZoneFlagParams, semantic_version="4",
            ),
        ),
    )


__all__ = [
    "PositionalDomainsParams",
    "ThreeZoneFlagParams",
    "TASK_KIND",
    "TASK_KIND_PERSISTENT",
    "TASK_KIND_THREE_ZONE_FLAG",
    "_components",
    "_three_zone_components",
    "reward_provider",
]
