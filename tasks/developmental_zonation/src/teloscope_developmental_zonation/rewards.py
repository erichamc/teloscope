# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Global developmental zonation and population penalties for Developmental zonation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from biomarl.rewards import (
    REWARD_SIGNAL_CONTACT_COUNTS,
    RewardDefinition,
    RewardProvider,
)


TASK_PROVIDER = "teloscope.developmental-zonation"
REGIONAL_FATE_ZONATION_KIND = f"{TASK_PROVIDER}.regional_fate_zonation_v1"
REGIONAL_TARGET_COUNT_KIND = f"{TASK_PROVIDER}.regional_target_count_v1"
RESIDUAL_STEM_PENALTY_KIND = f"{TASK_PROVIDER}.residual_stem_penalty_v1"
CONTACT_OVERCROWDING_PENALTY_KIND = (
    f"{TASK_PROVIDER}.contact_overcrowding_penalty_v1"
)
# Backward-compatible name used by the original task tests and callers.
TASK_KIND = REGIONAL_FATE_ZONATION_KIND


@dataclass(frozen=True)
class RegionalFateZonationParams:
    """Absolute terminal-cell density and A-fraction targets in x regions."""

    type_a: str = "A"
    type_b: str = "B"
    axis: int = 1
    coordinate_min: float = 0.0
    coordinate_max: float = 10.0
    target_totals: tuple[int, ...] = (30, 30, 30)
    target_a_fractions: tuple[float, ...] = (0.2, 0.5, 0.8)
    total_width: float = 10.0
    composition_width: float = 4.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_a", str(self.type_a))
        object.__setattr__(self, "type_b", str(self.type_b))
        object.__setattr__(self, "axis", int(self.axis))
        object.__setattr__(self, "coordinate_min", float(self.coordinate_min))
        object.__setattr__(self, "coordinate_max", float(self.coordinate_max))
        object.__setattr__(
            self, "target_totals", tuple(int(value) for value in self.target_totals)
        )
        object.__setattr__(
            self,
            "target_a_fractions",
            tuple(float(value) for value in self.target_a_fractions),
        )
        object.__setattr__(self, "total_width", float(self.total_width))
        object.__setattr__(self, "composition_width", float(self.composition_width))


@dataclass(frozen=True)
class ResidualStemPenaltyParams:
    """Bounded penalty for stem cells that remain at evaluation time."""

    stem_types: tuple[str, ...] = ("SC1", "SC2")
    count_width: float = 4.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "stem_types", tuple(str(value) for value in self.stem_types)
        )
        object.__setattr__(self, "count_width", float(self.count_width))


@dataclass(frozen=True)
class ContactOvercrowdingPenaltyParams:
    """Bounded local crowding penalty above an allowed neighbor count."""

    target_types: tuple[str, ...] = ("SC1", "SC2", "A", "B")
    max_neighbors: float = 6.0
    overflow_width: float = 2.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "target_types", tuple(str(value) for value in self.target_types)
        )
        object.__setattr__(self, "max_neighbors", float(self.max_neighbors))
        object.__setattr__(self, "overflow_width", float(self.overflow_width))


def _regional_counts(
    signals: Any,
    type_name: str,
    *,
    axis: int,
    coordinate_min: float,
    coordinate_max: float,
    region_count: int,
) -> jnp.ndarray:
    positions = jax.lax.stop_gradient(
        jnp.asarray(signals["pos"][type_name], dtype=jnp.float32)
    )
    alive = jnp.asarray(signals["alive"][type_name], dtype=jnp.float32)
    span = jnp.asarray(coordinate_max - coordinate_min, dtype=jnp.float32)
    coordinate = jnp.clip(
        (positions[:, axis] - coordinate_min) / span,
        0.0,
        1.0 - 1.0e-7,
    )
    region_index = jnp.floor(coordinate * float(region_count)).astype(jnp.int32)
    return jnp.stack(
        tuple(
            jnp.sum(alive * (region_index == index).astype(jnp.float32))
            for index in range(region_count)
        )
    )


def _components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    params = term.params
    target_totals = jnp.asarray(params.target_totals, dtype=jnp.float32)
    target_a_fractions = jnp.asarray(
        params.target_a_fractions, dtype=jnp.float32
    )
    region_count = len(params.target_totals)
    count_a = _regional_counts(
        signals,
        params.type_a,
        axis=params.axis,
        coordinate_min=params.coordinate_min,
        coordinate_max=params.coordinate_max,
        region_count=region_count,
    )
    count_b = _regional_counts(
        signals,
        params.type_b,
        axis=params.axis,
        coordinate_min=params.coordinate_min,
        coordinate_max=params.coordinate_max,
        region_count=region_count,
    )
    totals = count_a + count_b
    total_error = jnp.abs(totals - target_totals)
    composition_error = jnp.abs(count_a - target_a_fractions * totals)
    total_width = jnp.asarray(params.total_width, dtype=jnp.float32)
    composition_width = jnp.asarray(params.composition_width, dtype=jnp.float32)
    q_total = 1.0 / (1.0 + jnp.square(total_error / total_width))
    q_composition = 1.0 / (
        1.0 + jnp.square(composition_error / composition_width)
    )
    region_scores = q_total * q_composition
    score = jnp.clip(jnp.mean(region_scores), 0.0, 1.0)
    return {
        "count_a": count_a,
        "count_b": count_b,
        "totals": totals,
        "total_error": total_error,
        "composition_error": composition_error,
        "q_total": q_total,
        "q_composition": q_composition,
        "region_scores": region_scores,
        "score": score,
    }


def _global_handler(term: Any, signals: Any, _types: Any) -> jnp.ndarray:
    weight = jnp.asarray(term.weight, dtype=jnp.float32)
    return weight * _components(term, signals)["score"]



def _target_count_score(term: Any, components: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Clipped absolute regional A/B target error; no empty-tissue baseline."""
    totals = jnp.asarray(term.params.target_totals, dtype=jnp.float32)
    target_a = totals * jnp.asarray(term.params.target_a_fractions, dtype=jnp.float32)
    target_b = totals - target_a
    error = jnp.sum(
        jnp.abs(components["count_a"] - target_a)
        + jnp.abs(components["count_b"] - target_b)
    )
    return jnp.clip(1.0 - error / jnp.sum(totals), 0.0, 1.0)


def _target_count_handler(term: Any, signals: Any, _types: Any) -> jnp.ndarray:
    return jnp.asarray(term.weight, dtype=jnp.float32) * _target_count_score(
        term, _components(term, signals)
    )


def _final_state_diagnostics_builder(experiment: Any, _name: str, term: Any, _index: int):
    """Measure the final state of a complete reset-started rollout, unweighted.

    The returned buffers preserve every optimization reward. Scalars have shape
    [env]; invalid/reset-interrupted rollouts report NaN plus an explicit flag.
    No trajectory observations, actions, or critic-feature layout is assumed.
    """
    type_names = tuple(experiment.types)
    region_count = len(term.params.target_totals)

    def measure_one(state):
        signals = {
            "pos": {name: state.pops[name].pos for name in type_names},
            "alive": {name: state.pops[name].alive for name in type_names},
        }
        components = _components(term, signals)
        diagnostics = {
            "final_original_zonation": components["score"],
            "final_target_count_score": _target_count_score(term, components),
        }
        for region in range(region_count):
            diagnostics[f"final_A_count_region_{region}"] = components["count_a"][region]
            diagnostics[f"final_B_count_region_{region}"] = components["count_b"][region]
        for name in type_names:
            diagnostics[f"final_{name}_alive_count"] = jnp.sum(
                jnp.asarray(state.pops[name].alive, dtype=jnp.float32)
            )
        return diagnostics

    def episode_diagnostics(traj_by_t, traj_global, env_state):
        horizon = traj_global.rewards.shape[0]
        # The last transition is the normal fixed-horizon terminal boundary.
        # Only earlier boundaries indicate an interrupted/reset rollout.
        valid = (env_state.step_idx == horizon) & ~jnp.any(traj_global.done_env[:-1], axis=0)
        measured = jax.vmap(measure_one)(env_state)
        measured = {
            key: jnp.where(valid, value, jnp.nan) for key, value in measured.items()
        }
        return traj_by_t, traj_global.replace(episode_diagnostics={
            **traj_global.episode_diagnostics,
            **measured,
            "final_developmental_state_valid": valid.astype(jnp.float32),
            "final_state_step_idx": env_state.step_idx.astype(jnp.float32),
        })

    return episode_diagnostics


def _residual_stem_components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    params = term.params
    residual_count = jnp.sum(
        jnp.stack(
            tuple(
                jnp.sum(jnp.asarray(signals["alive"][name], dtype=jnp.float32))
                for name in params.stem_types
            )
        )
    )
    count_width = jnp.asarray(params.count_width, dtype=jnp.float32)
    penalty_fraction = residual_count / (residual_count + count_width)
    return {
        "residual_count": residual_count,
        "penalty_fraction": penalty_fraction,
    }


def _residual_stem_handler(term: Any, signals: Any, _types: Any) -> jnp.ndarray:
    weight = jnp.asarray(term.weight, dtype=jnp.float32)
    return -weight * _residual_stem_components(term, signals)["penalty_fraction"]


def _contact_overcrowding_components(
    term: Any, signals: Any
) -> dict[str, jnp.ndarray]:
    params = term.params
    max_neighbors = jnp.asarray(params.max_neighbors, dtype=jnp.float32)
    overflow_width = jnp.asarray(params.overflow_width, dtype=jnp.float32)
    per_type_max_counts = []
    per_type_max_penalties = []
    for name in params.target_types:
        alive = jnp.asarray(signals["alive"][name], dtype=jnp.bool_)
        contact_count = jnp.asarray(
            signals["contact_count"][name], dtype=jnp.float32
        )
        excess = jax.nn.relu(contact_count - max_neighbors)
        excess_squared = jnp.square(excess)
        local_penalty = excess_squared / (
            excess_squared + jnp.square(overflow_width)
        )
        per_type_max_counts.append(
            jnp.max(jnp.where(alive, contact_count, jnp.zeros_like(contact_count)))
        )
        per_type_max_penalties.append(
            jnp.max(jnp.where(alive, local_penalty, jnp.zeros_like(local_penalty)))
        )
    return {
        "maximum_contact_count": jnp.max(jnp.stack(tuple(per_type_max_counts))),
        "penalty_fraction": jnp.max(jnp.stack(tuple(per_type_max_penalties))),
    }


def _contact_overcrowding_handler(
    term: Any, signals: Any, _types: Any
) -> jnp.ndarray:
    weight = jnp.asarray(term.weight, dtype=jnp.float32)
    return -weight * _contact_overcrowding_components(term, signals)[
        "penalty_fraction"
    ]


def _term_value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _validate(
    experiment: Any,
    instance_name: str,
    term: Any,
    params: RegionalFateZonationParams,
) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2:
        raise ValueError(f"{context} requires a two-dimensional world")
    if params.type_a == params.type_b:
        raise ValueError(f"{context}.type_a and type_b must be distinct")
    for field_name, type_name in (("type_a", params.type_a), ("type_b", params.type_b)):
        if type_name not in experiment.types:
            raise ValueError(f"{context}.{field_name} references an unknown type")
    if params.axis not in (0, 1):
        raise ValueError(f"{context}.axis must be 0 or 1")
    if params.coordinate_max <= params.coordinate_min:
        raise ValueError(f"{context} requires coordinate_max > coordinate_min")
    if not params.target_totals or len(params.target_totals) != len(
        params.target_a_fractions
    ):
        raise ValueError(f"{context} target arrays must have equal nonzero length")
    if any(total <= 0 for total in params.target_totals):
        raise ValueError(f"{context}.target_totals values must be positive")
    if any(not 0.0 <= fraction <= 1.0 for fraction in params.target_a_fractions):
        raise ValueError(f"{context}.target_a_fractions values must be in [0, 1]")
    target_a = sum(
        total * fraction
        for total, fraction in zip(params.target_totals, params.target_a_fractions)
    )
    target_b = sum(params.target_totals) - target_a
    if target_a > experiment.types[params.type_a].max_agents:
        raise ValueError(f"{context} A targets exceed {params.type_a} capacity")
    if target_b > experiment.types[params.type_b].max_agents:
        raise ValueError(f"{context} B targets exceed {params.type_b} capacity")
    if params.total_width <= 0.0 or params.composition_width <= 0.0:
        raise ValueError(f"{context} reward widths must be positive")
    if float(_term_value(term, "weight", 1.0)) <= 0.0:
        raise ValueError(f"rewards.terms.{instance_name}.weight must be > 0")


def _validate_type_selection(
    experiment: Any,
    instance_name: str,
    term: Any,
    configured_types: tuple[str, ...],
    field_name: str,
) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if not configured_types:
        raise ValueError(f"{context}.{field_name} must be nonempty")
    if len(set(configured_types)) != len(configured_types):
        raise ValueError(f"{context}.{field_name} must not contain duplicates")
    unknown = sorted(set(configured_types) - set(experiment.types))
    if unknown:
        raise ValueError(f"{context}.{field_name} references unknown types: {unknown}")
    term_types = tuple(str(value) for value in _term_value(term, "types", ()))
    if set(term_types) != set(configured_types):
        raise ValueError(
            f"rewards.terms.{instance_name}.types must match "
            f"params.{field_name}"
        )
    if float(_term_value(term, "weight", 1.0)) <= 0.0:
        raise ValueError(f"rewards.terms.{instance_name}.weight must be > 0")


def _validate_residual_stem_penalty(
    experiment: Any,
    instance_name: str,
    term: Any,
    params: ResidualStemPenaltyParams,
) -> None:
    _validate_type_selection(
        experiment, instance_name, term, params.stem_types, "stem_types"
    )
    if params.count_width <= 0.0:
        raise ValueError(
            f"rewards.terms.{instance_name}.params.count_width must be > 0"
        )


def _validate_contact_overcrowding_penalty(
    experiment: Any,
    instance_name: str,
    term: Any,
    params: ContactOvercrowdingPenaltyParams,
) -> None:
    _validate_type_selection(
        experiment, instance_name, term, params.target_types, "target_types"
    )
    if params.max_neighbors < 0.0:
        raise ValueError(
            f"rewards.terms.{instance_name}.params.max_neighbors must be >= 0"
        )
    if params.overflow_width <= 0.0:
        raise ValueError(
            f"rewards.terms.{instance_name}.params.overflow_width must be > 0"
        )


def reward_provider() -> RewardProvider:
    return RewardProvider(
        name=TASK_PROVIDER,
        api_version=1,
        version="0.3.0",
        config_base="pkg://teloscope_developmental_zonation.conf",
        definitions=(
            RewardDefinition(
                kind=REGIONAL_FATE_ZONATION_KIND,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_global_handler,
                episode_builder=_final_state_diagnostics_builder,
                validator=_validate,
                signal_requirements=frozenset(),
                parameter_type=RegionalFateZonationParams,
                semantic_version="1",
            ),
            RewardDefinition(
                kind=REGIONAL_TARGET_COUNT_KIND,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_target_count_handler,
                episode_builder=_final_state_diagnostics_builder,
                validator=_validate,
                signal_requirements=frozenset(),
                parameter_type=RegionalFateZonationParams,
                semantic_version="1",
            ),
            RewardDefinition(
                kind=RESIDUAL_STEM_PENALTY_KIND,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_residual_stem_handler,
                validator=_validate_residual_stem_penalty,
                signal_requirements=frozenset(),
                parameter_type=ResidualStemPenaltyParams,
                semantic_version="1",
            ),
            RewardDefinition(
                kind=CONTACT_OVERCROWDING_PENALTY_KIND,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_contact_overcrowding_handler,
                validator=_validate_contact_overcrowding_penalty,
                signal_requirements=frozenset({REWARD_SIGNAL_CONTACT_COUNTS}),
                parameter_type=ContactOvercrowdingPenaltyParams,
                semantic_version="1",
            ),
        ),
    )


__all__ = [
    "CONTACT_OVERCROWDING_PENALTY_KIND",
    "ContactOvercrowdingPenaltyParams",
    "REGIONAL_FATE_ZONATION_KIND",
    "REGIONAL_TARGET_COUNT_KIND",
    "RESIDUAL_STEM_PENALTY_KIND",
    "RegionalFateZonationParams",
    "ResidualStemPenaltyParams",
    "TASK_KIND",
    "TASK_PROVIDER",
    "_components",
    "_target_count_handler",
    "_target_count_score",
    "_final_state_diagnostics_builder",
    "_contact_overcrowding_components",
    "_contact_overcrowding_handler",
    "_global_handler",
    "_residual_stem_components",
    "_residual_stem_handler",
    "reward_provider",
]
