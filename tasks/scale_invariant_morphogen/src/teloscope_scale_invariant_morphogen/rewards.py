# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Global central secA pattern rewards for Scale-invariant morphogen."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from biomarl.rewards import RewardDefinition, RewardProvider


TASK_PROVIDER = "teloscope.scale-invariant-morphogen"
TASK_KIND = f"{TASK_PROVIDER}.fixed_central_seca_spot_v1"
CIRCULAR_FIELD_KIND = f"{TASK_PROVIDER}.circular_central_seca_field_v1"


@dataclass(frozen=True)
class FixedCentralSpotParams:
    """Parameters for a compact binary efflux spot at the world center."""

    type_name: str = "A"
    field_name: str = "secA"
    secretion_scale: float = 0.5
    target_count: int = 7
    count_width: float = 2.0
    center_radius: float = 0.85
    center_width: float = 0.5
    binary_strength: float = 4.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_name", str(self.type_name))
        object.__setattr__(self, "field_name", str(self.field_name))
        object.__setattr__(self, "secretion_scale", float(self.secretion_scale))
        object.__setattr__(self, "target_count", int(self.target_count))
        object.__setattr__(self, "count_width", float(self.count_width))
        object.__setattr__(self, "center_radius", float(self.center_radius))
        object.__setattr__(self, "center_width", float(self.center_width))
        object.__setattr__(self, "binary_strength", float(self.binary_strength))


@dataclass(frozen=True)
class CircularCentralFieldParams:
    """Parameters for an absolute-concentration filled disk of ambient secA."""

    field_name: str = "secA"
    target_concentration: float = 1.0
    center_radius: float = 0.85
    error_strength: float = 4.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "field_name", str(self.field_name))
        object.__setattr__(
            self, "target_concentration", float(self.target_concentration)
        )
        object.__setattr__(self, "center_radius", float(self.center_radius))
        object.__setattr__(self, "error_strength", float(self.error_strength))


def _seca_activity(
    params: FixedCentralSpotParams,
    signals: Any,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    field_index = tuple(signals["field_names"]).index(params.field_name)
    efflux = jnp.asarray(
        signals["field_efflux"][params.type_name], dtype=jnp.float32
    )[:, field_index]
    alive = jnp.asarray(signals["alive"][params.type_name], dtype=jnp.float32)
    activity = jnp.clip(efflux / params.secretion_scale, 0.0, 1.0) * alive
    return activity, alive


def _components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    """Return smooth outcome components without rewarding a signaling script.

    Before seven cells exist, the attainable target is every living cell. Once
    the tissue has at least seven cells, the target remains exactly seven even
    as exogenous proliferation fills the remaining capacity.
    """

    params = term.params
    activity, alive = _seca_activity(params, signals)
    positions = jnp.asarray(signals["pos"][params.type_name], dtype=jnp.float32)
    world_size = jnp.asarray(signals["world_size"][:2], dtype=jnp.float32)
    center = 0.5 * world_size
    delta = positions[:, :2] - center[None, :]
    delta = delta - world_size * jnp.round(delta / world_size)
    distance = jnp.sqrt(jnp.sum(jnp.square(delta), axis=-1) + 1.0e-12)

    alive_count = jnp.sum(alive)
    attainable_target = jnp.minimum(
        jnp.asarray(float(params.target_count), dtype=jnp.float32), alive_count
    )
    mass = jnp.sum(activity)
    count_error = jnp.abs(mass - attainable_target)
    q_count = 1.0 / (
        1.0 + jnp.square(count_error / jnp.asarray(params.count_width, jnp.float32))
    )

    target_denom = jnp.maximum(attainable_target, 1.0)
    ambiguity = jnp.sum(activity * (1.0 - activity)) / target_denom
    q_binary = jnp.exp(-params.binary_strength * ambiguity)

    mass_denom = jnp.maximum(mass, 1.0e-6)
    outside = jnp.maximum(distance - params.center_radius, 0.0) / params.center_width
    outside_cost = jnp.sum(activity * jnp.square(outside)) / mass_denom
    q_zone = jnp.exp(-outside_cost)
    centroid = jnp.sum(activity[:, None] * delta, axis=0) / mass_denom
    centroid_cost = jnp.sum(jnp.square(centroid)) / (params.center_width**2)
    q_centroid = jnp.exp(-centroid_cost)
    q_center = jnp.sqrt(q_zone * q_centroid)

    score = jnp.clip(q_count * q_binary * q_center, 0.0, 1.0)
    return {
        "alive_count": alive_count,
        "attainable_target": attainable_target,
        "activity_mass": mass,
        "count_error": count_error,
        "ambiguity": ambiguity,
        "outside_cost": outside_cost,
        "centroid_cost": centroid_cost,
        "q_count": q_count,
        "q_binary": q_binary,
        "q_zone": q_zone,
        "q_centroid": q_centroid,
        "q_center": q_center,
        "score": score,
    }


def _global_handler(term: Any, signals: Any, _types: Any) -> jnp.ndarray:
    return jnp.asarray(term.weight, dtype=jnp.float32) * _components(term, signals)[
        "score"
    ]


def _circular_field_components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    """Score an ambient field against an absolute filled-disk target."""

    params = term.params
    field_index = tuple(signals["field_names"]).index(params.field_name)
    field = jnp.asarray(signals["fields"][field_index], dtype=jnp.float32)
    world_size = jnp.asarray(signals["world_size"][:2], dtype=jnp.float32)

    axis_0 = (jnp.arange(field.shape[0], dtype=jnp.float32) + 0.5) * (
        world_size[0] / field.shape[0]
    )
    axis_1 = (jnp.arange(field.shape[1], dtype=jnp.float32) + 0.5) * (
        world_size[1] / field.shape[1]
    )
    delta_0 = axis_0[:, None] - 0.5 * world_size[0]
    delta_1 = axis_1[None, :] - 0.5 * world_size[1]
    delta_0 = delta_0 - world_size[0] * jnp.round(delta_0 / world_size[0])
    delta_1 = delta_1 - world_size[1] * jnp.round(delta_1 / world_size[1])
    inside = jnp.square(delta_0) + jnp.square(delta_1) <= params.center_radius**2

    normalized = field / jnp.asarray(params.target_concentration, jnp.float32)
    inside_float = inside.astype(jnp.float32)
    outside_float = 1.0 - inside_float
    inside_error = jnp.sum(inside_float * jnp.square(normalized - 1.0)) / jnp.maximum(
        jnp.sum(inside_float), 1.0
    )
    outside_error = jnp.sum(outside_float * jnp.square(normalized)) / jnp.maximum(
        jnp.sum(outside_float), 1.0
    )
    balanced_error = 0.5 * (inside_error + outside_error)
    score = jnp.exp(-params.error_strength * balanced_error)
    return {
        "inside_error": inside_error,
        "outside_error": outside_error,
        "balanced_error": balanced_error,
        "score": score,
    }


def _circular_field_global_handler(
    term: Any, signals: Any, _types: Any
) -> jnp.ndarray:
    return jnp.asarray(term.weight, dtype=jnp.float32) * _circular_field_components(
        term, signals
    )["score"]


def _term_value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _validate(
    experiment: Any,
    instance_name: str,
    term: Any,
    params: FixedCentralSpotParams,
) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2:
        raise ValueError(f"{context} requires a two-dimensional world")
    if params.type_name not in experiment.types:
        raise ValueError(f"{context}.type_name references an unknown type")
    type_cfg = experiment.types[params.type_name]
    if not type_cfg.trainable:
        raise ValueError(f"{context}.type_name must be trainable")
    if params.field_name not in experiment.world.fields:
        raise ValueError(f"{context}.field_name references an unknown field")
    if params.field_name not in type_cfg.actions.secreted_release_channels:
        raise ValueError(f"{context}.field_name must have release authority")
    if params.target_count < 1 or params.target_count > type_cfg.max_agents:
        raise ValueError(
            f"{context}.target_count must be in [1, {type_cfg.max_agents}]"
        )
    for name in (
        "secretion_scale",
        "count_width",
        "center_radius",
        "center_width",
        "binary_strength",
    ):
        if getattr(params, name) <= 0.0:
            raise ValueError(f"{context}.{name} must be > 0")
    if float(_term_value(term, "weight", 1.0)) <= 0.0:
        raise ValueError(f"rewards.terms.{instance_name}.weight must be > 0")


def _validate_circular_field(
    experiment: Any,
    instance_name: str,
    term: Any,
    params: CircularCentralFieldParams,
) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2:
        raise ValueError(f"{context} requires a two-dimensional world")
    if params.field_name not in experiment.world.fields:
        raise ValueError(f"{context}.field_name references an unknown field")
    if not any(
        params.field_name in type_cfg.actions.secreted_release_channels
        for type_cfg in experiment.types.values()
    ):
        raise ValueError(f"{context}.field_name must have release authority")
    for name in ("target_concentration", "center_radius", "error_strength"):
        if getattr(params, name) <= 0.0:
            raise ValueError(f"{context}.{name} must be > 0")
    if params.center_radius > 0.5 * min(experiment.world.size[:2]):
        raise ValueError(f"{context}.center_radius must fit within the world")
    if float(_term_value(term, "weight", 1.0)) <= 0.0:
        raise ValueError(f"rewards.terms.{instance_name}.weight must be > 0")


def reward_provider() -> RewardProvider:
    return RewardProvider(
        name=TASK_PROVIDER,
        api_version=1,
        version="0.3.0",
        config_base="pkg://teloscope_scale_invariant_morphogen.conf",
        definitions=(
            RewardDefinition(
                kind=TASK_KIND,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_global_handler,
                validator=_validate,
                signal_requirements=frozenset(),
                parameter_type=FixedCentralSpotParams,
                semantic_version="1",
            ),
            RewardDefinition(
                kind=CIRCULAR_FIELD_KIND,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_circular_field_global_handler,
                validator=_validate_circular_field,
                signal_requirements=frozenset(),
                parameter_type=CircularCentralFieldParams,
                semantic_version="1",
            ),
        ),
    )


__all__ = [
    "CIRCULAR_FIELD_KIND",
    "CircularCentralFieldParams",
    "FixedCentralSpotParams",
    "TASK_KIND",
    "TASK_PROVIDER",
    "_components",
    "_circular_field_components",
    "_circular_field_global_handler",
    "_global_handler",
    "reward_provider",
]
