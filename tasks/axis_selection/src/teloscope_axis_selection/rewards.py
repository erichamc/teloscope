# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Rotation-invariant secA polarity reward for Axis selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from biomarl.rewards import (
    REWARD_SIGNAL_FIELD_VALUES,
    RewardDefinition,
    RewardProvider,
)


TASK_PROVIDER = "teloscope.axis-selection"
TASK_KIND = f"{TASK_PROVIDER}.seca_polarity_score"


@dataclass(frozen=True)
class SecAPolarityParams:
    type_name: str = "A"
    field_name: str = "secA"
    ridge: float = 0.04
    axis_epsilon: float = 1.0e-4
    profile_steepness: float = 1.25
    pole_start: float = 0.70
    pole_width: float = 0.18
    contrast_scale: float = 0.20
    purity_floor: float = 0.02

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_name", str(self.type_name))
        object.__setattr__(self, "field_name", str(self.field_name))
        for name in (
            "ridge",
            "axis_epsilon",
            "profile_steepness",
            "pole_start",
            "pole_width",
            "contrast_scale",
            "purity_floor",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))


def _sigmoid(value: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * (jnp.tanh(0.5 * value) + 1.0)


def _minimum_image(delta: jnp.ndarray, world_size: jnp.ndarray) -> jnp.ndarray:
    return delta - world_size * jnp.round(delta / world_size)


def _circular_centroid(
    positions: jnp.ndarray,
    alive: jnp.ndarray,
    world_size: jnp.ndarray,
) -> jnp.ndarray:
    tau = jnp.asarray(2.0 * jnp.pi, dtype=jnp.float32)
    count = jnp.maximum(jnp.sum(alive), jnp.asarray(1.0, dtype=jnp.float32))
    angles = tau * positions / world_size
    sin_mean = jnp.sum(jnp.sin(angles) * alive[:, None], axis=0) / count
    cos_mean = jnp.sum(jnp.cos(angles) * alive[:, None], axis=0) / count
    center_angle = jnp.mod(jnp.arctan2(sin_mean, cos_mean), tau)
    return center_angle * world_size / tau


def _components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    """Compute the instantaneous, unoriented secA dipole score.

    The episode objective is the sum of this bounded score after burn-in.
    Sustained reward therefore requires maintaining a strong axis; the field's
    own diffusion/decay dynamics make rapid axis changes leave a low-purity
    residual rather than supplying a privileged reference direction.
    """

    params = term.params
    type_name = params.type_name
    field_index = tuple(signals["field_names"]).index(params.field_name)
    positions = jnp.asarray(signals["pos"][type_name], dtype=jnp.float32)
    alive = jnp.asarray(signals["alive"][type_name], dtype=jnp.float32)
    values = jnp.asarray(signals["field_values"][type_name], dtype=jnp.float32)[
        :, field_index
    ]
    world_size = jnp.asarray(signals["world_size"][:2], dtype=jnp.float32)

    count = jnp.maximum(jnp.sum(alive), jnp.asarray(1.0, dtype=jnp.float32))
    center = _circular_centroid(positions, alive, world_size)
    centered = _minimum_image(positions - center, world_size)
    mean_value = jnp.sum(alive * values) / count
    centered_value = alive * (values - mean_value)

    covariance = jnp.einsum("ni,nj,n->ij", centered, centered, alive) / count
    covariance = covariance + params.ridge * jnp.eye(2, dtype=jnp.float32)
    first_moment = jnp.sum(centered_value[:, None] * centered, axis=0) / count
    fitted_axis = jnp.linalg.solve(covariance, first_moment)
    axis_norm = jnp.sqrt(jnp.sum(jnp.square(fitted_axis)) + params.axis_epsilon)
    director = fitted_axis / axis_norm

    axial_raw = centered @ director
    axial_scale = jnp.sqrt(
        jnp.sum(alive * jnp.square(axial_raw)) / count + params.ridge
    )
    axial = axial_raw / axial_scale
    profile = jnp.tanh(params.profile_steepness * axial) * alive
    q_var = jnp.sum(jnp.square(centered_value)) / count
    profile_var = jnp.sum(jnp.square(profile)) / count
    alignment = jnp.clip(
        (jnp.sum(centered_value * profile) / count)
        / jnp.sqrt(q_var * profile_var + params.axis_epsilon),
        0.0,
        1.0,
    )

    high_weight = alive * _sigmoid((axial - params.pole_start) / params.pole_width)
    low_weight = alive * _sigmoid((-axial - params.pole_start) / params.pole_width)
    high = jnp.sum(high_weight * values) / jnp.maximum(jnp.sum(high_weight), 1.0e-6)
    low = jnp.sum(low_weight * values) / jnp.maximum(jnp.sum(low_weight), 1.0e-6)
    pole_contrast = jnp.maximum(high - low, 0.0)
    amplitude = 1.0 - jnp.exp(-pole_contrast / params.contrast_scale)

    theta = jnp.arctan2(centered[:, 1], centered[:, 0])
    mode_strengths = []
    mode_denominator = jnp.sum(jnp.abs(centered_value)) + params.axis_epsilon
    for mode in (1, 2, 3):
        cosine = jnp.sum(centered_value * jnp.cos(float(mode) * theta))
        sine = jnp.sum(centered_value * jnp.sin(float(mode) * theta))
        mode_strengths.append(jnp.sqrt(cosine * cosine + sine * sine) / mode_denominator)
    mode1, mode2, mode3 = mode_strengths
    purity = jnp.square(mode1) / (
        jnp.square(mode1) + jnp.square(mode2) + jnp.square(mode3) + params.purity_floor
    )

    radius = jnp.sqrt(jnp.sum(jnp.square(centered), axis=-1) + 1.0e-12)
    outer_radius = jnp.maximum(jnp.max(radius * alive), 1.0e-6)
    high_radius = jnp.sum(high_weight * radius) / jnp.maximum(jnp.sum(high_weight), 1.0e-6)
    low_radius = jnp.sum(low_weight * radius) / jnp.maximum(jnp.sum(low_weight), 1.0e-6)
    boundary_poles = jnp.clip(jnp.minimum(high_radius, low_radius) / outer_radius, 0.0, 1.0)

    valid = jnp.asarray(jnp.sum(alive) >= 3.0, dtype=jnp.float32)
    score = jnp.clip(
        alignment * amplitude * purity * (0.5 + 0.5 * boundary_poles) * valid,
        0.0,
        1.0,
    )
    return {
        "center": center,
        "centered_value": centered_value,
        "director": director,
        "alignment": alignment,
        "high": high,
        "low": low,
        "pole_contrast": pole_contrast,
        "amplitude": amplitude,
        "mode1": mode1,
        "mode2": mode2,
        "mode3": mode3,
        "purity": purity,
        "boundary_poles": boundary_poles,
        "score": score,
    }


def _global_handler(term: Any, signals: Any, _types: Any):
    return jnp.asarray(term.weight, dtype=jnp.float32) * _components(term, signals)["score"]


def _validator(experiment: Any, instance_name: str, _term: Any, params: Any) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if experiment.world.dim != 2 or experiment.world.boundary != "wrap":
        raise ValueError(f"{context} requires a two-dimensional periodic world")
    if params.type_name not in experiment.types:
        raise ValueError(f"{context}.type_name references unknown type {params.type_name!r}")
    if params.field_name not in experiment.world.fields:
        raise ValueError(f"{context}.field_name references unknown field {params.field_name!r}")
    if params.field_name not in experiment.types[params.type_name].biochem.secreted:
        raise ValueError(
            f"{context}.field_name must be secreted by type {params.type_name!r}"
        )
    for name in (
        "ridge",
        "axis_epsilon",
        "profile_steepness",
        "pole_width",
        "contrast_scale",
        "purity_floor",
    ):
        if getattr(params, name) <= 0.0:
            raise ValueError(f"{context}.{name} must be > 0")
    if params.pole_start < 0.0:
        raise ValueError(f"{context}.pole_start must be >= 0")


def seca_polarity_score_definition() -> RewardDefinition:
    return RewardDefinition(
        kind=TASK_KIND,
        provider=TASK_PROVIDER,
        provider_api_version=1,
        supported_scopes=frozenset({"global"}),
        global_handler=_global_handler,
        validator=_validator,
        signal_requirements=frozenset({REWARD_SIGNAL_FIELD_VALUES}),
        parameter_type=SecAPolarityParams,
        semantic_version="1",
    )


def reward_provider() -> RewardProvider:
    return RewardProvider(
        name=TASK_PROVIDER,
        api_version=1,
        version="0.2.0",
        config_base="pkg://teloscope_axis_selection.conf",
        definitions=(seca_polarity_score_definition(),),
    )


__all__ = [
    "SecAPolarityParams",
    "TASK_KIND",
    "TASK_PROVIDER",
    "_components",
    "_global_handler",
    "reward_provider",
    "seca_polarity_score_definition",
]
