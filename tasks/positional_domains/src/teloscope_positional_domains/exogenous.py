# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Transient positional cue for the Positional domains three-zone flag."""

from __future__ import annotations

from typing import Any, Sequence

import jax.numpy as jnp

from biomarl.envs.core.exogenous import (
    ExogenousFunctionDefinition,
    ExogenousFunctionProvider,
)


TASK_PROVIDER = "teloscope.positional-domains"
FUNCTION_NAME = "transient_linear_gradient"


def transient_linear_gradient(
    step_idx,
    input_fields,
    surface_density,
    cfg,
    *,
    exogenous_key=None,
    surface_occupancy=None,
    world_static,
    spatial_shape,
    dtype,
    step_duration=None,
    step_unit="hour",
):
    """Set a linear cue field until ``cue_steps``, then set it to zero."""
    del (
        input_fields,
        surface_density,
        exogenous_key,
        surface_occupancy,
        world_static,
        step_duration,
        step_unit,
    )
    axis = int(cfg.params.get("axis", 1))
    amplitude = jnp.asarray(cfg.params.get("amplitude", 1.0), dtype=dtype)
    cue_steps = jnp.asarray(cfg.params.get("cue_steps", 64), dtype=jnp.float32)
    coordinate = (
        jnp.arange(int(spatial_shape[axis]), dtype=jnp.float32) + 0.5
    ) / float(spatial_shape[axis])
    if bool(cfg.params.get("high_at_min", True)):
        coordinate = 1.0 - coordinate
    shape = [1] * len(spatial_shape)
    shape[axis] = int(spatial_shape[axis])
    gradient = amplitude * coordinate.reshape(tuple(shape)).astype(dtype)
    gradient = jnp.broadcast_to(gradient, tuple(spatial_shape))
    active = jnp.asarray(step_idx, dtype=jnp.float32) < cue_steps
    return jnp.where(active, gradient, jnp.zeros_like(gradient))


def _validate_transient_linear_gradient(
    experiment: Any,
    cfg: Any,
    output_fields: Sequence[str],
    _field_substeps: int,
    context: str,
) -> None:
    if experiment.world.dim != 2:
        raise ValueError(f"{context} requires a two-dimensional world")
    if len(output_fields) != 1:
        raise ValueError(f"{context} requires exactly one output field")
    axis = int(cfg.params.get("axis", 1))
    amplitude = float(cfg.params.get("amplitude", 1.0))
    cue_steps = int(cfg.params.get("cue_steps", 64))
    if axis not in (0, 1):
        raise ValueError(f"{context}.params.axis must be 0 or 1")
    if amplitude <= 0.0:
        raise ValueError(f"{context}.params.amplitude must be > 0")
    if cue_steps <= 0:
        raise ValueError(f"{context}.params.cue_steps must be > 0")


def exogenous_function_provider() -> ExogenousFunctionProvider:
    return ExogenousFunctionProvider(
        name=TASK_PROVIDER,
        version="0.4.0",
        definitions=(
            ExogenousFunctionDefinition(
                name=FUNCTION_NAME,
                function=transient_linear_gradient,
                validator=_validate_transient_linear_gradient,
            ),
        ),
    )


__all__ = [
    "FUNCTION_NAME",
    "exogenous_function_provider",
    "transient_linear_gradient",
]
