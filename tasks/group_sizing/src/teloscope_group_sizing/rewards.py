# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Finite-group size score for Teloscope Group sizing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from biomarl.rewards import RewardDefinition, RewardProvider


TASK_PROVIDER = "teloscope.group-sizing"
TASK_KIND = f"{TASK_PROVIDER}.size_limited_group_score"


@dataclass(frozen=True)
class SizeLimitedGroupParams:
    """Static, trace-safe parameters for the two-radius local census."""

    types: tuple[str, ...]
    core_radius: float = 0.83333334
    isolation_radius: float = 1.66666668
    smooth_width: float = 0.10416667
    target_size: float = 6.0
    error_scale: float = 1.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "types", tuple(str(item) for item in self.types))
        for name in (
            "core_radius",
            "isolation_radius",
            "smooth_width",
            "target_size",
            "error_scale",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))


def _pairwise_distances(
    positions: jnp.ndarray,
    world_size: tuple[float, ...],
    boundary: str,
) -> jnp.ndarray:
    positions = jnp.asarray(positions, dtype=jnp.float32)
    size = jnp.asarray(world_size[: positions.shape[-1]], dtype=jnp.float32)
    delta = positions[:, None, :] - positions[None, :, :]
    if boundary == "wrap":
        delta = delta - size[None, None, :] * jnp.round(
            delta / size[None, None, :]
        )
    return jnp.sqrt(jnp.sum(jnp.square(delta), axis=-1) + jnp.asarray(1.0e-12))


def _soft_count(
    distances: jnp.ndarray,
    alive: jnp.ndarray,
    radius: float,
    smooth_width: float,
) -> jnp.ndarray:
    pair_mask = alive[:, None] * alive[None, :]
    nonself = 1.0 - jnp.eye(distances.shape[0], dtype=jnp.float32)
    kernel = 0.5 * (
        jnp.tanh(
            0.5
            * (
                (jnp.asarray(radius, dtype=jnp.float32) - distances)
                / jnp.asarray(smooth_width, dtype=jnp.float32)
            )
        )
        + 1.0
    )
    return alive + jnp.sum(kernel * pair_mask * nonself, axis=1)


def _components(term: Any, signals: Any) -> dict[str, Any]:
    params = term.params
    positions = jnp.concatenate(
        [jnp.asarray(signals["pos"][name], dtype=jnp.float32) for name in params.types],
        axis=0,
    )
    alive = jnp.concatenate(
        [jnp.asarray(signals["alive"][name], dtype=jnp.float32) for name in params.types],
        axis=0,
    )
    distances = _pairwise_distances(
        positions,
        tuple(signals["world_size"]),
        str(signals.get("world_boundary", "wrap")),
    )
    core_count = _soft_count(
        distances, alive, params.core_radius, params.smooth_width
    )
    isolation_count = _soft_count(
        distances, alive, params.isolation_radius, params.smooth_width
    )
    error = (
        jnp.abs(core_count - jnp.asarray(params.target_size, dtype=jnp.float32))
        + jnp.abs(
            isolation_count - jnp.asarray(params.target_size, dtype=jnp.float32)
        )
    ) / 2.0
    score = jnp.exp(-error / jnp.asarray(params.error_scale, dtype=jnp.float32))
    return {
        "alive": alive,
        "core_count": core_count,
        "isolation_count": isolation_count,
        "error": error,
        "score": score,
    }


def _individual_handler(term: Any, signals: Any, _types: Any):
    values = _components(term, signals)
    weighted = (
        jnp.asarray(term.weight, dtype=jnp.float32)
        * values["score"]
        * values["alive"]
    )
    outputs = []
    start = 0
    for type_name in term.params.types:
        width = int(signals["alive"][type_name].shape[0])
        outputs.append(
            (signals["agent_names"][type_name], weighted[start : start + width])
        )
        start += width
    return outputs


def _global_handler(term: Any, signals: Any, _types: Any):
    values = _components(term, signals)
    live_count = jnp.sum(values["alive"])
    mean_score = jnp.sum(values["score"] * values["alive"]) / jnp.maximum(
        live_count, jnp.asarray(1.0, dtype=jnp.float32)
    )
    return (
        jnp.asarray(term.weight, dtype=jnp.float32)
        * mean_score
        * jnp.asarray(live_count > 0.0, dtype=jnp.float32)
    )


def _validator(experiment: Any, instance_name: str, _term: Any, params: Any) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if not params.types:
        raise ValueError(f"{context}.types must contain at least one type")
    unknown = [name for name in params.types if name not in experiment.types]
    if unknown:
        raise ValueError(f"{context}.types references unknown types {unknown}")
    if experiment.world.dim != 2:
        raise ValueError(f"{context} requires a two-dimensional world")
    if params.core_radius <= 0.0:
        raise ValueError(f"{context}.core_radius must be > 0")
    if params.isolation_radius <= params.core_radius:
        raise ValueError(
            f"{context}.isolation_radius must be greater than core_radius"
        )
    for name in ("smooth_width", "target_size", "error_scale"):
        if getattr(params, name) <= 0.0:
            raise ValueError(f"{context}.{name} must be > 0")


def size_limited_group_score_definition() -> RewardDefinition:
    return RewardDefinition(
        kind=TASK_KIND,
        provider=TASK_PROVIDER,
        provider_api_version=1,
        supported_scopes=frozenset({"individual", "global"}),
        individual_handler=_individual_handler,
        global_handler=_global_handler,
        validator=_validator,
        signal_requirements=frozenset(),
        parameter_type=SizeLimitedGroupParams,
        semantic_version="1",
    )


def reward_provider() -> RewardProvider:
    return RewardProvider(
        name=TASK_PROVIDER,
        api_version=1,
        version="0.1.0",
        definitions=(size_limited_group_score_definition(),),
    )


__all__ = [
    "SizeLimitedGroupParams",
    "TASK_KIND",
    "TASK_PROVIDER",
    "_components",
    "reward_provider",
    "size_limited_group_score_definition",
]
