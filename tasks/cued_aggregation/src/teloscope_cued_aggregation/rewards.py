# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Cue-conditioned aggregation/dispersal outcome reward for Cued aggregation."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import jax.numpy as jnp
from biomarl.rewards import RewardDefinition, RewardProvider
TASK_PROVIDER = "teloscope.cued-aggregation"
TASK_KIND = f"{TASK_PROVIDER}.cue_gated_connectivity"
@dataclass(frozen=True)
class CueGatedConnectivityParams:
    """Static, trace-safe parameters for the cue-gated phenotype score."""
    types: tuple[str, ...]
    cue_field: str
    edge_center: float = 0.85
    edge_width: float = 0.05
    on_scale: float = 1.50
    off_scale: float = 0.25
    def __post_init__(self) -> None:
        object.__setattr__(self, "types", tuple(str(item) for item in self.types))
        object.__setattr__(self, "cue_field", str(self.cue_field))
        for name in ("edge_center", "edge_width", "on_scale", "off_scale"):
            object.__setattr__(self, name, float(getattr(self, name)))
def _sigmoid(value: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * (jnp.tanh(0.5 * value) + 1.0)
def _minimum_image_distances(
    positions: jnp.ndarray,
    world_size: tuple[float, ...],
) -> jnp.ndarray:
    positions = jnp.asarray(positions, dtype=jnp.float32)
    size = jnp.asarray(world_size[: positions.shape[-1]], dtype=jnp.float32)
    delta = positions[:, None, :] - positions[None, :, :]
    delta = delta - size[None, None, :] * jnp.round(
        delta / size[None, None, :]
    )
    return jnp.sqrt(
        jnp.sum(jnp.square(delta), axis=-1) + jnp.asarray(1.0e-12)
    )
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
    distances = _minimum_image_distances(positions, tuple(signals["world_size"]))
    pair_mask = (
        alive[:, None]
        * alive[None, :]
        * (1.0 - jnp.eye(positions.shape[0], dtype=jnp.float32))
    )
    soft_edges = _sigmoid(
        (jnp.asarray(params.edge_center, dtype=jnp.float32) - distances)
        / jnp.asarray(params.edge_width, dtype=jnp.float32)
    ) * pair_mask
    soft_degree = jnp.sum(soft_edges, axis=1)
    on_utility = 1.0 - jnp.exp(
        -soft_degree / jnp.asarray(params.on_scale, dtype=jnp.float32)
    )
    off_utility = jnp.exp(
        -soft_degree / jnp.asarray(params.off_scale, dtype=jnp.float32)
    )
    cue_index = tuple(signals["field_names"]).index(params.cue_field)
    cue = jnp.clip(
        jnp.mean(jnp.asarray(signals["fields"][cue_index], dtype=jnp.float32)),
        0.0,
        1.0,
    )
    score = cue * on_utility + (1.0 - cue) * off_utility
    return {
        "alive": alive,
        "cue": cue,
        "soft_degree": soft_degree,
        "on_utility": on_utility,
        "off_utility": off_utility,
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
            (
                signals["agent_names"][type_name],
                weighted[start : start + width],
            )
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
    if params.cue_field not in experiment.world.fields:
        raise ValueError(
            f"{context}.cue_field references unknown field '{params.cue_field}'"
        )
    if experiment.world.dim != 2 or experiment.world.boundary != "wrap":
        raise ValueError(f"{context} requires a two-dimensional periodic world")
    for name in ("edge_width", "on_scale", "off_scale"):
        if getattr(params, name) <= 0.0:
            raise ValueError(f"{context}.{name} must be > 0")
    if params.edge_center <= 0.0:
        raise ValueError(f"{context}.edge_center must be > 0")
def cue_gated_connectivity_definition() -> RewardDefinition:
    return RewardDefinition(
        kind=TASK_KIND,
        provider=TASK_PROVIDER,
        provider_api_version=1,
        supported_scopes=frozenset({"individual", "global"}),
        individual_handler=_individual_handler,
        global_handler=_global_handler,
        validator=_validator,
        signal_requirements=frozenset(),
        parameter_type=CueGatedConnectivityParams,
        semantic_version="1",
    )
def reward_provider() -> RewardProvider:
    return RewardProvider(
        name=TASK_PROVIDER,
        api_version=1,
        version="0.1.0",
        config_base="pkg://teloscope_cued_aggregation.conf",
        definitions=(cue_gated_connectivity_definition(),),
    )
__all__ = [
    "CueGatedConnectivityParams",
    "TASK_KIND",
    "TASK_PROVIDER",
    "_components",
    "cue_gated_connectivity_definition",
    "reward_provider",
]
