# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Task-owned core--shell phenotype reward for Core–shell assembly.

The global score directly transcribes ``task_spec.md`` section 8. The spec
describes, without an equation, a B-cell local angular contribution. Here it is
the soft fraction of each occupied sector that would fall below target if that
cell were removed. It is bounded in [0, 1] and rewards otherwise under-filled
shell sectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
from jax.scipy.special import logsumexp

from biomarl.rewards import RewardDefinition, RewardProvider


TASK_PROVIDER = "teloscope.core-shell-assembly"
TASK_KIND = f"{TASK_PROVIDER}.core_shell_score"


@dataclass(frozen=True)
class CoreShellParams:
    """Static, trace-safe constants from the exact reward contract."""

    core_type: str = "A"
    shell_type: str = "B"
    radial_margin: float = 0.10
    radial_width: float = 0.18
    contact_radius: float = 1.10
    contact_width: float = 0.10
    interface_scale: float = 0.20
    sector_count: int = 16
    sector_concentration: float = 6.0
    sector_target: float = 0.75
    coverage_scale: float = 0.20
    uniformity_floor: float = 0.25
    graph_rounds: int = 7
    graph_scale: float = 2.0
    max_gyration: float = 3.8
    min_gyration: float = 2.0
    min_gyration_width: float = 1.0
    softmin_width: float = 0.08
    core_fill_scale: float = 0.85
    individual_floor: float = 0.35
    individual_local_weight: float = 0.65

    def __post_init__(self) -> None:
        object.__setattr__(self, "core_type", str(self.core_type))
        object.__setattr__(self, "shell_type", str(self.shell_type))
        object.__setattr__(self, "sector_count", int(self.sector_count))
        object.__setattr__(self, "graph_rounds", int(self.graph_rounds))
        for name in (
            "radial_margin", "radial_width", "contact_radius", "contact_width",
            "interface_scale", "sector_concentration", "sector_target",
            "coverage_scale", "uniformity_floor", "graph_scale",
            "max_gyration", "min_gyration", "min_gyration_width",
            "softmin_width", "core_fill_scale", "individual_floor",
            "individual_local_weight",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))


def _sigmoid(value: jnp.ndarray) -> jnp.ndarray:
    return 0.5 * (jnp.tanh(0.5 * value) + 1.0)


def _minimum_image(delta: jnp.ndarray, world_size: jnp.ndarray) -> jnp.ndarray:
    return delta - world_size * jnp.round(delta / world_size)


def _circular_centroid(
    positions: jnp.ndarray, alive: jnp.ndarray, world_size: jnp.ndarray
) -> jnp.ndarray:
    """Permutation-invariant circular mean independently on each axis."""

    tau = jnp.asarray(2.0 * jnp.pi, dtype=jnp.float32)
    angles = tau * positions / world_size
    count = jnp.maximum(jnp.sum(alive), jnp.asarray(1.0, dtype=jnp.float32))
    sin_mean = jnp.sum(jnp.sin(angles) * alive[:, None], axis=0) / count
    cos_mean = jnp.sum(jnp.cos(angles) * alive[:, None], axis=0) / count
    center_angle = jnp.mod(jnp.arctan2(sin_mean, cos_mean), tau)
    return center_angle * world_size / tau


def _components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    """Return every Section 8 component and both per-cell credit vectors."""

    params = term.params
    a_pos = jnp.asarray(signals["pos"][params.core_type], dtype=jnp.float32)
    b_pos = jnp.asarray(signals["pos"][params.shell_type], dtype=jnp.float32)
    a_alive = jnp.asarray(signals["alive"][params.core_type], dtype=jnp.float32)
    b_alive = jnp.asarray(signals["alive"][params.shell_type], dtype=jnp.float32)
    positions = jnp.concatenate((a_pos, b_pos), axis=0)
    alive = jnp.concatenate((a_alive, b_alive), axis=0)
    world_size = jnp.asarray(signals["world_size"][:2], dtype=jnp.float32)

    n_a = jnp.sum(a_alive)
    n_b = jnp.sum(b_alive)
    n = jnp.sum(alive)
    n_a_safe = jnp.maximum(n_a, jnp.asarray(1.0, dtype=jnp.float32))
    n_b_safe = jnp.maximum(n_b, jnp.asarray(1.0, dtype=jnp.float32))
    n_safe = jnp.maximum(n, jnp.asarray(1.0, dtype=jnp.float32))

    center = _circular_centroid(positions, alive, world_size)
    centered = _minimum_image(positions - center, world_size)
    radii = jnp.sqrt(jnp.sum(jnp.square(centered), axis=-1) + 1.0e-12)
    a_radii = radii[: a_pos.shape[0]]
    b_radii = radii[a_pos.shape[0] :]

    pair_delta = _minimum_image(
        positions[:, None, :] - positions[None, :, :], world_size
    )
    distances = jnp.sqrt(jnp.sum(jnp.square(pair_delta), axis=-1) + 1.0e-12)
    ab_distances = distances[: a_pos.shape[0], a_pos.shape[0] :]
    ab_alive = a_alive[:, None] * b_alive[None, :]

    radial_rank = _sigmoid(
        (b_radii[None, :] - a_radii[:, None] - params.radial_margin)
        / params.radial_width
    )
    radial_order = jnp.sum(radial_rank * ab_alive) / (n_a_safe * n_b_safe)

    ab_contact = _sigmoid(
        (params.contact_radius - ab_distances) / params.contact_width
    )
    a_has_b = 1.0 - jnp.prod(1.0 - ab_contact * b_alive[None, :], axis=1)
    b_has_a = 1.0 - jnp.prod(1.0 - ab_contact * a_alive[:, None], axis=0)
    f_a = jnp.sum(a_has_b * a_alive) / n_a_safe
    f_b = jnp.sum(b_has_a * b_alive) / n_b_safe
    interface = jnp.sqrt(
        (1.0 - jnp.exp(-f_a / params.interface_scale))
        * (1.0 - jnp.exp(-f_b / params.interface_scale))
    )

    shell_angles = jnp.arctan2(
        centered[a_pos.shape[0] :, 1], centered[a_pos.shape[0] :, 0]
    )
    sector_centers = (
        2.0 * jnp.pi * jnp.arange(params.sector_count, dtype=jnp.float32)
        / jnp.asarray(params.sector_count, dtype=jnp.float32)
    )
    sector_logits = params.sector_concentration * jnp.cos(
        shell_angles[:, None] - sector_centers[None, :]
    )
    sector_weights = jnp.exp(
        sector_logits - logsumexp(sector_logits, axis=1, keepdims=True)
    )
    sector_mass = jnp.sum(sector_weights * b_alive[:, None], axis=0)
    coverage = jnp.exp(
        -jnp.mean(jnp.square(jnp.maximum(params.sector_target - sector_mass, 0.0)))
        / params.coverage_scale
    )
    uniformity = jnp.exp(
        -jnp.var(sector_mass)
        / (jnp.square(jnp.mean(sector_mass)) + params.uniformity_floor)
    )

    adjacency = _sigmoid(
        (params.contact_radius - distances) / params.contact_width
    ) * (alive[:, None] * alive[None, :])
    reachability = adjacency
    for _ in range(params.graph_rounds):
        reachability = 1.0 - jnp.exp(
            -(reachability @ adjacency) / params.graph_scale
        )
    connectivity = jnp.sum(reachability) / jnp.square(n_safe)

    gyration = jnp.sqrt(jnp.sum(alive * jnp.square(radii)) / n_safe)
    compactness = jnp.exp(
        -jnp.square(jnp.maximum(gyration / params.max_gyration, 0.0))
    ) * jnp.exp(
        -jnp.square(
            jnp.maximum(
                (params.min_gyration - gyration) / params.min_gyration_width, 0.0
            )
        )
    )

    masked_core_logits = jnp.where(
        a_alive > 0.0,
        -a_radii / params.softmin_width,
        jnp.asarray(-1.0e6, dtype=jnp.float32),
    )
    core_hole_radius = (
        -params.softmin_width * logsumexp(masked_core_logits)
        + params.softmin_width * jnp.log(n_a_safe)
    )
    core_fill = jnp.exp(-jnp.square(core_hole_radius / params.core_fill_scale))

    both_types_present = jnp.asarray((n_a > 0.0) & (n_b > 0.0), jnp.float32)
    score = (
        radial_order * interface * coverage * uniformity * connectivity
        * compactness * core_fill * both_types_present
    )

    # Local h_i terms described in prose after the global equation.
    a_local = jnp.sum(radial_rank * ab_contact * b_alive[None, :], axis=1) / n_b_safe
    b_rank_contact = jnp.sum(
        radial_rank * ab_contact * a_alive[:, None], axis=0
    ) / n_a_safe
    sector_mass_without_self = sector_mass[None, :] - sector_weights
    sector_need_without_self = jnp.clip(
        (params.sector_target - sector_mass_without_self) / params.sector_target,
        0.0,
        1.0,
    )
    b_angular_credit = jnp.sum(sector_weights * sector_need_without_self, axis=1)
    b_local = b_rank_contact * b_angular_credit
    a_local = jnp.clip(a_local, 0.0, 1.0) * a_alive
    b_local = jnp.clip(b_local, 0.0, 1.0) * b_alive
    local_credit = jnp.concatenate((a_local, b_local), axis=0)
    individual_score = alive * score * (
        params.individual_floor + params.individual_local_weight * local_credit
    )

    return {
        "alive": alive, "center": center, "radii": radii,
        "radial_rank": radial_rank, "ab_contact": ab_contact,
        "radial_order": radial_order, "f_a": f_a, "f_b": f_b,
        "interface": interface, "sector_weights": sector_weights,
        "sector_mass": sector_mass, "coverage": coverage,
        "uniformity": uniformity, "adjacency": adjacency,
        "reachability": reachability, "connectivity": connectivity,
        "gyration": gyration, "compactness": compactness,
        "core_hole_radius": core_hole_radius, "core_fill": core_fill,
        "score": score, "a_local_credit": a_local,
        "b_local_credit": b_local, "local_credit": local_credit,
        "individual_score": individual_score,
    }


def _individual_handler(term: Any, signals: Any, _types: Any):
    values = _components(term, signals)
    weighted = jnp.asarray(term.weight, dtype=jnp.float32) * values["individual_score"]
    outputs = []
    start = 0
    for type_name in (term.params.core_type, term.params.shell_type):
        width = int(signals["alive"][type_name].shape[0])
        outputs.append(
            (signals["agent_names"][type_name], weighted[start : start + width])
        )
        start += width
    return outputs


def _global_handler(term: Any, signals: Any, _types: Any):
    return jnp.asarray(term.weight, dtype=jnp.float32) * _components(term, signals)["score"]


def _validator(experiment: Any, instance_name: str, _term: Any, params: Any) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if params.core_type == params.shell_type:
        raise ValueError(f"{context} requires distinct core_type and shell_type")
    unknown = [name for name in (params.core_type, params.shell_type) if name not in experiment.types]
    if unknown:
        raise ValueError(f"{context} references unknown types {unknown}")
    if experiment.world.dim != 2 or experiment.world.boundary != "wrap":
        raise ValueError(f"{context} requires a two-dimensional periodic world")
    for name in (
        "radial_width", "contact_radius", "contact_width", "interface_scale",
        "sector_concentration", "sector_target", "coverage_scale",
        "uniformity_floor", "graph_scale", "max_gyration",
        "min_gyration_width", "softmin_width", "core_fill_scale",
    ):
        if getattr(params, name) <= 0.0:
            raise ValueError(f"{context}.{name} must be > 0")
    if params.sector_count < 1 or params.graph_rounds < 0:
        raise ValueError(f"{context} requires sector_count >= 1 and graph_rounds >= 0")
    if params.individual_floor < 0.0 or params.individual_local_weight < 0.0:
        raise ValueError(f"{context} individual credit weights must be nonnegative")


def core_shell_score_definition() -> RewardDefinition:
    return RewardDefinition(
        kind=TASK_KIND,
        provider=TASK_PROVIDER,
        provider_api_version=1,
        supported_scopes=frozenset({"individual", "global"}),
        individual_handler=_individual_handler,
        global_handler=_global_handler,
        validator=_validator,
        signal_requirements=frozenset(),
        parameter_type=CoreShellParams,
        semantic_version="2",
    )


def reward_provider() -> RewardProvider:
    return RewardProvider(
        name=TASK_PROVIDER,
        api_version=1,
        version="0.2.0",
        definitions=(core_shell_score_definition(),),
    )


__all__ = [
    "CoreShellParams", "TASK_KIND", "TASK_PROVIDER", "_circular_centroid",
    "_components", "core_shell_score_definition", "reward_provider",
]
