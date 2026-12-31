# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compact, pre-action focal-state features for MAPPO's global value head.

The actor and individual critic deliberately do not consume this module's
output.  The feature specification is ordinary immutable Python metadata; the
packer it describes is a pure JAX function over one :class:`EnvState`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
from typing import Any, Callable, Mapping, Sequence

import jax.numpy as jnp

from biomarl.envs.core.perturbations import (
    ActionScaleMutationState,
    MutationState,
    PolicyMutationState,
)
from biomarl.envs.core.state import AgentBiochem, EnvState, PopulationState


_ACTION_SCALE_HEADS = (
    "surface_prod",
    "surface_decay",
    "secreted_prod",
    "secreted_decay",
    "secreted_release",
    "receptor_prod",
    "receptor_decay",
    "field_endocytosis",
)


# This is intentionally explicit.  ``assert_complete_state_inventory`` makes a
# newly introduced state leaf fail construction until its critic disposition is
# reviewed rather than silently turning it into privileged state.
_STATE_LEAF_DECISIONS: Mapping[str, str] = {
    "PopulationState.pos": "include_when_spatial",
    "PopulationState.vel": "include_when_dynamic",
    "PopulationState.cell_radius": "statically_elide_while_type_invariant",
    "PopulationState.alive": "reuse_as_mask",
    "PopulationState.alive_count": "omit_aggregate_bookkeeping",
    "PopulationState.alive_idx": "omit_slot_bookkeeping",
    "PopulationState.life_id": "omit_identifier",
    "PopulationState.clone_id": "omit_identifier",
    "PopulationState.parent_id": "omit_identifier",
    "PopulationState.division_elapsed": "include_as_threshold_progress_when_enabled",
    "PopulationState.death_elapsed": "include_as_threshold_progress_when_enabled",
    "AgentBiochem.surf": "include",
    "AgentBiochem.sec": "include",
    "AgentBiochem.rec": "reuse_existing_rollout_tensor",
    "AgentBiochem.rec_act": "include",
    "AgentBiochem.tf": "reuse_existing_rollout_tensor",
    "MutationState.surf_mask": "include_when_group_enabled",
    "MutationState.surf_val": "include_when_group_enabled",
    "MutationState.sec_mask": "include_when_group_enabled",
    "MutationState.sec_val": "include_when_group_enabled",
    "MutationState.rec_mask": "include_when_group_enabled",
    "MutationState.rec_val": "include_when_group_enabled",
    "MutationState.tf_mask": "include_when_group_enabled",
    "MutationState.tf_val": "include_when_group_enabled",
    "MutationState.obs_mask": "include_when_group_enabled",
    "MutationState.obs_val": "include_when_group_enabled",
    "MutationState.lifecycle_mask": "include_when_group_enabled",
    "MutationState.lifecycle_val": "include_when_group_enabled",
    "PolicyMutationState.active": "reuse_in_active_gated_scale",
    "PolicyMutationState.seed": "omit_raw_identifier",
    "PolicyMutationState.scale": "reuse_in_active_gated_scale",
    "ActionScaleMutationState.surface_prod_mask": "include_when_group_enabled",
    "ActionScaleMutationState.surface_prod_val": "include_when_group_enabled",
    "ActionScaleMutationState.surface_decay_mask": "include_when_group_enabled",
    "ActionScaleMutationState.surface_decay_val": "include_when_group_enabled",
    "ActionScaleMutationState.secreted_prod_mask": "include_when_group_enabled",
    "ActionScaleMutationState.secreted_prod_val": "include_when_group_enabled",
    "ActionScaleMutationState.secreted_decay_mask": "include_when_group_enabled",
    "ActionScaleMutationState.secreted_decay_val": "include_when_group_enabled",
    "ActionScaleMutationState.secreted_release_mask": "include_when_group_enabled",
    "ActionScaleMutationState.secreted_release_val": "include_when_group_enabled",
    "ActionScaleMutationState.receptor_prod_mask": "include_when_group_enabled",
    "ActionScaleMutationState.receptor_prod_val": "include_when_group_enabled",
    "ActionScaleMutationState.receptor_decay_mask": "include_when_group_enabled",
    "ActionScaleMutationState.receptor_decay_val": "include_when_group_enabled",
    "ActionScaleMutationState.field_endocytosis_mask": "include_when_group_enabled",
    "ActionScaleMutationState.field_endocytosis_val": "include_when_group_enabled",
}


def _current_state_leaf_paths() -> set[str]:
    population_containers = {"biochem", "mutation"}
    mutation_containers = {"policy", "action_scale"}
    paths = {
        f"PopulationState.{item.name}"
        for item in fields(PopulationState)
        if item.name not in population_containers
    }
    paths.update(f"AgentBiochem.{item.name}" for item in fields(AgentBiochem))
    paths.update(
        f"MutationState.{item.name}"
        for item in fields(MutationState)
        if item.name not in mutation_containers
    )
    paths.update(
        f"PolicyMutationState.{item.name}" for item in fields(PolicyMutationState)
    )
    paths.update(
        f"ActionScaleMutationState.{item.name}"
        for item in fields(ActionScaleMutationState)
    )
    return paths


def assert_complete_state_inventory() -> None:
    """Fail if any reviewed simulator-state leaf lacks a disposition."""

    current = _current_state_leaf_paths()
    classified = set(_STATE_LEAF_DECISIONS)
    missing = sorted(current - classified)
    stale = sorted(classified - current)
    if missing or stale:
        details = []
        if missing:
            details.append(f"unclassified leaves={missing}")
        if stale:
            details.append(f"stale inventory entries={stale}")
        raise RuntimeError(
            "Agent-critic feature inventory is incomplete: " + "; ".join(details)
        )


@dataclass(frozen=True)
class AgentCriticFeatureBlock:
    """One contiguous block in the compact dense row."""

    name: str
    source: str
    width: int
    transform: str
    scale: tuple[float, ...]
    units_source: str
    indices: tuple[int, ...] = ()

    def to_metadata(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AgentCriticInventoryEntry:
    """Reviewed disposition of one simulator-state leaf for one agent type."""

    source: str
    decision: str
    status: str
    detail: str

    def to_metadata(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class AgentCriticFeatureSpec:
    """Static ordered feature contract for one focal agent type."""

    type_name: str
    boundary: str
    world_dim: int
    axis_order: tuple[int, ...]
    world_size: tuple[float, ...]
    type_order: tuple[str, ...]
    type_max_populations: tuple[int, ...]
    blocks: tuple[AgentCriticFeatureBlock, ...]
    inventory: tuple[AgentCriticInventoryEntry, ...]
    max_interaction_range: float
    geometry_mode: str
    contact_semantics: str

    @property
    def width(self) -> int:
        return int(sum(block.width for block in self.blocks))

    @property
    def contact_width(self) -> int:
        return (
            len(self.type_order) * (2 + self.world_dim)
            if self.world_dim > 0
            else 0
        )

    def contract_metadata(self) -> dict[str, Any]:
        return {
            "version": 1,
            "type_name": self.type_name,
            "boundary": self.boundary,
            "world_dim": self.world_dim,
            "axis_order": list(self.axis_order),
            "world_size": list(self.world_size),
            "type_order": list(self.type_order),
            "type_max_populations": list(self.type_max_populations),
            "blocks": [block.to_metadata() for block in self.blocks],
            "inventory": [entry.to_metadata() for entry in self.inventory],
            "width": self.width,
            "max_interaction_range": self.max_interaction_range,
            "geometry_mode": self.geometry_mode,
            "contact_semantics": self.contact_semantics,
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.contract_metadata(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return "sha256:" + hashlib.sha256(payload).hexdigest()

    def to_metadata(self) -> dict[str, Any]:
        metadata = self.contract_metadata()
        metadata["fingerprint"] = self.fingerprint
        return metadata


def _indices(values: Any) -> tuple[int, ...]:
    if values is None:
        return ()
    return tuple(int(value) for value in jnp.asarray(values).tolist())


def _positive_scale(value: float) -> float:
    value = abs(float(value))
    return value if value > 0.0 else 1.0


def _bounded_mutation_scale(type_static: Any, prefix: str) -> float:
    if bool(getattr(type_static, f"mut_{prefix}_has_bounds", False)):
        return _positive_scale(
            max(
                abs(float(getattr(type_static, f"mut_{prefix}_min_value"))),
                abs(float(getattr(type_static, f"mut_{prefix}_max_value"))),
            )
        )
    return 1.0


def _inventory_statuses(env: Any, type_name: str) -> tuple[AgentCriticInventoryEntry, ...]:
    ts = env.type_static[type_name]
    dim = int(ts.D)
    division_enabled = bool(
        int(ts.action_dims.get("p_birth", 0)) > 0 or float(ts.prolif_prob) > 0.0
    )
    death_enabled = bool(
        int(ts.action_dims.get("p_die", 0)) > 0 or float(ts.death_prob) > 0.0
    )
    mutation_enabled = {
        "surf": bool(_indices(ts.mut_surf_idx)),
        "sec": bool(_indices(ts.mut_sec_idx)),
        "rec": bool(_indices(ts.mut_rec_idx)),
        "tf": bool(_indices(ts.mut_tf_idx)),
        "obs": bool(_indices(ts.mut_obs_idx)),
        "lifecycle": bool(_indices(ts.mut_lifecycle_idx)),
    }
    action_enabled = {
        head: bool(_indices(ts.mut_action_scale_idx.get(head)))
        for head in _ACTION_SCALE_HEADS
    }

    statuses: dict[str, tuple[str, str]] = {}
    statuses["PopulationState.pos"] = (
        ("included", f"boundary-aware {env.cfg.world.boundary} encoding")
        if dim > 0
        else ("disabled", "zero-dimensional world")
    )
    statuses["PopulationState.vel"] = (
        ("included", "scaled by resolved velocity cap")
        if dim > 0 and not bool(ts.stationary) and float(ts.velocity_cap) > 0.0
        else ("statically_elided", "velocity is structurally zero for this type")
    )
    statuses["PopulationState.cell_radius"] = (
        "statically_elided",
        "current environment initializes and inherits one invariant radius per type",
    )
    for name in ("alive",):
        statuses[f"PopulationState.{name}"] = ("reused", "alive mask")
    for name in ("alive_count", "alive_idx"):
        statuses[f"PopulationState.{name}"] = ("deliberately_omitted", "bookkeeping")
    for name in ("life_id", "clone_id", "parent_id"):
        statuses[f"PopulationState.{name}"] = ("deliberately_omitted", "raw identifier")
    statuses["PopulationState.division_elapsed"] = (
        ("included", "clipped readiness progress")
        if division_enabled and float(ts.min_division_time) > 0.0
        else (
            "statically_elided" if division_enabled else "disabled",
            "constant readiness or division mechanism disabled",
        )
    )
    statuses["PopulationState.death_elapsed"] = (
        ("included", "clipped refractory progress")
        if death_enabled and float(ts.min_death_time) > 0.0
        else (
            "statically_elided" if death_enabled else "disabled",
            "constant readiness or death mechanism disabled",
        )
    )
    for leaf, width in (
        ("surf", ts.L),
        ("sec", ts.P),
        ("rec_act", ts.R),
    ):
        statuses[f"AgentBiochem.{leaf}"] = (
            ("included", "identity concentration scale")
            if int(width) > 0
            else ("disabled", "zero-width biochemical group")
        )
    statuses["AgentBiochem.rec"] = (
        "reused",
        "existing TypeBuffers.rec tensor appended at the global-head boundary",
    )
    statuses["AgentBiochem.tf"] = (
        "reused",
        "already present in the existing value input",
    )
    for prefix in ("surf", "sec", "rec", "tf", "obs", "lifecycle"):
        for suffix in ("mask", "val"):
            statuses[f"MutationState.{prefix}_{suffix}"] = (
                ("included", f"configured {prefix} mutation targets only")
                if mutation_enabled[prefix]
                else ("disabled", f"{prefix} mutation group disabled")
            )
    statuses["PolicyMutationState.active"] = (
        "reused",
        "active gate in existing scalar policy-mutation feature",
    )
    statuses["PolicyMutationState.scale"] = (
        "reused",
        "existing scalar policy-mutation feature",
    )
    statuses["PolicyMutationState.seed"] = (
        "deliberately_omitted",
        "raw mutation seed is an identifier, not semantic geometry",
    )
    for head in _ACTION_SCALE_HEADS:
        for suffix in ("mask", "val"):
            statuses[f"ActionScaleMutationState.{head}_{suffix}"] = (
                ("included", f"configured {head} targets only")
                if action_enabled[head]
                else ("disabled", f"{head} action-scale mutation disabled")
            )

    return tuple(
        AgentCriticInventoryEntry(
            source=source,
            decision=_STATE_LEAF_DECISIONS[source],
            status=statuses[source][0],
            detail=statuses[source][1],
        )
        for source in sorted(_STATE_LEAF_DECISIONS)
    )


def build_agent_critic_feature_spec(
    env: Any,
    type_name: str,
) -> AgentCriticFeatureSpec:
    """Build the ordered compact-state contract for ``type_name``."""

    assert_complete_state_inventory()
    if type_name not in env.type_static:
        raise KeyError(f"Unknown agent type {type_name!r}.")
    ts = env.type_static[type_name]
    dim = int(ts.D)
    boundary = str(env.cfg.world.boundary)
    if boundary not in {"wrap", "reflect", "clamp"}:
        raise ValueError(f"Unsupported compact-state boundary {boundary!r}.")
    world_size = tuple(float(value) for value in env.world_static.size[:dim])
    if dim > 0 and (len(world_size) != dim or any(value <= 0.0 for value in world_size)):
        raise ValueError(
            f"Compact critic requires positive world sizes for all {dim} axes; "
            f"got {world_size}."
        )

    blocks: list[AgentCriticFeatureBlock] = []

    def add(
        name: str,
        source: str,
        width: int,
        transform: str,
        scale: Sequence[float] | float,
        units_source: str,
        indices: Sequence[int] = (),
    ) -> None:
        width = int(width)
        if width <= 0:
            return
        if isinstance(scale, (int, float)):
            scale_values = (float(scale),) * width
        else:
            scale_values = tuple(float(value) for value in scale)
        if len(scale_values) not in {1, width}:
            raise ValueError(
                f"Feature block {name!r} has width {width} but {len(scale_values)} scales."
            )
        blocks.append(
            AgentCriticFeatureBlock(
                name=name,
                source=source,
                width=width,
                transform=transform,
                scale=scale_values,
                units_source=units_source,
                indices=tuple(int(value) for value in indices),
            )
        )

    if dim > 0:
        if boundary == "wrap":
            add(
                "position",
                "PopulationState.pos",
                2 * dim,
                "per-axis [sin(2*pi*mod(x,L)/L), cos(2*pi*mod(x,L)/L)]",
                1.0,
                "world.size; environment coordinate order",
            )
        else:
            add(
                "position",
                "PopulationState.pos",
                dim,
                "2*clip(x,0,L)/L-1",
                1.0,
                "world.size; environment coordinate order",
            )
    if dim > 0 and not bool(ts.stationary) and float(ts.velocity_cap) > 0.0:
        add(
            "velocity",
            "PopulationState.vel",
            dim,
            "divide_by_static_scale",
            _positive_scale(ts.velocity_cap),
            "resolved per-type velocity cap",
        )
    division_enabled = bool(
        int(ts.action_dims.get("p_birth", 0)) > 0 or float(ts.prolif_prob) > 0.0
    )
    if division_enabled and float(ts.min_division_time) > 0.0:
        add(
            "division_progress",
            "PopulationState.division_elapsed",
            1,
            "clip(elapsed/threshold,0,1)",
            _positive_scale(ts.min_division_time),
            "resolved lifecycle threshold",
        )
    death_enabled = bool(
        int(ts.action_dims.get("p_die", 0)) > 0 or float(ts.death_prob) > 0.0
    )
    if death_enabled and float(ts.min_death_time) > 0.0:
        add(
            "death_progress",
            "PopulationState.death_elapsed",
            1,
            "clip(elapsed/threshold,0,1)",
            _positive_scale(ts.min_death_time),
            "resolved lifecycle threshold",
        )
    add(
        "surface_concentrations",
        "AgentBiochem.surf",
        int(ts.L),
        "identity",
        1.0,
        "no declared natural bound; simulator concentration dtype",
    )
    add(
        "secreted_concentrations",
        "AgentBiochem.sec",
        int(ts.P),
        "identity",
        1.0,
        "no declared natural bound; simulator concentration dtype",
    )
    add(
        "stored_receptor_activations",
        "AgentBiochem.rec_act",
        int(ts.R),
        "identity",
        1.0,
        "stored pre-action receptor activation",
    )

    mutation_groups = (
        ("surface_mutation", "surf", _indices(ts.mut_surf_idx), _bounded_mutation_scale(ts, "surf")),
        ("secreted_mutation", "sec", _indices(ts.mut_sec_idx), _bounded_mutation_scale(ts, "sec")),
        ("receptor_mutation", "rec", _indices(ts.mut_rec_idx), _bounded_mutation_scale(ts, "rec")),
        ("tf_mutation", "tf", _indices(ts.mut_tf_idx), _bounded_mutation_scale(ts, "tf")),
    )
    for block_name, prefix, selected, value_scale in mutation_groups:
        if not selected:
            continue
        width = len(selected)
        add(
            block_name,
            f"MutationState.{prefix}_mask+{prefix}_val",
            2 * width,
            "selected mask as 0/1, then selected value divided by static scale",
            (1.0,) * width + (value_scale,) * width,
            "configured mutation candidate indices and bounds",
            selected,
        )

    obs_selected = _indices(ts.mut_obs_idx)
    if obs_selected:
        obs_scales_all = jnp.asarray(ts.mut_obs_scale, dtype=jnp.float32)
        obs_scales = tuple(
            _positive_scale(float(obs_scales_all[index])) for index in obs_selected
        )
        add(
            "observation_mutation",
            "MutationState.obs_mask+obs_val",
            2 * len(obs_selected),
            "selected mask as 0/1, then selected persistent value divided by feature scale",
            (1.0,) * len(obs_selected) + obs_scales,
            "configured observation mutation feature scales",
            obs_selected,
        )
    lifecycle_selected = _indices(ts.mut_lifecycle_idx)
    if lifecycle_selected:
        add(
            "lifecycle_mutation",
            "MutationState.lifecycle_mask+lifecycle_val",
            2 * len(lifecycle_selected),
            "selected mask as 0/1, then selected pinned probability",
            1.0,
            "configured lifecycle action probabilities",
            lifecycle_selected,
        )
    for head in _ACTION_SCALE_HEADS:
        selected = _indices(ts.mut_action_scale_idx.get(head))
        if not selected:
            continue
        add(
            f"action_scale_mutation:{head}",
            f"ActionScaleMutationState.{head}_mask+{head}_val",
            2 * len(selected),
            "selected mask as 0/1, then selected multiplicative scale",
            1.0,
            "deterministic action-head order and configured target indices",
            selected,
        )

    max_interaction_range = (
        float(
            getattr(getattr(env, "_geometry_cache", None), "radius", 0.0)
            or (
                2.0
                * max(
                    float(other.cell_radius)
                    for other in env.type_static.values()
                )
                + float(getattr(env, "_adhesion_pad", 0.0))
            )
        )
        if dim > 0
        else 0.0
    )
    if dim > 0:
        add(
            "typed_contacts",
            "StepCache.geometry_{idx,mask,dx,d}",
            len(env.types) * (2 + dim),
            "for each type: count/max_population, mean_distance/max_interaction_range, mean_unit_direction",
            1.0,
            "shared physical contact geometry; env.types order",
        )

    geometry_cache = getattr(env, "_geometry_cache", None)
    geometry_mode = (
        "none"
        if dim == 0 or geometry_cache is None
        else ("dense" if bool(geometry_cache.use_dense) else "binned")
    )
    return AgentCriticFeatureSpec(
        type_name=type_name,
        boundary=boundary,
        world_dim=dim,
        axis_order=tuple(range(dim)),
        world_size=world_size,
        type_order=tuple(str(name) for name in env.types),
        type_max_populations=tuple(int(env.type_static[name].N) for name in env.types),
        blocks=tuple(blocks),
        inventory=_inventory_statuses(env, type_name),
        max_interaction_range=max_interaction_range,
        geometry_mode=geometry_mode,
        contact_semantics=(
            "distance <= focal_radius + neighbor_radius + adhesion_pad; "
            "self excluded; dead agents excluded; shared overflow semantics"
        ),
    )


def _selected_pair(
    mask: jnp.ndarray,
    value: jnp.ndarray,
    indices: tuple[int, ...],
    scales: tuple[float, ...],
) -> jnp.ndarray:
    idx = jnp.asarray(indices, dtype=jnp.int32)
    width = len(indices)
    selected_mask = mask[:, idx].astype(jnp.float32)
    selected_value = value[:, idx].astype(jnp.float32)
    value_scale = jnp.asarray(scales[width:], dtype=jnp.float32)
    selected_value = selected_value / value_scale[None, :]
    return jnp.concatenate((selected_mask, selected_value), axis=-1)


def _typed_contact_features(
    state: EnvState,
    spec: AgentCriticFeatureSpec,
    *,
    type_slice: tuple[int, int],
    global_type_ids: jnp.ndarray,
) -> jnp.ndarray:
    count = type_slice[1] - type_slice[0]
    dim = spec.world_dim
    if dim <= 0:
        return jnp.zeros((count, 0), dtype=jnp.float32)
    cache = state.cache
    if (
        cache is None
        or cache.geometry_idx is None
        or cache.geometry_mask is None
        or cache.geometry_dx is None
        or cache.geometry_d is None
    ):
        if spec.max_interaction_range <= 0.0:
            return jnp.zeros((count, spec.contact_width), dtype=jnp.float32)
        raise ValueError(
            "Compact agent-global critic requires shared pre-action contact "
            "geometry with indices, mask, displacement, and distance."
        )

    start, stop = type_slice
    idx = cache.geometry_idx[start:stop].astype(jnp.int32)
    mask = cache.geometry_mask[start:stop].astype(jnp.bool_)
    dx = cache.geometry_dx[start:stop].astype(jnp.float32)
    distance = cache.geometry_d[start:stop].astype(jnp.float32)
    neighbor_type = global_type_ids[idx]
    eps = jnp.asarray(1e-6, dtype=jnp.float32)
    safe_distance = jnp.maximum(distance, eps)
    unit = dx / safe_distance[..., None]
    blocks = []
    distance_scale = jnp.asarray(
        _positive_scale(spec.max_interaction_range), dtype=jnp.float32
    )
    for type_id, max_population in enumerate(spec.type_max_populations):
        member = mask & (neighbor_type == jnp.asarray(type_id, dtype=jnp.int32))
        member_f = member.astype(jnp.float32)
        raw_count = jnp.sum(member_f, axis=1)
        safe_count = jnp.maximum(raw_count, jnp.asarray(1.0, dtype=jnp.float32))
        mean_distance = jnp.sum(
            jnp.where(member, distance, jnp.zeros_like(distance)), axis=1
        ) / safe_count
        mean_direction = jnp.sum(
            jnp.where(member[..., None], unit, jnp.zeros_like(unit)), axis=1
        ) / safe_count[:, None]
        present = raw_count > 0.0
        mean_distance = jnp.where(present, mean_distance / distance_scale, 0.0)
        mean_direction = jnp.where(present[:, None], mean_direction, 0.0)
        normalized_count = raw_count / jnp.asarray(
            max(int(max_population), 1), dtype=jnp.float32
        )
        blocks.append(
            jnp.concatenate(
                (normalized_count[:, None], mean_distance[:, None], mean_direction),
                axis=-1,
            )
        )
    return jnp.concatenate(blocks, axis=-1)


def build_agent_critic_feature_packer(
    env: Any,
    spec: AgentCriticFeatureSpec,
    storage_dtype: jnp.dtype,
) -> Callable[[EnvState], jnp.ndarray]:
    """Return a pure packer producing one alive-masked ``[N,F]`` array."""

    if spec.type_name not in env.type_static:
        raise KeyError(f"Unknown agent type {spec.type_name!r}.")
    if spec.fingerprint != build_agent_critic_feature_spec(env, spec.type_name).fingerprint:
        raise ValueError(
            f"Agent-critic feature spec for {spec.type_name!r} does not match the environment."
        )
    dtype = jnp.dtype(storage_dtype)
    type_slice = tuple(int(value) for value in env._type_slices[spec.type_name])
    type_ids = []
    for type_id, name in enumerate(spec.type_order):
        type_ids.extend([type_id] * int(env.type_static[name].N))
    global_type_ids = jnp.asarray(type_ids, dtype=jnp.int32)
    size = jnp.asarray(spec.world_size, dtype=jnp.float32)

    def pack(state: EnvState) -> jnp.ndarray:
        pop = state.pops[spec.type_name]
        packed: list[jnp.ndarray] = []
        for block in spec.blocks:
            if block.name == "position":
                position = pop.pos.astype(jnp.float32)
                if spec.boundary == "wrap":
                    theta = (
                        jnp.asarray(2.0 * jnp.pi, dtype=jnp.float32)
                        * jnp.mod(position, size[None, :])
                        / size[None, :]
                    )
                    feature = jnp.stack((jnp.sin(theta), jnp.cos(theta)), axis=-1)
                    feature = feature.reshape((position.shape[0], 2 * spec.world_dim))
                else:
                    feature = 2.0 * jnp.clip(position, 0.0, size[None, :]) / size[None, :] - 1.0
            elif block.name == "velocity":
                scales = jnp.asarray(block.scale, dtype=jnp.float32)
                feature = pop.vel.astype(jnp.float32) / scales[None, :]
            elif block.name == "division_progress":
                feature = jnp.clip(
                    pop.division_elapsed.astype(jnp.float32) / float(block.scale[0]),
                    0.0,
                    1.0,
                )[:, None]
            elif block.name == "death_progress":
                feature = jnp.clip(
                    pop.death_elapsed.astype(jnp.float32) / float(block.scale[0]),
                    0.0,
                    1.0,
                )[:, None]
            elif block.name == "surface_concentrations":
                feature = pop.biochem.surf.astype(jnp.float32)
            elif block.name == "secreted_concentrations":
                feature = pop.biochem.sec.astype(jnp.float32)
            elif block.name == "stored_receptor_activations":
                feature = pop.biochem.rec_act.astype(jnp.float32)
            elif block.name in {
                "surface_mutation",
                "secreted_mutation",
                "receptor_mutation",
                "tf_mutation",
                "observation_mutation",
                "lifecycle_mutation",
            }:
                prefix = {
                    "surface_mutation": "surf",
                    "secreted_mutation": "sec",
                    "receptor_mutation": "rec",
                    "tf_mutation": "tf",
                    "observation_mutation": "obs",
                    "lifecycle_mutation": "lifecycle",
                }[block.name]
                feature = _selected_pair(
                    getattr(pop.mutation, f"{prefix}_mask"),
                    getattr(pop.mutation, f"{prefix}_val"),
                    block.indices,
                    block.scale,
                )
            elif block.name.startswith("action_scale_mutation:"):
                head = block.name.split(":", 1)[1]
                feature = _selected_pair(
                    getattr(pop.mutation.action_scale, f"{head}_mask"),
                    getattr(pop.mutation.action_scale, f"{head}_val"),
                    block.indices,
                    block.scale,
                )
            elif block.name == "typed_contacts":
                feature = _typed_contact_features(
                    state,
                    spec,
                    type_slice=type_slice,
                    global_type_ids=global_type_ids,
                )
            else:  # pragma: no cover - construction and packing are co-owned here.
                raise RuntimeError(f"Unknown compact critic feature block {block.name!r}.")
            if feature.shape != (pop.alive.shape[0], block.width):
                raise ValueError(
                    f"Compact feature {block.name!r} produced {feature.shape}; "
                    f"expected {(pop.alive.shape[0], block.width)}."
                )
            packed.append(feature)

        if packed:
            extras = jnp.concatenate(packed, axis=-1)
        else:
            extras = jnp.zeros((pop.alive.shape[0], 0), dtype=jnp.float32)
        extras = jnp.where(
            pop.alive.astype(jnp.bool_)[:, None],
            extras,
            jnp.zeros_like(extras),
        )
        return extras.astype(dtype)

    return pack


def estimate_agent_critic_resources(
    spec: AgentCriticFeatureSpec,
    *,
    horizon: int,
    num_envs: int,
    num_agents: int,
    storage_dtype: jnp.dtype,
    receptor_dim: int,
    first_hidden_width: int,
    alive_samples: int | None = None,
    geometry_cache_delta_bytes: int = 0,
) -> dict[str, Any]:
    """Return the reviewed rollout-byte and first-layer-MAC estimates."""

    for name, value in (
        ("horizon", horizon),
        ("num_envs", num_envs),
        ("num_agents", num_agents),
        ("first_hidden_width", first_hidden_width),
    ):
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive, got {value!r}.")
    if int(receptor_dim) < 0:
        raise ValueError(f"receptor_dim must be non-negative, got {receptor_dim!r}.")
    if alive_samples is not None and int(alive_samples) < 0:
        raise ValueError(
            f"alive_samples must be non-negative, got {alive_samples!r}."
        )
    if int(geometry_cache_delta_bytes) < 0:
        raise ValueError(
            "geometry_cache_delta_bytes must be non-negative, got "
            f"{geometry_cache_delta_bytes!r}."
        )
    itemsize = int(jnp.dtype(storage_dtype).itemsize)
    extras_bytes = (
        int(horizon) * int(num_envs) * int(num_agents) * spec.width * itemsize
    )
    sample_count = (
        int(alive_samples)
        if alive_samples is not None
        else int(horizon) * int(num_envs) * int(num_agents)
    )
    added_input_width = int(receptor_dim) + spec.width + 1
    return {
        "type_name": spec.type_name,
        "feature_width": spec.width,
        "receptor_reuse_width": int(receptor_dim),
        "time_to_go_width": 1,
        "added_global_head_input_width": added_input_width,
        "storage_dtype": str(jnp.dtype(storage_dtype)),
        "storage_itemsize": itemsize,
        "rollout_extras_bytes": extras_bytes,
        "receptor_rollout_increment_bytes": 0,
        "time_to_go_rollout_increment_bytes": 0,
        "geometry_cache_delta_bytes": int(geometry_cache_delta_bytes),
        "estimated_added_first_layer_macs": (
            sample_count * int(first_hidden_width) * added_input_width
        ),
        "spec_fingerprint": spec.fingerprint,
    }


__all__ = [
    "AgentCriticFeatureBlock",
    "AgentCriticFeatureSpec",
    "AgentCriticInventoryEntry",
    "assert_complete_state_inventory",
    "build_agent_critic_feature_packer",
    "build_agent_critic_feature_spec",
    "estimate_agent_critic_resources",
]
