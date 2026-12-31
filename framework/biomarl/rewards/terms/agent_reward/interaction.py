# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping

import jax.nn as jnn
import jax.numpy as jnp

from biomarl.envs.core.exogenous import compute_surface_density, gaussian_kernel1d

from ..common import resolve_mapping, term_types, term_weight


_GROUP_MAP = {
    "surface": ("surface_names", "surf"),
    "secreted": ("secreted_names", "sec"),
    "receptor": ("receptor_names", "rec"),
    "receptors": ("receptor_names", "rec"),
}
_GROUP_SEARCH_ORDER = ("surface", "secreted", "receptor")


def _get_term_attr(term, name):
    if hasattr(term, name):
        return getattr(term, name)
    if isinstance(term, Mapping):
        return term.get(name)
    return None


def _resolve_state_spec(term, key: str, type_name: str, *, require: bool):
    cfg = _get_term_attr(term, key)
    if cfg is None:
        if require:
            raise ValueError(f"{key} reward requires {key} configuration")
        return None
    if not isinstance(cfg, Mapping):
        raise ValueError(f"{key} reward requires {key} to be a mapping")
    species_cfg = cfg.get("species")
    group_cfg = cfg.get("group") or cfg.get("species_group")
    threshold_cfg = cfg.get("threshold", 1.0)
    species = resolve_mapping(species_cfg, type_name, default=None)
    if species is None:
        if require:
            raise ValueError(f"{key} reward requires species for type '{type_name}'")
        return None
    group = resolve_mapping(group_cfg, type_name, default=None)
    threshold = resolve_mapping(threshold_cfg, type_name, default=1.0)
    return {"species": species, "group": group, "threshold": float(threshold)}


def _state_beta(term, type_name: str) -> float:
    beta_cfg = _get_term_attr(term, "beta")
    beta = resolve_mapping(beta_cfg, type_name, default=1.0)
    if beta is None:
        beta = 1.0
    beta = float(beta)
    if beta < 0.0:
        raise ValueError(f"state reward beta must be non-negative for type '{type_name}'")
    return beta


def _lookup_expression(signals, type_name: str, species: str, group: str | None):
    if group is not None:
        key = str(group).lower()
        if key not in _GROUP_MAP:
            raise ValueError(
                f"state reward requires species_group in {sorted(_GROUP_MAP.keys())}, got '{group}'"
            )
        names_key, attr_name = _GROUP_MAP[key]
        names = signals.get(names_key, {}).get(type_name, ())
        if species not in names:
            raise ValueError(f"Unknown {key} species '{species}' for type '{type_name}'")
        biochem = signals.get("biochem", {}).get(type_name)
        data = getattr(biochem, attr_name, None) if biochem is not None else None
        if data is None:
            raise KeyError(f"Missing '{attr_name}' biochem signals for type '{type_name}'")
        idx = names.index(species)
        if idx >= data.shape[1]:
            raise ValueError(f"Species index out of range for '{species}' in type '{type_name}'")
        return data[:, idx]

    matches = []
    for key in _GROUP_SEARCH_ORDER:
        names_key, attr_name = _GROUP_MAP[key]
        names = signals.get(names_key, {}).get(type_name, ())
        if species not in names:
            continue
        biochem = signals.get("biochem", {}).get(type_name)
        data = getattr(biochem, attr_name, None) if biochem is not None else None
        if data is None:
            continue
        idx = names.index(species)
        matches.append((key, data, idx))

    if not matches:
        raise ValueError(f"Unknown species '{species}' for type '{type_name}'")
    if len(matches) > 1:
        groups = ", ".join(m[0] for m in matches)
        raise ValueError(
            f"Species '{species}' is ambiguous for type '{type_name}' (found in {groups}); "
            "specify species_group"
        )
    _key, data, idx = matches[0]
    return data[:, idx]


def _state_levels(signals, type_name: str, term, *, require: bool):
    spec_a = _resolve_state_spec(term, "state_a", type_name, require=require)
    spec_b = _resolve_state_spec(term, "state_b", type_name, require=require)
    if spec_a is None or spec_b is None:
        return None
    expr_a = _lookup_expression(signals, type_name, spec_a["species"], spec_a["group"])
    expr_b = _lookup_expression(signals, type_name, spec_b["species"], spec_b["group"])
    thresh_a = max(float(spec_a["threshold"]), 1e-6)
    thresh_b = max(float(spec_b["threshold"]), 1e-6)
    a_level = jnp.asarray(expr_a, dtype=jnp.float32) / jnp.asarray(thresh_a, dtype=jnp.float32)
    b_level = jnp.asarray(expr_b, dtype=jnp.float32) / jnp.asarray(thresh_b, dtype=jnp.float32)
    return a_level, b_level


def _state_responsibility_from_levels(a_level, b_level, *, beta: float = 1.0):
    logits = jnp.stack([a_level, b_level], axis=-1) * jnp.asarray(beta, dtype=jnp.float32)
    return jnn.softmax(logits, axis=-1)


def _all_to_all_same_responsibility(responsibility, responsibility_global, alive_global, self_indices):
    """Return same-state similarity sums and neighbor counts for all-to-all fallback."""
    alive_f = jnp.asarray(alive_global, dtype=jnp.float32)
    resp_sum = jnp.sum(responsibility_global * alive_f[:, None], axis=0)
    self_alive = alive_f[self_indices]
    self_resp = responsibility_global[self_indices]
    same = jnp.sum(responsibility * (resp_sum[None, :] - self_resp * self_alive[:, None]), axis=-1)
    total = jnp.maximum(jnp.sum(alive_f) - self_alive, 0.0)
    return same, total


def proximity_kernel_reward(actor_pos, target_pos, actor_alive, target_alive, radius, world_size=None):
    """Exponential-distance proximity reward to the nearest live target."""
    if actor_pos.shape[1] == 0 or target_pos.shape[0] == 0:
        return jnp.zeros((actor_pos.shape[0],), dtype=jnp.float32)
    radius_safe = jnp.asarray(max(float(radius), 1e-6), dtype=actor_pos.dtype)
    diffs = actor_pos[:, None, :] - target_pos[None, :, :]
    if world_size is not None:
        size = jnp.asarray(world_size, dtype=actor_pos.dtype)
        safe_size = jnp.maximum(size, jnp.asarray(1e-6, dtype=actor_pos.dtype))
        diffs = jnp.mod(diffs + 0.5 * safe_size, safe_size) - 0.5 * safe_size
    dist2 = jnp.sum(diffs * diffs, axis=-1)
    eps2 = jnp.asarray(1e-12, dtype=actor_pos.dtype)
    dist = jnp.where(dist2 > 0.0, jnp.sqrt(jnp.maximum(dist2, eps2)), 0.0)
    kernel = jnp.exp(-dist / radius_safe)
    mask = (actor_alive[:, None] & target_alive[None, :]).astype(kernel.dtype)
    kernel = kernel * mask
    reward = jnp.max(kernel, axis=1)
    return reward.astype(jnp.float32)


def _pairwise_exp_kernel_mean(
    actor_pos,
    source_pos,
    actor_alive,
    source_alive,
    radius,
    *,
    world_size=None,
    exclude_self=False,
    actor_cell_radius=None,
    source_cell_radius=None,
):
    """Mean exp-distance kernel from each actor to alive source agents.

    When cell radii are supplied, distances inside contact are treated as zero
    effective distance so same-type attraction does not reward extra overlap.
    """
    if actor_pos.shape[1] == 0 or source_pos.shape[0] == 0:
        return jnp.zeros((actor_pos.shape[0],), dtype=jnp.float32)
    radius_safe = jnp.asarray(max(float(radius), 1e-6), dtype=actor_pos.dtype)
    diffs = actor_pos[:, None, :] - source_pos[None, :, :]
    if world_size is not None:
        size = jnp.asarray(world_size, dtype=actor_pos.dtype)
        safe_size = jnp.maximum(size, jnp.asarray(1e-6, dtype=actor_pos.dtype))
        diffs = jnp.mod(diffs + 0.5 * safe_size, safe_size) - 0.5 * safe_size
    dist2 = jnp.sum(diffs * diffs, axis=-1)
    dist = jnp.sqrt(jnp.maximum(dist2, jnp.asarray(1e-12, dtype=actor_pos.dtype)))
    if actor_cell_radius is not None and source_cell_radius is not None:
        actor_r = jnp.asarray(actor_cell_radius, dtype=actor_pos.dtype).reshape((-1,))
        source_r = jnp.asarray(source_cell_radius, dtype=actor_pos.dtype).reshape((-1,))
        contact_dead_zone = actor_r[:, None] + source_r[None, :]
        dist = jnp.maximum(dist - contact_dead_zone, jnp.asarray(0.0, dtype=dist.dtype))
    kernel = jnp.exp(-dist / radius_safe)
    mask = (actor_alive[:, None] & source_alive[None, :]).astype(kernel.dtype)
    if exclude_self:
        self_mask = jnp.eye(actor_pos.shape[0], source_pos.shape[0], dtype=bool)
        mask = mask * (~self_mask).astype(kernel.dtype)
    numer = jnp.sum(kernel * mask, axis=1)
    denom = jnp.maximum(jnp.sum(mask, axis=1), jnp.asarray(1.0, dtype=kernel.dtype))
    return (numer / denom).astype(jnp.float32)


def proximity_term(term, signals, types):
    weight = term_weight(term)
    target_type = _get_term_attr(term, "target_type")
    if target_type is None:
        raise ValueError("Proximity reward requires target_type")
    if target_type not in signals.get("pos", {}):
        raise KeyError(f"Missing position signals for target_type '{target_type}'")
    tgt_pos = signals["pos"][target_type]
    tgt_alive = jnp.asarray(signals["alive"][target_type], dtype=jnp.bool_)
    radius = float(_get_term_attr(term, "radius") or 1.0)
    use_periodic = bool(_get_term_attr(term, "periodic"))
    world_size = None
    if use_periodic:
        world_size_tuple = tuple(signals.get("world_size", ()))
        if len(world_size_tuple) < tgt_pos.shape[1]:
            raise KeyError("proximity periodic reward requires world_size signal")
        world_size = jnp.asarray(world_size_tuple[: tgt_pos.shape[1]], dtype=tgt_pos.dtype)
    outputs = []
    for t in term_types(term, types):
        if t not in signals.get("pos", {}):
            continue
        act_pos = signals["pos"][t]
        act_alive = jnp.asarray(signals["alive"][t], dtype=jnp.bool_)
        rewards = weight * proximity_kernel_reward(
            act_pos,
            tgt_pos,
            act_alive,
            tgt_alive,
            radius,
            world_size=world_size,
        )
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def homotypic_aggregation_term(term, signals, types):
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    if len(selected_types) < 2:
        raise ValueError("homotypic_aggregation reward requires at least two configured types")

    same_radius_cfg = _get_term_attr(term, "same_radius")
    if same_radius_cfg is None:
        same_radius_cfg = _get_term_attr(term, "radius")
    different_radius_cfg = _get_term_attr(term, "different_radius")
    if different_radius_cfg is None:
        different_radius_cfg = same_radius_cfg
    if same_radius_cfg is None or different_radius_cfg is None:
        raise ValueError("homotypic_aggregation reward requires radius or same_radius/different_radius")

    heterotypic_weight_cfg = _get_term_attr(term, "heterotypic_weight")
    heterotypic_weight = jnp.asarray(
        1.0 if heterotypic_weight_cfg is None else heterotypic_weight_cfg,
        dtype=jnp.float32,
    )
    use_periodic = bool(_get_term_attr(term, "periodic"))
    world_size = None
    if use_periodic:
        world_size_tuple = tuple(signals.get("world_size", ()))
        first_type = selected_types[0]
        dim = signals["pos"][first_type].shape[1]
        if len(world_size_tuple) < dim:
            raise KeyError("homotypic_aggregation periodic reward requires world_size signal")
        world_size = jnp.asarray(world_size_tuple[:dim], dtype=jnp.float32)

    outputs = []
    for t in selected_types:
        if t not in signals.get("pos", {}):
            continue
        actor_pos = jnp.asarray(signals["pos"][t], dtype=jnp.float32)
        actor_alive = jnp.asarray(signals["alive"][t], dtype=jnp.bool_)
        actor_cell_radius = signals.get("cell_radius", {}).get(t)
        same_radius = resolve_mapping(same_radius_cfg, t, default=None)
        different_radius = resolve_mapping(different_radius_cfg, t, default=None)
        if same_radius is None or different_radius is None:
            raise ValueError(f"homotypic_aggregation reward requires radii for type '{t}'")
        same_score = _pairwise_exp_kernel_mean(
            actor_pos,
            actor_pos,
            actor_alive,
            actor_alive,
            float(same_radius),
            world_size=world_size,
            exclude_self=True,
            actor_cell_radius=actor_cell_radius,
            source_cell_radius=actor_cell_radius,
        )
        other_pos_parts = []
        other_alive_parts = []
        other_cell_radius_parts = []
        for other in selected_types:
            if other == t or other not in signals.get("pos", {}):
                continue
            other_pos_parts.append(jnp.asarray(signals["pos"][other], dtype=jnp.float32))
            other_alive_parts.append(jnp.asarray(signals["alive"][other], dtype=jnp.bool_))
            other_cell_radius = signals.get("cell_radius", {}).get(other)
            if other_cell_radius is not None:
                other_cell_radius_parts.append(jnp.asarray(other_cell_radius, dtype=jnp.float32))
        if other_pos_parts:
            other_pos = jnp.concatenate(other_pos_parts, axis=0)
            other_alive = jnp.concatenate(other_alive_parts, axis=0)
            other_cell_radius = (
                jnp.concatenate(other_cell_radius_parts, axis=0)
                if len(other_cell_radius_parts) == len(other_pos_parts)
                else None
            )
            hetero_score = _pairwise_exp_kernel_mean(
                actor_pos,
                other_pos,
                actor_alive,
                other_alive,
                float(different_radius),
                world_size=world_size,
                exclude_self=False,
                actor_cell_radius=actor_cell_radius,
                source_cell_radius=other_cell_radius,
            )
        else:
            hetero_score = jnp.zeros_like(same_score)

        rewards = weight * (same_score - heterotypic_weight * hetero_score)
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        rewards = rewards * jnp.asarray(alive_prev, dtype=rewards.dtype)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def _compatible_pair_map(term, selected_types):
    raw_pairs = _get_term_attr(term, "compatible_pairs")
    if raw_pairs is None:
        raise ValueError("paired_aggregation reward requires compatible_pairs")
    allow_unpaired_types = bool(_get_term_attr(term, "allow_unpaired_types") or False)
    selected_set = set(selected_types)
    compatible = {type_name: [] for type_name in selected_types}
    for raw_pair in raw_pairs:
        pair = list(raw_pair)
        if len(pair) != 2:
            raise ValueError("paired_aggregation compatible_pairs entries must contain two types")
        left, right = str(pair[0]), str(pair[1])
        if left == right:
            raise ValueError("paired_aggregation compatible_pairs cannot pair a type with itself")
        if left not in selected_set or right not in selected_set:
            raise ValueError("paired_aggregation compatible_pairs must reference configured types")
        compatible[left].append(right)
        compatible[right].append(left)
    missing = [type_name for type_name, partners in compatible.items() if not partners]
    if missing and not allow_unpaired_types:
        missing_text = ", ".join(missing)
        raise ValueError(f"paired_aggregation compatible_pairs missing configured types: {missing_text}")
    return {type_name: tuple(dict.fromkeys(partners)) for type_name, partners in compatible.items()}


def _concat_source_parts(signals, source_types):
    pos_parts = []
    alive_parts = []
    cell_radius_parts = []
    for source_type in source_types:
        if source_type not in signals.get("pos", {}):
            continue
        pos_parts.append(jnp.asarray(signals["pos"][source_type], dtype=jnp.float32))
        alive_parts.append(jnp.asarray(signals["alive"][source_type], dtype=jnp.bool_))
        source_cell_radius = signals.get("cell_radius", {}).get(source_type)
        if source_cell_radius is not None:
            cell_radius_parts.append(jnp.asarray(source_cell_radius, dtype=jnp.float32))
    if not pos_parts:
        return None, None, None
    source_pos = jnp.concatenate(pos_parts, axis=0)
    source_alive = jnp.concatenate(alive_parts, axis=0)
    source_cell_radius = (
        jnp.concatenate(cell_radius_parts, axis=0)
        if len(cell_radius_parts) == len(pos_parts)
        else None
    )
    return source_pos, source_alive, source_cell_radius


def _paired_aggregation_type_score(term, signals, selected_types, compatible_map, type_name, world_size):
    if type_name not in signals.get("pos", {}):
        raise KeyError(f"paired_aggregation reward missing position signals for type '{type_name}'")
    if type_name not in signals.get("alive", {}):
        raise KeyError(f"paired_aggregation reward missing alive signals for type '{type_name}'")

    same_radius_cfg = _get_term_attr(term, "same_radius")
    if same_radius_cfg is None:
        same_radius_cfg = _get_term_attr(term, "radius")
    different_radius_cfg = _get_term_attr(term, "different_radius")
    if different_radius_cfg is None:
        different_radius_cfg = same_radius_cfg
    same_radius = resolve_mapping(same_radius_cfg, type_name, default=None)
    different_radius = resolve_mapping(different_radius_cfg, type_name, default=None)
    if same_radius is None or different_radius is None:
        raise ValueError(f"paired_aggregation reward requires radii for type '{type_name}'")

    actor_pos = jnp.asarray(signals["pos"][type_name], dtype=jnp.float32)
    actor_alive = jnp.asarray(signals["alive"][type_name], dtype=jnp.bool_)
    actor_cell_radius = signals.get("cell_radius", {}).get(type_name)

    compatible_types = tuple(compatible_map[type_name])
    compatible_set = set(compatible_types)
    incompatible_types = tuple(
        other for other in selected_types if other != type_name and other not in compatible_set
    )

    source_pos, source_alive, source_cell_radius = _concat_source_parts(signals, compatible_types)
    if source_pos is None:
        positive_score = jnp.zeros((actor_pos.shape[0],), dtype=jnp.float32)
    else:
        positive_score = _pairwise_exp_kernel_mean(
            actor_pos,
            source_pos,
            actor_alive,
            source_alive,
            float(same_radius),
            world_size=world_size,
            exclude_self=False,
            actor_cell_radius=actor_cell_radius,
            source_cell_radius=source_cell_radius,
        )

    source_pos, source_alive, source_cell_radius = _concat_source_parts(signals, incompatible_types)
    if source_pos is None:
        negative_score = jnp.zeros_like(positive_score)
    else:
        negative_score = _pairwise_exp_kernel_mean(
            actor_pos,
            source_pos,
            actor_alive,
            source_alive,
            float(different_radius),
            world_size=world_size,
            exclude_self=False,
            actor_cell_radius=actor_cell_radius,
            source_cell_radius=source_cell_radius,
        )
    return positive_score, negative_score


def paired_aggregation_term(term, signals, types):
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    if len(selected_types) < 2:
        raise ValueError("paired_aggregation reward requires at least two configured types")
    compatible_map = _compatible_pair_map(term, selected_types)

    use_periodic = bool(_get_term_attr(term, "periodic"))
    world_size = None
    if use_periodic:
        world_size_tuple = tuple(signals.get("world_size", ()))
        first_type = selected_types[0]
        dim = signals["pos"][first_type].shape[1]
        if len(world_size_tuple) < dim:
            raise KeyError("paired_aggregation periodic reward requires world_size signal")
        world_size = jnp.asarray(world_size_tuple[:dim], dtype=jnp.float32)

    heterotypic_weight_cfg = _get_term_attr(term, "heterotypic_weight")
    heterotypic_weight = jnp.asarray(
        1.0 if heterotypic_weight_cfg is None else heterotypic_weight_cfg,
        dtype=jnp.float32,
    )
    outputs = []
    for type_name in selected_types:
        positive_score, negative_score = _paired_aggregation_type_score(
            term,
            signals,
            selected_types,
            compatible_map,
            type_name,
            world_size,
        )
        rewards = weight * (positive_score - heterotypic_weight * negative_score)
        alive_prev = signals.get("alive_prev", {}).get(type_name)
        if alive_prev is None:
            alive_prev = signals["alive"][type_name]
        rewards = rewards * jnp.asarray(alive_prev, dtype=rewards.dtype)
        outputs.append((signals["agent_names"][type_name], rewards))
    return outputs


def quorum_term(term, signals, types):
    weight = term_weight(term)
    outputs = []
    for t in term_types(term, types):
        cnt = signals["contact_count"][t]
        rewards = weight * cnt
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def _normalize_type_names(raw_types):
    if raw_types is None:
        return None
    if isinstance(raw_types, str):
        return [raw_types]
    try:
        return list(raw_types)
    except TypeError:
        return [raw_types]


def _resolve_world_geometry(signals):
    world_dim = signals.get("world_dim")
    if world_dim is None:
        pos_map = signals.get("pos", {})
        if not pos_map:
            raise ValueError("local_density reward requires position signals")
        first_pos = next(iter(pos_map.values()))
        world_dim = int(first_pos.shape[1]) if first_pos.ndim == 2 else 0
    world_dim = int(world_dim)
    if world_dim not in (1, 2):
        raise ValueError("local_density reward requires spatial world with dim 1 or 2")

    world_grid = signals.get("world_grid")
    if world_grid is None:
        fields = signals.get("fields")
        if fields is None:
            raise ValueError("local_density reward requires world_grid signals")
        if world_dim == 1:
            world_grid = (int(fields.shape[1]),)
        else:
            world_grid = (int(fields.shape[1]), int(fields.shape[2]))
    world_grid = tuple(int(g) for g in world_grid[:world_dim])
    if len(world_grid) != world_dim or any(g <= 0 for g in world_grid):
        raise ValueError("local_density reward requires positive world_grid dimensions")

    world_size = signals.get("world_size")
    if world_size is None:
        raise ValueError("local_density reward requires world_size signals")
    world_size = tuple(float(s) for s in world_size[:world_dim])
    if len(world_size) != world_dim or any(s <= 0.0 for s in world_size):
        raise ValueError("local_density reward requires positive world_size dimensions")
    return world_dim, world_grid, world_size


def _grid_over_size(world_grid, world_size, world_dim):
    return tuple(
        float(world_grid[i]) / max(float(world_size[i]), 1e-6)
        for i in range(world_dim)
    )


def _sample_density_at_positions(density_map, positions, world_dim, world_grid, grid_over_size):
    scale = jnp.asarray(grid_over_size[:world_dim], dtype=positions.dtype)
    if world_dim == 1:
        width = world_grid[0]
        ix = jnp.floor(positions[:, 0] * scale[0]).astype(jnp.int32) % width
        return density_map[ix]
    height, width = world_grid
    iy = jnp.floor(positions[:, 0] * scale[0]).astype(jnp.int32) % height
    ix = jnp.floor(positions[:, 1] * scale[1]).astype(jnp.int32) % width
    return density_map[iy, ix]


def local_density_term(term, signals, types):
    weight = term_weight(term)
    target_types = list(term_types(term, types))
    if not target_types:
        return []

    source_types_cfg = _get_term_attr(term, "source_types")
    source_types = _normalize_type_names(source_types_cfg)
    if not source_types:
        source_types = list(target_types)
    for source_type in source_types:
        if source_type not in types:
            raise KeyError(f"local_density reward includes unknown source type '{source_type}'")
        if source_type not in signals.get("pos", {}):
            raise KeyError(f"local_density reward missing position signals for source type '{source_type}'")
        if source_type not in signals.get("alive", {}):
            raise KeyError(f"local_density reward missing alive signals for source type '{source_type}'")

    kernel = _get_term_attr(term, "kernel")
    kernel_name = "gaussian" if kernel is None else str(kernel).lower()
    if kernel_name != "gaussian":
        raise ValueError(f"local_density reward only supports gaussian kernel, got '{kernel}'")

    radius_cfg = _get_term_attr(term, "radius")
    if radius_cfg is None:
        raise ValueError("local_density reward requires radius")

    target_cfg = _get_term_attr(term, "target")
    if target_cfg is None:
        raise ValueError("local_density reward requires target density")

    permissivity_cfg = _get_term_attr(term, "permissivity")
    if permissivity_cfg is None:
        permissivity_cfg = _get_term_attr(term, "sensitivity")
    include_self_cfg = _get_term_attr(term, "include_self")
    include_self = bool(include_self_cfg) if include_self_cfg is not None else True

    world_dim, world_grid, world_size = _resolve_world_geometry(signals)
    grid_over_size = _grid_over_size(world_grid, world_size, world_dim)

    source_pos_parts = [
        jnp.asarray(signals["pos"][source_type], dtype=jnp.float32)
        for source_type in source_types
    ]
    source_alive_parts = [
        jnp.asarray(signals["alive"][source_type], dtype=jnp.bool_)
        for source_type in source_types
    ]
    source_pos = (
        jnp.concatenate(source_pos_parts, axis=0)
        if source_pos_parts
        else jnp.zeros((0, world_dim), dtype=jnp.float32)
    )
    source_alive = (
        jnp.concatenate(source_alive_parts, axis=0)
        if source_alive_parts
        else jnp.zeros((0,), dtype=jnp.bool_)
    )
    source_values = jnp.ones((source_pos.shape[0], 1), dtype=jnp.float32)

    density_cache = {}
    outputs = []
    for target_type in target_types:
        if target_type not in signals.get("pos", {}):
            raise KeyError(f"local_density reward missing position signals for type '{target_type}'")

        radius_val = resolve_mapping(radius_cfg, target_type, default=None)
        if radius_val is None:
            raise ValueError(f"local_density reward requires radius for type '{target_type}'")
        radius = float(radius_val)
        if radius <= 0.0:
            raise ValueError(f"local_density reward radius must be > 0 for type '{target_type}'")

        cache_key = radius
        if cache_key not in density_cache:
            if world_dim == 1:
                cell_length = world_size[0] / world_grid[0]
                safe_cell_length = max(float(cell_length), 1e-6)
                sigma = radius / safe_cell_length
                kernel_y = gaussian_kernel1d(sigma, normalize=True, dtype=jnp.float32)
                kernel_x = None
                center_weight = kernel_y[kernel_y.shape[0] // 2]
                cell_measure = safe_cell_length
            else:
                cell_y = world_size[0] / world_grid[0]
                cell_x = world_size[1] / world_grid[1]
                safe_cell_y = max(float(cell_y), 1e-6)
                safe_cell_x = max(float(cell_x), 1e-6)
                sigma_y = radius / safe_cell_y
                sigma_x = radius / safe_cell_x
                kernel_y = gaussian_kernel1d(sigma_y, normalize=True, dtype=jnp.float32)
                kernel_x = gaussian_kernel1d(sigma_x, normalize=True, dtype=jnp.float32)
                center_weight = (
                    kernel_y[kernel_y.shape[0] // 2]
                    * kernel_x[kernel_x.shape[0] // 2]
                )
                cell_measure = safe_cell_y * safe_cell_x

            density_field = compute_surface_density(
                source_pos,
                source_alive,
                source_values,
                world_dim=world_dim,
                grid=world_grid,
                size=world_size,
                kernel_y=kernel_y,
                kernel_x=kernel_x,
                grid_over_size=grid_over_size,
            )
            density_map = density_field[0] / jnp.asarray(cell_measure, dtype=jnp.float32)
            self_contribution = center_weight / jnp.asarray(cell_measure, dtype=jnp.float32)
            density_cache[cache_key] = (
                jnp.asarray(density_map, dtype=jnp.float32),
                jnp.asarray(self_contribution, dtype=jnp.float32),
            )

        density_map, self_contribution = density_cache[cache_key]
        positions = jnp.asarray(signals["pos"][target_type], dtype=jnp.float32)
        local_density = _sample_density_at_positions(
            density_map,
            positions,
            world_dim,
            world_grid,
            grid_over_size,
        )

        if not include_self and target_type in source_types:
            alive_mask = jnp.asarray(signals["alive"][target_type], dtype=jnp.float32)
            local_density = jnp.maximum(local_density - self_contribution * alive_mask, 0.0)

        target_density = resolve_mapping(target_cfg, target_type, default=None)
        if target_density is None:
            raise ValueError(f"local_density reward requires target density for type '{target_type}'")
        permissivity = resolve_mapping(permissivity_cfg, target_type, default=1.0)
        permissivity = max(float(permissivity), 1e-6)

        rewards = weight * jnp.exp(
            -jnp.abs(local_density - jnp.asarray(float(target_density), dtype=jnp.float32))
            / jnp.asarray(permissivity, dtype=jnp.float32)
        )
        alive_prev = signals.get("alive_prev", {}).get(target_type)
        if alive_prev is None:
            alive_prev = signals["alive"][target_type]
        rewards = rewards * jnp.asarray(alive_prev, dtype=rewards.dtype)
        outputs.append((signals["agent_names"][target_type], rewards))

    return outputs


def _density_map_for_types(
    signals,
    source_types,
    *,
    radius: float,
    world_dim: int,
    world_grid,
    world_size,
    grid_over_size,
):
    source_pos_parts = [
        jnp.asarray(signals["pos"][source_type], dtype=jnp.float32)
        for source_type in source_types
    ]
    source_alive_parts = [
        jnp.asarray(signals["alive"][source_type], dtype=jnp.bool_)
        for source_type in source_types
    ]
    source_pos = (
        jnp.concatenate(source_pos_parts, axis=0)
        if source_pos_parts
        else jnp.zeros((0, world_dim), dtype=jnp.float32)
    )
    source_alive = (
        jnp.concatenate(source_alive_parts, axis=0)
        if source_alive_parts
        else jnp.zeros((0,), dtype=jnp.bool_)
    )
    source_values = jnp.ones((source_pos.shape[0], 1), dtype=jnp.float32)

    if world_dim == 1:
        cell_length = world_size[0] / world_grid[0]
        safe_cell_length = max(float(cell_length), 1e-6)
        sigma = radius / safe_cell_length
        kernel_y = gaussian_kernel1d(sigma, normalize=True, dtype=jnp.float32)
        kernel_x = None
        center_weight = kernel_y[kernel_y.shape[0] // 2]
    else:
        cell_y = world_size[0] / world_grid[0]
        cell_x = world_size[1] / world_grid[1]
        safe_cell_y = max(float(cell_y), 1e-6)
        safe_cell_x = max(float(cell_x), 1e-6)
        sigma_y = radius / safe_cell_y
        sigma_x = radius / safe_cell_x
        kernel_y = gaussian_kernel1d(sigma_y, normalize=True, dtype=jnp.float32)
        kernel_x = gaussian_kernel1d(sigma_x, normalize=True, dtype=jnp.float32)
        center_weight = kernel_y[kernel_y.shape[0] // 2] * kernel_x[kernel_x.shape[0] // 2]

    density_field = compute_surface_density(
        source_pos,
        source_alive,
        source_values,
        world_dim=world_dim,
        grid=world_grid,
        size=world_size,
        kernel_y=kernel_y,
        kernel_x=kernel_x,
        grid_over_size=grid_over_size,
    )
    return jnp.asarray(density_field[0], dtype=jnp.float32), jnp.asarray(center_weight, dtype=jnp.float32)


def local_density_ratio_term(term, signals, types):
    weight = term_weight(term)
    numerator_types = _normalize_type_names(_get_term_attr(term, "numerator_types")) or []
    denominator_types = _normalize_type_names(_get_term_attr(term, "denominator_types")) or []
    if not numerator_types:
        raise ValueError("local_density_ratio reward requires numerator_types")
    if not denominator_types:
        raise ValueError("local_density_ratio reward requires denominator_types")
    for source_type in list(dict.fromkeys([*numerator_types, *denominator_types])):
        if source_type not in types:
            raise KeyError(f"local_density_ratio reward includes unknown source type '{source_type}'")
        if source_type not in signals.get("pos", {}):
            raise KeyError(f"local_density_ratio reward missing position signals for source type '{source_type}'")
        if source_type not in signals.get("alive", {}):
            raise KeyError(f"local_density_ratio reward missing alive signals for source type '{source_type}'")

    target_types = list(term_types(term, types))
    if not target_types:
        target_types = list(denominator_types)

    kernel = _get_term_attr(term, "kernel")
    kernel_name = "gaussian" if kernel is None else str(kernel).lower()
    if kernel_name != "gaussian":
        raise ValueError(f"local_density_ratio reward only supports gaussian kernel, got '{kernel}'")

    radius_cfg = _get_term_attr(term, "radius")
    if radius_cfg is None:
        raise ValueError("local_density_ratio reward requires radius")

    target_cfg = _get_term_attr(term, "target")
    if target_cfg is None:
        raise ValueError("local_density_ratio reward requires target")

    permissivity_cfg = _get_term_attr(term, "permissivity")
    if permissivity_cfg is None:
        permissivity_cfg = _get_term_attr(term, "sensitivity")
    include_self_cfg = _get_term_attr(term, "include_self")
    include_self = bool(include_self_cfg) if include_self_cfg is not None else True

    world_dim, world_grid, world_size = _resolve_world_geometry(signals)
    grid_over_size = _grid_over_size(world_grid, world_size, world_dim)

    density_cache = {}

    def _density(source_key, source_types, radius):
        cache_key = (source_key, float(radius))
        if cache_key not in density_cache:
            density_cache[cache_key] = _density_map_for_types(
                signals,
                source_types,
                radius=float(radius),
                world_dim=world_dim,
                world_grid=world_grid,
                world_size=world_size,
                grid_over_size=grid_over_size,
            )
        return density_cache[cache_key]

    outputs = []
    for target_type in target_types:
        if target_type not in signals.get("pos", {}):
            raise KeyError(f"local_density_ratio reward missing position signals for type '{target_type}'")
        if target_type not in signals.get("alive", {}):
            raise KeyError(f"local_density_ratio reward missing alive signals for type '{target_type}'")

        radius_val = resolve_mapping(radius_cfg, target_type, default=None)
        if radius_val is None:
            raise ValueError(f"local_density_ratio reward requires radius for type '{target_type}'")
        radius = float(radius_val)
        if radius <= 0.0:
            raise ValueError(f"local_density_ratio reward radius must be > 0 for type '{target_type}'")

        numerator_map, numerator_self = _density("numerator", numerator_types, radius)
        denominator_map, denominator_self = _density("denominator", denominator_types, radius)

        positions = jnp.asarray(signals["pos"][target_type], dtype=jnp.float32)
        numerator_density = _sample_density_at_positions(
            numerator_map,
            positions,
            world_dim,
            world_grid,
            grid_over_size,
        )
        denominator_density = _sample_density_at_positions(
            denominator_map,
            positions,
            world_dim,
            world_grid,
            grid_over_size,
        )

        alive_prev = signals.get("alive_prev", {}).get(target_type)
        if alive_prev is None:
            alive_prev = signals["alive"][target_type]
        alive_mask = jnp.asarray(alive_prev, dtype=jnp.float32)
        if not include_self:
            if target_type in numerator_types:
                numerator_density = jnp.maximum(numerator_density - numerator_self * alive_mask, 0.0)
            if target_type in denominator_types:
                denominator_density = jnp.maximum(denominator_density - denominator_self * alive_mask, 0.0)

        target = resolve_mapping(target_cfg, target_type, default=None)
        if target is None:
            raise ValueError(f"local_density_ratio reward requires target for type '{target_type}'")
        permissivity = resolve_mapping(permissivity_cfg, target_type, default=1.0)
        permissivity = max(float(permissivity), 1e-6)

        has_denominator = jnp.asarray(denominator_density > 0.0, dtype=jnp.float32)
        safe_denominator = jnp.maximum(denominator_density, jnp.asarray(1e-12, dtype=jnp.float32))
        ratio = numerator_density / safe_denominator
        rewards = weight * jnp.exp(
            -jnp.abs(ratio - jnp.asarray(float(target), dtype=jnp.float32))
            / jnp.asarray(permissivity, dtype=jnp.float32)
        )
        rewards = rewards * has_denominator * alive_mask
        outputs.append((signals["agent_names"][target_type], rewards))

    return outputs


def neighbor_elimination_credit_term(term, signals, types):
    weight = term_weight(term)
    target_type = getattr(term, "target_type", None)
    if target_type is None:
        raise ValueError("neighbor_elimination_credit reward requires target_type")

    death_global = signals.get("death_global")
    type_slices = signals.get("type_slices")
    neighbors_prev_idx = signals.get("neighbors_prev_idx", {})
    neighbors_prev_mask = signals.get("neighbors_prev_mask", {})

    if death_global is None:
        raise KeyError("neighbor_elimination_credit reward requires death_global signals")
    if type_slices is None or target_type not in type_slices:
        raise KeyError(f"neighbor_elimination_credit reward requires type_slices for target_type '{target_type}'")

    start, stop = type_slices[target_type]
    death_global = jnp.asarray(death_global, dtype=jnp.bool_)
    death_target = jnp.zeros_like(death_global).at[start:stop].set(death_global[start:stop])
    total_target_deaths = jnp.sum(death_target.astype(jnp.float32))

    outputs = []
    for t in term_types(term, types):
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        alive_mask = jnp.asarray(alive_prev, dtype=jnp.float32)
        idx = neighbors_prev_idx.get(t)
        mask = neighbors_prev_mask.get(t)
        if idx is None or mask is None or idx.shape[1] == 0:
            if t == target_type:
                t_start, t_stop = type_slices[t]
                self_death = death_target[t_start:t_stop].astype(jnp.float32)
            else:
                self_death = jnp.zeros_like(alive_mask)
            death_counts = jnp.maximum(total_target_deaths - self_death, 0.0)
        else:
            neighbor_deaths = death_target[idx]
            neighbor_deaths = neighbor_deaths.astype(jnp.float32) * jnp.asarray(mask, dtype=jnp.float32)
            death_counts = jnp.sum(neighbor_deaths, axis=1)
        rewards = weight * death_counts * alive_mask
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def neighbor_damage_penalty_term(term, signals, types):
    weight = term_weight(term)
    target_type = getattr(term, "target_type", None)
    if target_type is None:
        raise ValueError("neighbor_damage_penalty reward requires target_type")

    death_global = signals.get("death_global")
    type_slices = signals.get("type_slices")
    neighbors_prev_idx = signals.get("neighbors_prev_idx", {})
    neighbors_prev_mask = signals.get("neighbors_prev_mask", {})

    if death_global is None:
        raise KeyError("neighbor_damage_penalty reward requires death_global signals")
    if type_slices is None or target_type not in type_slices:
        raise KeyError(f"neighbor_damage_penalty reward requires type_slices for target_type '{target_type}'")

    start, stop = type_slices[target_type]
    death_global = jnp.asarray(death_global, dtype=jnp.bool_)
    death_target = jnp.zeros_like(death_global).at[start:stop].set(death_global[start:stop])
    total_target_deaths = jnp.sum(death_target.astype(jnp.float32))

    outputs = []
    for t in term_types(term, types):
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        alive_mask = jnp.asarray(alive_prev, dtype=jnp.float32)
        idx = neighbors_prev_idx.get(t)
        mask = neighbors_prev_mask.get(t)
        if idx is None or mask is None or idx.shape[1] == 0:
            if t == target_type:
                t_start, t_stop = type_slices[t]
                self_death = death_target[t_start:t_stop].astype(jnp.float32)
            else:
                self_death = jnp.zeros_like(alive_mask)
            death_counts = jnp.maximum(total_target_deaths - self_death, 0.0)
        else:
            neighbor_deaths = death_target[idx]
            neighbor_deaths = neighbor_deaths.astype(jnp.float32) * jnp.asarray(mask, dtype=jnp.float32)
            death_counts = jnp.sum(neighbor_deaths, axis=1)
        rewards = -weight * death_counts * alive_mask
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def neighbor_state_ratio_term(term, signals, types):
    weight = term_weight(term)
    responsibility_by_type = {}
    alive_by_type = {}
    offsets = {}
    responsibility_parts = []
    alive_parts = []
    offset = 0
    for t in types:
        levels = _state_levels(signals, t, term, require=False)
        if levels is None:
            count = signals["alive"][t].shape[0]
            responsibility = jnp.zeros((count, 2), dtype=jnp.float32)
        else:
            a_level, b_level = levels
            beta = _state_beta(term, t)
            responsibility = _state_responsibility_from_levels(
                jnp.asarray(a_level, dtype=jnp.float32),
                jnp.asarray(b_level, dtype=jnp.float32),
                beta=beta,
            )
        responsibility_by_type[t] = responsibility
        alive = jnp.asarray(signals["alive"][t], dtype=jnp.bool_)
        alive_by_type[t] = alive
        offsets[t] = offset
        offset += responsibility.shape[0]
        responsibility_parts.append(responsibility)
        alive_parts.append(alive)

    responsibility_global = (
        jnp.concatenate(responsibility_parts, axis=0)
        if responsibility_parts
        else jnp.zeros((0, 2), dtype=jnp.float32)
    )
    alive_global = jnp.concatenate(alive_parts, axis=0) if alive_parts else jnp.zeros((0,), dtype=jnp.bool_)

    outputs = []
    for t in term_types(term, types):
        levels = _state_levels(signals, t, term, require=True)
        if levels is None:
            continue
        target = resolve_mapping(_get_term_attr(term, "target"), t, default=None)
        if target is None:
            raise ValueError("neighbor_state_ratio reward requires target ratio")
        permissivity_cfg = _get_term_attr(term, "permissivity")
        if permissivity_cfg is None:
            permissivity_cfg = _get_term_attr(term, "sensitivity")
        permissivity = resolve_mapping(permissivity_cfg, t, default=1.0)
        permissivity = max(float(permissivity), 1e-6)
        target = float(target)

        responsibility = responsibility_by_type[t]
        idx = signals.get("neighbors_prev_idx", {}).get(t)
        mask = signals.get("neighbors_prev_mask", {}).get(t)
        if idx is None or mask is None or idx.shape[1] == 0:
            start = offsets[t]
            self_indices = start + jnp.arange(responsibility.shape[0], dtype=jnp.int32)
            same, total = _all_to_all_same_responsibility(
                responsibility,
                responsibility_global,
                alive_global,
                self_indices,
            )
        else:
            neighbor_responsibility = responsibility_global[idx]
            mask_f = jnp.asarray(mask, dtype=jnp.float32)
            same = jnp.sum(responsibility[:, None, :] * neighbor_responsibility, axis=-1) * mask_f
            total = jnp.sum(mask_f, axis=1)
        same_sum = same if same.ndim == 1 else jnp.sum(same, axis=1)
        ratio = jnp.where(total > 0, same_sum / total, 0.0)
        rewards = weight * jnp.exp(-jnp.abs(ratio - target) / permissivity)
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        rewards = rewards * jnp.asarray(alive_prev, dtype=rewards.dtype)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def state_commitment_term(term, signals, types):
    weight = term_weight(term)
    outputs = []
    for t in term_types(term, types):
        levels = _state_levels(signals, t, term, require=True)
        if levels is None:
            continue
        a_level, b_level = levels
        a_level = jnp.asarray(a_level, dtype=jnp.float32)
        b_level = jnp.asarray(b_level, dtype=jnp.float32)
        rewards = (
            jnp.minimum(1.0, a_level) * jnp.maximum(1.0 - b_level, 0.0)
            + jnp.minimum(1.0, b_level) * jnp.maximum(1.0 - a_level, 0.0)
        )
        rewards = weight * rewards
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        rewards = rewards * jnp.asarray(alive_prev, dtype=rewards.dtype)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def xor_term(term, signals, types):
    weight = term_weight(term)
    outputs = []
    for t in term_types(term, types):
        levels = _state_levels(signals, t, term, require=True)
        if levels is None:
            continue
        a_level, b_level = levels
        overlap = jnp.asarray(a_level, dtype=jnp.float32) * jnp.asarray(b_level, dtype=jnp.float32)
        rewards = -weight * overlap
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        rewards = rewards * jnp.asarray(alive_prev, dtype=rewards.dtype)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def state_activation_term(term, signals, types):
    weight = term_weight(term)
    outputs = []
    for t in term_types(term, types):
        levels = _state_levels(signals, t, term, require=True)
        if levels is None:
            continue
        a_level, b_level = levels
        a_level = jnp.clip(jnp.asarray(a_level, dtype=jnp.float32), 0.0, 1.0)
        b_level = jnp.clip(jnp.asarray(b_level, dtype=jnp.float32), 0.0, 1.0)
        rewards = weight * jnp.maximum(a_level, b_level)
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        rewards = rewards * jnp.asarray(alive_prev, dtype=rewards.dtype)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs
