# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Response profiles and cell counts of a trained population size policy, measured from its replays.

A replay records what every cell sensed and did in each hour. From these records the functions here evaluate the
policy along the sensed cytokine, with every other input held at its value in the replay, and return each action as a
profile of bin centers, means and sample counts. They are used by replay_population_size.py and by the assays of
Extended Data Fig. 2.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.agents.policies import biopolicy as policy_defs
from biomarl.agents.policies import blocks as policy_blocks
from biomarl.agents.policies import packer
from biomarl.analysis.adapters import PolicyAdapter
from biomarl.analysis.capture import Tracer
from biomarl.analysis.types import TraceDataset, TraceEpisode, TraceSpec
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.biophysics import ordered_rate_cap_vector
from biomarl.utils.lifecycle import (
    renewal_step_probability_from_probability,
    steady_state_step_probability_from_probability,
)

# Force analysis-time policy evaluation to use float32 params and outputs.
policy_blocks.POLICY_DTYPE = jnp.float32
policy_blocks.PARAM_DTYPE = jnp.float32
policy_defs.POLICY_DTYPE = jnp.float32
policy_defs.PARAM_DTYPE = jnp.float32


_ACTION_COMPONENT_PATTERN = re.compile(r"^(?P<prefix>p_birth|p_die|p_death)\[(?P<index>\d+)\]$")


_CANONICAL_DEATH_LABEL = "p_die"


_LEGACY_DEATH_LABEL = "p_death"


ROLLOUT_EPISODES_CAP = 512


ROLLOUT_HORIZON_CAP = 1024


HEATMAP_SAMPLES_CAP = 48000


HEATMAP_BINS = 10


NETWORK_PROFILE_POINTS = 20000


TRAJECTORY_PLOT_HORIZON = 1000


RENEWAL_TIMER_SAMPLE_COUNT = 128


TRACE_TENSORS: Tuple[str, ...] = (
    "obs",
    "tf_pre",
    "tf_post",
    "rec_conc",
    "population_pack",
    "packed_action",
    "n1_mu",
    "n1_ls",
    "n5_mu",
    "n5_ls",
    "n4_mu",
    "n4_ls",
    "bd_logits",
    "differentiate_logits",
    "reward",
    "done",
    "alive",
    "mutated",
    "type_id",
    "agent_id",
    "life_id",
    "clone_id",
    "parent_id",
    "division_elapsed",
    "death_elapsed",
    "policy_mutation_active",
    "policy_mutation_seed",
    "policy_mutation_scale",
)


NETWORK_PROFILE_INTERVAL_SIGMA = 1.0


HeatmapComputationResult = Tuple[
    Dict[str, np.ndarray],
    Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
    int,
]


ProfileTuple = Tuple[np.ndarray, ...]


def _effective_proliferation_probability(
    proliferation_prob: np.ndarray,
    death_prob: np.ndarray,
) -> np.ndarray:
    """Return realized proliferation probability after death resolves first."""
    return proliferation_prob * (1.0 - death_prob)


def _net_growth_from_effective_proliferation(
    effective_proliferation_prob: np.ndarray,
    death_prob: np.ndarray,
) -> np.ndarray:
    """Return expected net growth once proliferation is already death-gated."""
    return effective_proliferation_prob - death_prob


def _match_birth_death_component_pairs(names: Iterable[str]) -> List[Tuple[str, str]]:
    births: Dict[str, str] = {}
    deaths: Dict[str, str] = {}
    for name in names:
        match = _ACTION_COMPONENT_PATTERN.match(str(name))
        if match is None:
            continue
        index = match.group("index")
        prefix = match.group("prefix")
        if prefix == _LEGACY_DEATH_LABEL:
            prefix = _CANONICAL_DEATH_LABEL
        if prefix == "p_birth":
            births[index] = str(name)
        else:
            deaths[index] = str(name)

    single_death = next(iter(deaths.values())) if len(deaths) == 1 else None
    pairs: List[Tuple[str, str]] = []
    for index, birth_name in sorted(births.items(), key=lambda item: int(item[0])):
        death_name = deaths.get(index, single_death)
        if death_name is not None:
            pairs.append((birth_name, death_name))
    return pairs


def _component_index(name: str) -> Optional[str]:
    match = _ACTION_COMPONENT_PATTERN.match(str(name))
    if match is None:
        return None
    return match.group("index")


def _canonical_action_label(label: str) -> str:
    return _CANONICAL_DEATH_LABEL if label == _LEGACY_DEATH_LABEL else label


def _canonical_component_name(name: str) -> str:
    if name.startswith(f"{_LEGACY_DEATH_LABEL}["):
        return f"{_CANONICAL_DEATH_LABEL}{name[len(_LEGACY_DEATH_LABEL):]}"
    return name


def _get_action_slice(action_slices: Mapping[str, slice], label: str) -> Optional[slice]:
    canonical = _canonical_action_label(label)
    sl = action_slices.get(canonical)
    if sl is not None:
        return sl
    if canonical == _CANONICAL_DEATH_LABEL:
        return action_slices.get(_LEGACY_DEATH_LABEL)
    return None


def _profile_parts(
    profile: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    centers = np.asarray(profile[0], dtype=float)
    means = np.asarray(profile[1], dtype=float)
    counts = np.asarray(profile[2], dtype=float)
    lower = upper = None
    if len(profile) >= 5:
        lower_candidate = np.asarray(profile[3], dtype=float)
        upper_candidate = np.asarray(profile[4], dtype=float)
        if lower_candidate.shape == centers.shape and upper_candidate.shape == centers.shape:
            lower = lower_candidate
            upper = upper_candidate
    return centers, means, counts, lower, upper


def _make_profile(
    centers: np.ndarray,
    means: np.ndarray,
    counts: np.ndarray,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
) -> ProfileTuple:
    centers_arr = np.asarray(centers, dtype=float)
    means_arr = np.asarray(means, dtype=float)
    counts_arr = np.asarray(counts, dtype=float)
    if lower is None or upper is None:
        return centers_arr, means_arr, counts_arr
    lower_arr = np.asarray(lower, dtype=float)
    upper_arr = np.asarray(upper, dtype=float)
    if lower_arr.shape != centers_arr.shape or upper_arr.shape != centers_arr.shape:
        return centers_arr, means_arr, counts_arr
    lower_clean = np.minimum(lower_arr, upper_arr)
    upper_clean = np.maximum(lower_arr, upper_arr)
    return centers_arr, means_arr, counts_arr, lower_clean, upper_clean


def _weighted_average_profile_values(
    values_by_profile: Sequence[np.ndarray],
    counts_by_profile: Sequence[np.ndarray],
    base_centers: np.ndarray,
) -> np.ndarray:
    total_counts = np.zeros_like(base_centers, dtype=float)
    total_weight = np.zeros_like(base_centers, dtype=float)
    for values, counts in zip(values_by_profile, counts_by_profile):
        valid = np.isfinite(values) & (counts > 0)
        total_counts += np.where(valid, counts, 0.0)
        total_weight += np.where(valid, values * counts, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.divide(
            total_weight,
            total_counts,
            out=np.full_like(base_centers, np.nan, dtype=float),
            where=total_counts > 0,
        )


def _aggregate_component_profile_aliases(
    line_profiles: Mapping[str, ProfileTuple],
    *prefixes: str,
) -> Optional[ProfileTuple]:
    canonical_prefixes = tuple(_canonical_action_label(prefix) for prefix in prefixes)

    def _is_component(name: str) -> bool:
        canonical_name = _canonical_component_name(str(name))
        for prefix in canonical_prefixes:
            if not canonical_name.startswith(prefix):
                continue
            suffix = canonical_name[len(prefix):]
            return suffix.startswith("[")
        return False

    matches: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]] = []
    for name, profile in line_profiles.items():
        if not _is_component(name):
            continue
        matches.append(_profile_parts(profile))
    if not matches:
        return None
    base_centers = matches[0][0]
    agg_counts = np.zeros_like(base_centers, dtype=float)
    agg_weight = np.zeros_like(base_centers, dtype=float)
    interval_values: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    all_have_intervals = True
    for centers, means, counts, lower, upper in matches:
        if centers.shape != base_centers.shape or not np.allclose(centers, base_centers, atol=1e-8, rtol=1e-6):
            raise ValueError(f"Mismatched bin centers for component prefixes {canonical_prefixes}.")
        valid = counts > 0
        agg_counts += counts
        agg_weight += np.where(valid, means * counts, 0.0)
        if lower is None or upper is None:
            all_have_intervals = False
        else:
            interval_values.append((lower, upper, counts))
    with np.errstate(divide="ignore", invalid="ignore"):
        agg_means = np.divide(
            agg_weight,
            agg_counts,
            out=np.full_like(base_centers, np.nan, dtype=float),
            where=agg_counts > 0,
        )
    if all_have_intervals and interval_values:
        lower = _weighted_average_profile_values(
            [item[0] for item in interval_values],
            [item[2] for item in interval_values],
            base_centers,
        )
        upper = _weighted_average_profile_values(
            [item[1] for item in interval_values],
            [item[2] for item in interval_values],
            base_centers,
        )
        return _make_profile(base_centers, agg_means, agg_counts, lower, upper)
    return _make_profile(base_centers, agg_means, agg_counts)


def _net_growth_component_key(index: str) -> str:
    return f"p_birth_minus_p_die[{index}]"


def _renewal_probability_from_probability(
    probability: np.ndarray,
    *,
    step_duration: float,
    refractory_time: float,
    elapsed_time: Optional[np.ndarray] = None,
) -> np.ndarray:
    probability_arr = np.clip(np.asarray(probability, dtype=np.float32), 0.0, 1.0)
    refractory_arr = jnp.asarray(float(refractory_time), dtype=jnp.float32)
    elapsed_arr = None
    if elapsed_time is not None:
        elapsed_np = np.asarray(elapsed_time, dtype=np.float32)
        if elapsed_np.size > 0:
            try:
                elapsed_arr = np.broadcast_to(elapsed_np, probability_arr.shape).astype(np.float32, copy=False)
            except ValueError:
                elapsed_arr = None
    if elapsed_arr is None:
        return np.asarray(
            steady_state_step_probability_from_probability(
                jnp.asarray(probability_arr, dtype=jnp.float32),
                refractory_arr,
                jnp.asarray(float(step_duration), dtype=jnp.float32),
            ),
            dtype=np.float32,
        )
    return np.asarray(
        renewal_step_probability_from_probability(
            jnp.asarray(probability_arr, dtype=jnp.float32),
            jnp.asarray(elapsed_arr, dtype=jnp.float32),
            refractory_arr,
        ),
        dtype=np.float32,
    )


def _apply_effective_proliferation_to_action_means(
    action_means: np.ndarray,
    action_slices: Mapping[str, slice],
    ts=None,
    *,
    division_elapsed: Optional[np.ndarray] = None,
    death_elapsed: Optional[np.ndarray] = None,
    birth_capacity_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    birth_slice = action_slices.get("p_birth")
    death_slice = _get_action_slice(action_slices, "p_die")
    if birth_slice is None and death_slice is None:
        return action_means

    step_duration = float(getattr(ts, "step_duration", 1.0) or 1.0)
    min_division_time = float(getattr(ts, "min_division_time", 0.0) or 0.0)
    min_death_time = float(getattr(ts, "min_death_time", 0.0) or 0.0)
    updated = np.array(action_means, copy=True)
    death_prob = None

    if death_slice is not None:
        death_start = int(death_slice.start or 0)
        death_stop = int(death_slice.stop or death_start)
        death_width = max(0, death_stop - death_start)
        if death_width > 0:
            death_prob = _renewal_probability_from_probability(
                np.asarray(action_means[..., death_slice], dtype=np.float32),
                step_duration=step_duration,
                refractory_time=min_death_time,
                elapsed_time=death_elapsed,
            )
            updated[..., death_slice] = death_prob

    if birth_slice is None:
        return updated

    birth_start = int(birth_slice.start or 0)
    birth_stop = int(birth_slice.stop or birth_start)
    birth_width = max(0, birth_stop - birth_start)
    if birth_width == 0:
        return updated

    birth_prob = _renewal_probability_from_probability(
        np.asarray(action_means[..., birth_slice], dtype=np.float32),
        step_duration=step_duration,
        refractory_time=min_division_time,
        elapsed_time=division_elapsed,
    )
    if birth_capacity_mask is not None:
        capacity_mask = np.asarray(birth_capacity_mask, dtype=bool)
        if capacity_mask.size > 0:
            try:
                capacity_mask = np.broadcast_to(capacity_mask, birth_prob.shape)
                birth_prob = np.where(capacity_mask, birth_prob, 0.0)
            except ValueError:
                pass
    if death_prob is None:
        updated[..., birth_slice] = birth_prob
        return updated

    death_width = death_prob.shape[-1]
    if death_width == 1 and birth_width > 1:
        paired_death = np.broadcast_to(death_prob[..., :1], birth_prob.shape)
    elif death_width == birth_width:
        paired_death = death_prob
    else:
        paired_death = np.empty_like(birth_prob)
        for offset in range(birth_width):
            paired_death[..., offset] = death_prob[..., min(offset, death_width - 1)]
    updated[..., birth_slice] = _effective_proliferation_probability(
        birth_prob,
        paired_death,
    )
    return updated


def _apply_realized_differentiate_probabilities_to_action_means(
    action_means: np.ndarray,
    action_slices: Mapping[str, slice],
) -> np.ndarray:
    birth_slice = action_slices.get("p_birth")
    differentiate_slice = action_slices.get("p_differentiate")
    if birth_slice is None or differentiate_slice is None:
        return action_means

    birth_width = max(0, int((birth_slice.stop or 0) - (birth_slice.start or 0)))
    differentiate_width = max(0, int((differentiate_slice.stop or 0) - (differentiate_slice.start or 0)))
    if birth_width == 0 or differentiate_width == 0:
        return action_means

    updated = np.array(action_means, copy=True)
    birth_block = updated[..., birth_slice]
    differentiate_block = updated[..., differentiate_slice]
    if birth_width == 1:
        updated[..., differentiate_slice] = differentiate_block * birth_block[..., :1]
    elif birth_width == differentiate_width:
        updated[..., differentiate_slice] = differentiate_block * birth_block
    else:
        updated[..., differentiate_slice] = differentiate_block * birth_block[..., :1]
    return updated


def _append_net_growth_components(
    heatmaps: Mapping[str, np.ndarray],
    line_profiles: Mapping[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    type_name: Optional[str] = None,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
]:
    updated_heatmaps = dict(heatmaps)
    updated_profiles = dict(line_profiles)

    for birth_key, death_key in _match_birth_death_component_pairs(updated_heatmaps.keys()):
        index = _component_index(birth_key)
        if index is None:
            continue
        gain_key = birth_key
        if type_name:
            self_key = f"p_differentiate[{type_name}]"
            if self_key in updated_heatmaps:
                gain_key = self_key
        birth_grid = np.asarray(updated_heatmaps[gain_key], dtype=float)
        death_grid = np.asarray(updated_heatmaps[death_key], dtype=float)
        if birth_grid.shape != death_grid.shape:
            continue
        delta_key = _net_growth_component_key(index)
        updated_heatmaps[delta_key] = _net_growth_from_effective_proliferation(
            birth_grid,
            death_grid,
        )

    for birth_key, death_key in _match_birth_death_component_pairs(updated_profiles.keys()):
        index = _component_index(birth_key)
        if index is None:
            continue
        gain_key = birth_key
        if type_name:
            self_key = f"p_differentiate[{type_name}]"
            if self_key in updated_profiles:
                gain_key = self_key
        birth_component = updated_profiles.get(gain_key)
        death_component = updated_profiles.get(death_key)
        if birth_component is None or death_component is None:
            continue
        bx, bmean, bcounts, blower, bupper = _profile_parts(birth_component)
        dx, dmean, dcounts, dlower, dupper = _profile_parts(death_component)
        bx = np.asarray(bx, dtype=float)
        dx = np.asarray(dx, dtype=float)
        if bx.shape != dx.shape or not np.allclose(bx, dx, atol=1e-8, rtol=1e-6):
            continue
        delta_key = _net_growth_component_key(index)
        delta_counts = np.minimum(
            np.asarray(bcounts, dtype=float),
            np.asarray(dcounts, dtype=float),
        )
        delta_mean = _net_growth_from_effective_proliferation(
            np.asarray(bmean, dtype=float),
            np.asarray(dmean, dtype=float),
        )
        delta_mean = np.where(delta_counts > 0, delta_mean, np.nan)
        if blower is not None and bupper is not None and dlower is not None and dupper is not None:
            delta_lower = _net_growth_from_effective_proliferation(blower, dupper)
            delta_upper = _net_growth_from_effective_proliferation(bupper, dlower)
            delta_lower = np.where(delta_counts > 0, delta_lower, np.nan)
            delta_upper = np.where(delta_counts > 0, delta_upper, np.nan)
            updated_profiles[delta_key] = _make_profile(
                bx.copy(),
                delta_mean,
                delta_counts,
                delta_lower,
                delta_upper,
            )
        else:
            updated_profiles[delta_key] = _make_profile(bx.copy(), delta_mean, delta_counts)

    return updated_heatmaps, updated_profiles


def _population_count_series(pop_pack: np.ndarray) -> Optional[np.ndarray]:
    """Extract a 1-D alive-count trajectory from a population feature tensor."""
    arr = np.asarray(pop_pack, dtype=np.float32)
    if arr.size == 0 or arr.shape[-1] == 0:
        return None
    counts = arr[..., 0]
    if counts.ndim == 0:
        return counts.reshape(1).astype(np.float32)
    if counts.ndim == 1:
        return counts.astype(np.float32)
    time_dim = counts.shape[0]
    if time_dim == 0:
        return None
    rest = counts.reshape(time_dim, -1)
    with np.errstate(invalid="ignore"):
        counts_mean = np.nanmean(rest, axis=1)
    return counts_mean.astype(np.float32)


def _set_value(target: object, key: str, value: object) -> None:
    if isinstance(target, Mapping):
        target[key] = value
    elif hasattr(target, key):
        setattr(target, key, value)


def _get_value(target: object, key: str) -> object:
    if isinstance(target, Mapping):
        return target[key]
    return getattr(target, key)


def _pin_world_field(
    exp_cfg: object,
    *,
    field_name: str,
    value: float,
) -> None:
    world_cfg = _get_value(exp_cfg, "world")
    fields_cfg = _get_value(world_cfg, "fields")
    field_cfg = _get_value(fields_cfg, field_name)
    field_value = float(value)
    _set_value(field_cfg, "init", "zero")
    _set_value(field_cfg, "init_min", field_value)
    _set_value(field_cfg, "init_max", field_value)
    _set_value(field_cfg, "init_integer", field_value.is_integer())


def _obs_index_for_field(obs_spec: Sequence[str], field_name: str) -> Optional[int]:
    if not obs_spec:
        return None
    fallback_idx = None
    for idx, name in enumerate(obs_spec):
        if not isinstance(name, str):
            continue
        parts = name.split(":")
        if len(parts) < 2 or parts[0] != "field" or parts[1] != field_name:
            continue
        if len(parts) >= 3 and parts[2] == "mean":
            return idx
        if fallback_idx is None:
            fallback_idx = idx
    return fallback_idx


def _obs_value_mask(
    rollout_data: Mapping[str, np.ndarray],
    *,
    obs_index: int,
    target_value: float,
    atol: float = 1e-4,
    rtol: float = 1e-5,
    include_alive_only: bool = True,
) -> Optional[np.ndarray]:
    obs_arr = rollout_data.get("obs")
    if not isinstance(obs_arr, np.ndarray) or obs_arr.ndim < 3 or obs_arr.size == 0:
        return None
    if obs_index < 0 or obs_index >= obs_arr.shape[-1]:
        return None

    values = np.asarray(obs_arr[..., obs_index], dtype=np.float32)
    mask = np.isfinite(values) & np.isclose(
        values,
        float(target_value),
        atol=float(atol),
        rtol=float(rtol),
    )

    if include_alive_only:
        alive_arr = rollout_data.get("alive_mask")
        if not isinstance(alive_arr, np.ndarray) or alive_arr.shape != mask.shape:
            done_arr = rollout_data.get("done")
            if isinstance(done_arr, np.ndarray) and done_arr.shape == mask.shape:
                alive_arr = ~np.asarray(done_arr, dtype=bool, copy=False)
        if isinstance(alive_arr, np.ndarray) and alive_arr.shape == mask.shape:
            mask &= np.asarray(alive_arr, dtype=bool, copy=False)

    if not np.any(mask):
        return None
    return mask.astype(bool, copy=False)


def _build_heatmap_result(
    obs_flat: np.ndarray,
    rec_flat: np.ndarray,
    actions_flat: np.ndarray,
    indices: np.ndarray,
    obs_edges: np.ndarray,
    rec_edges: np.ndarray,
    sample_seed: int,
    *,
    component_meta: Sequence[Tuple[str, int]],
    type_name: Optional[str] = None,
) -> Optional[HeatmapComputationResult]:
    if indices.size == 0:
        return None
    sample_size = min(HEATMAP_SAMPLES_CAP, indices.size)
    rng = np.random.default_rng(int(sample_seed) & 0xFFFFFFFF)
    if indices.size > sample_size:
        subset_idx = rng.choice(indices, size=sample_size, replace=False)
    else:
        subset_idx = indices[:sample_size]

    obs_subset = obs_flat[subset_idx, 0]
    rec_subset = rec_flat[subset_idx, 0]
    actions_subset = actions_flat[subset_idx]

    padded_obs, padded_rec, padded_actions, sample_mask = _pad_heatmap_samples(
        obs_subset,
        rec_subset,
        actions_subset,
        sample_size,
    )
    counts, weighted_sums = _compute_heatmap_segment_sums(
        padded_obs,
        padded_rec,
        padded_actions,
        sample_mask,
        obs_edges.astype(np.float32, copy=False),
        rec_edges.astype(np.float32, copy=False),
    )

    counts = counts.astype(np.float64, copy=False)
    valid_mask = counts > 0
    obs_bin_counts = counts.sum(axis=1)
    # Use evenly spaced centers that include 0.0 explicitly for profile plots.
    bin_centers = np.linspace(
        float(obs_edges[0]),
        float(obs_edges[-1]),
        obs_edges.shape[0] - 1,
        dtype=np.float64,
    )
    weighted_sums = weighted_sums.astype(np.float64, copy=False)

    heatmaps: Dict[str, np.ndarray] = {}
    line_profiles: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for comp_name, comp_idx in component_meta:
        if comp_idx >= weighted_sums.shape[0]:
            continue
        weighted_sum = weighted_sums[comp_idx]
        mean_grid = np.full(counts.shape, np.nan, dtype=np.float64)
        np.divide(
            weighted_sum,
            counts,
            out=mean_grid,
            where=valid_mask,
        )
        heatmaps[comp_name] = mean_grid
        weighted_masked = np.where(valid_mask, weighted_sum, 0.0)
        line_sum = weighted_masked.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            line_mean = np.divide(
                line_sum,
                obs_bin_counts,
                out=np.full_like(line_sum, np.nan),
                where=obs_bin_counts > 0,
            )
        line_profiles[comp_name] = (
            bin_centers.copy(),
            line_mean,
            obs_bin_counts.copy(),
        )

    heatmaps, line_profiles = _append_net_growth_components(
        heatmaps,
        line_profiles,
        type_name=type_name,
    )

    return heatmaps, line_profiles, obs_edges, rec_edges, sample_size


SAVE_ROLLOUT_TRACES = False


def _stable_seed_from_str(value: str) -> int:
    encoded = value.encode("utf-8")
    seed = 0
    for idx, byte in enumerate(encoded):
        seed = (seed + (byte << (idx % 24))) & 0xFFFFFFFF
    return seed


def _run_tracer_rollout(
    env: BioMAREnv,
    adapters: Dict[str, PolicyAdapter],
    params_by_type: Mapping[str, Any],
    episodes: int,
    max_steps: int,
    run_dir: Path,
    seed: int,
    *,
    reset_zero: bool,
) -> TraceDataset:
    trace_spec = TraceSpec(list(TRACE_TENSORS))
    tracer = Tracer(adapters, trace_spec)
    rng = jax.random.PRNGKey(int(seed))
    return tracer.rollout(
        env,
        params_by_type,
        rng,
        episodes=episodes,
        max_steps=max_steps,
        run_dir=run_dir,
        save_traces=SAVE_ROLLOUT_TRACES,
        reset_zero=reset_zero,
    )


def _build_action_slices(dims: Mapping[str, int], move_dim: int) -> Dict[str, slice]:
    slices: Dict[str, slice] = {}
    idx = 0
    for key in packer.RATE_ORDER:
        width = int(dims.get(key, 0))
        if width > 0:
            slices[key] = slice(idx, idx + width)
            idx += width
    if int(dims.get("p_birth", 0)) > 0:
        width = int(dims["p_birth"])
        slices["p_birth"] = slice(idx, idx + width)
        idx += width
    if int(dims.get("p_differentiate", 0)) > 0:
        width = int(dims["p_differentiate"])
        slices["p_differentiate"] = slice(idx, idx + width)
        idx += width
    if int(dims.get("p_die", 0)) > 0:
        width = int(dims["p_die"])
        slices["p_die"] = slice(idx, idx + width)
        idx += width
    if move_dim > 0:
        slices["vel"] = slice(idx, idx + move_dim)
    return slices


def _action_component_name(label: str, offset: int, ts=None) -> str:
    label = _canonical_action_label(label)
    if label == "p_differentiate" and ts is not None:
        child_types = tuple(getattr(ts, "differentiate_child_types", ()))
        if offset < len(child_types):
            return f"p_differentiate[{child_types[offset]}]"
    return f"{label}[{offset}]"


def _rate_mu_slices(dims: Mapping[str, int]) -> Dict[str, slice]:
    ordered = [
        key
        for key in packer.RATE_ORDER
        if key not in ("field_endocytosis", "tf_dt", "tf_sigma") and int(dims.get(key, 0)) > 0
    ]
    extras = [
        key
        for key, width in dims.items()
        if int(width) > 0 and key not in ordered and key not in ("field_endocytosis", "p_birth", "p_differentiate", "p_die", "vel", "tf_dt", "tf_sigma")
    ]
    names = ordered + extras
    slices: Dict[str, slice] = {}
    idx = 0
    for name in names:
        width = int(dims.get(name, 0))
        if width <= 0:
            continue
        slices[name] = slice(idx, idx + width)
        idx += width
    return slices


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return jax.nn.sigmoid(x)


def _resolved_rate_caps_for_type(
    dims: Mapping[str, int],
    ts,
    policy_meta: Optional[Mapping[str, Any]],
) -> Tuple[np.ndarray, float]:
    default_rate_cap = float((policy_meta or {}).get("params", {}).get("rate_cap", 10.0))
    rate_cap = np.asarray(
        ordered_rate_cap_vector(
            dims,
            production_cap=float(getattr(ts, "production_cap", default_rate_cap)),
            decay_cap=float(getattr(ts, "decay_cap", default_rate_cap)),
            secreted_release_cap=float(getattr(ts, "secreted_release_cap", default_rate_cap)),
            default_cap=default_rate_cap,
        ),
        dtype=np.float32,
    )
    endocytosis_cap = float(getattr(ts, "endocytosis_cap", default_rate_cap))
    return rate_cap, endocytosis_cap


def _compute_action_means(
    n1_mu: np.ndarray,
    n5_mu: np.ndarray,
    n4_mu: np.ndarray,
    bd_logits: np.ndarray,
    differentiate_logits: Optional[np.ndarray],
    steps: int,
    agents: int,
    dims: Mapping[str, int],
    rate_cap: Any,
    action_slices: Mapping[str, slice],
    *,
    endocytosis_cap: Optional[Any] = None,
    ts=None,
) -> np.ndarray:
    action_dim = 0
    for sl in action_slices.values():
        action_dim = max(action_dim, sl.stop)
    base = np.zeros((steps, agents, action_dim), dtype=np.float32)

    rate_slices = _rate_mu_slices(dims)
    for name, mu_slice in rate_slices.items():
        target = action_slices.get(name)
        if target is None:
            continue
        block = n1_mu[..., mu_slice]
        if block.size == 0:
            continue
        cap = np.asarray(rate_cap, dtype=np.float32)
        block_cap = cap if cap.ndim == 0 else cap[mu_slice]
        base[..., target] = block_cap * _sigmoid(block.astype(np.float32))

    if n5_mu.size > 0 and "field_endocytosis" in action_slices:
        endo_cap = rate_cap if endocytosis_cap is None else endocytosis_cap
        base[..., action_slices["field_endocytosis"]] = np.asarray(endo_cap, dtype=np.float32) * _sigmoid(
            n5_mu.astype(np.float32)
        )

    if n4_mu.size > 0 and "vel" in action_slices:
        base[..., action_slices["vel"]] = n4_mu.astype(np.float32)

    if bd_logits.size > 0:
        lifecycle_probability_cap = np.float32(getattr(policy_defs, "_LIFECYCLE_PROBABILITY_CAP", 1.0) or 1.0)
        offset = 0
        if "p_birth" in action_slices:
            sl = action_slices["p_birth"]
            width = sl.stop - sl.start
            base[..., sl] = lifecycle_probability_cap * _sigmoid(
                bd_logits[..., offset : offset + width].astype(np.float32)
            )
            offset += width
        death_slice = _get_action_slice(action_slices, "p_die")
        if death_slice is not None:
            sl = death_slice
            width = sl.stop - sl.start
            base[..., sl] = lifecycle_probability_cap * _sigmoid(
                bd_logits[..., offset : offset + width].astype(np.float32)
            )
    if "p_differentiate" in action_slices:
        sl = action_slices["p_differentiate"]
        width = sl.stop - sl.start
        if width > 0:
            if differentiate_logits is not None and differentiate_logits.size > 0:
                logits = np.asarray(differentiate_logits, dtype=np.float32)
                alpha = np.log1p(np.exp(logits)) + np.float32(1e-3)
                totals = np.sum(alpha, axis=-1, keepdims=True)
                probs = np.divide(
                    alpha,
                    totals,
                    out=np.full_like(alpha, 1.0 / float(width), dtype=np.float32),
                    where=totals > 0,
                )
                base[..., sl] = probs.astype(np.float32, copy=False)
            else:
                base[..., sl] = np.full((steps, agents, width), 1.0 / float(width), dtype=np.float32)
    return base


def _exp_policy_std_like(log_std: np.ndarray, mean: np.ndarray) -> np.ndarray:
    mean_arr = np.asarray(mean, dtype=np.float32)
    log_std_arr = np.asarray(log_std, dtype=np.float32)
    if log_std_arr.size == 0 or log_std_arr.shape != mean_arr.shape:
        return np.zeros_like(mean_arr, dtype=np.float32)
    return np.exp(np.clip(log_std_arr, -10.0, 6.0)).astype(np.float32, copy=False)


def _overwrite_lifecycle_policy_std_bounds(
    center: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    action_slices: Mapping[str, slice],
    *,
    sigma: float = NETWORK_PROFILE_INTERVAL_SIGMA,
) -> None:
    for label in ("p_birth", "p_die"):
        sl = _get_action_slice(action_slices, label)
        if sl is None:
            continue
        probs = np.clip(np.asarray(center[..., sl], dtype=np.float32), 0.0, 1.0)
        std = np.sqrt(np.clip(probs * (1.0 - probs), 0.0, np.inf)).astype(np.float32, copy=False)
        lower[..., sl] = np.clip(probs - float(sigma) * std, 0.0, 1.0)
        upper[..., sl] = np.clip(probs + float(sigma) * std, 0.0, 1.0)


def _overwrite_differentiate_policy_std_bounds(
    center: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    action_slices: Mapping[str, slice],
    differentiate_logits: Optional[np.ndarray],
    *,
    sigma: float = NETWORK_PROFILE_INTERVAL_SIGMA,
) -> None:
    sl = action_slices.get("p_differentiate")
    if sl is None or differentiate_logits is None or differentiate_logits.size == 0:
        return
    logits = np.asarray(differentiate_logits, dtype=np.float32)
    width = max(0, int((sl.stop or 0) - (sl.start or 0)))
    if width <= 0 or logits.shape[-1] != width:
        return
    alpha = np.log1p(np.exp(logits)) + np.float32(1e-3)
    alpha0 = np.sum(alpha, axis=-1, keepdims=True)
    variance = np.divide(
        alpha * (alpha0 - alpha),
        np.maximum(alpha0 * alpha0 * (alpha0 + 1.0), np.float32(1e-12)),
        out=np.zeros_like(alpha, dtype=np.float32),
        where=alpha0 > 0,
    )
    std = np.sqrt(np.clip(variance, 0.0, np.inf)).astype(np.float32, copy=False)
    probs = np.clip(np.asarray(center[..., sl], dtype=np.float32), 0.0, 1.0)
    lower[..., sl] = np.clip(probs - float(sigma) * std, 0.0, 1.0)
    upper[..., sl] = np.clip(probs + float(sigma) * std, 0.0, 1.0)


def _compute_action_mean_bounds(
    n1_mu: np.ndarray,
    n1_ls: np.ndarray,
    n5_mu: np.ndarray,
    n5_ls: np.ndarray,
    n4_mu: np.ndarray,
    n4_ls: np.ndarray,
    bd_logits: np.ndarray,
    differentiate_logits: Optional[np.ndarray],
    steps: int,
    agents: int,
    dims: Mapping[str, int],
    rate_cap: Any,
    action_slices: Mapping[str, slice],
    *,
    endocytosis_cap: Optional[Any] = None,
    ts=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = _compute_action_means(
        n1_mu,
        n5_mu,
        n4_mu,
        bd_logits,
        differentiate_logits,
        steps,
        agents,
        dims,
        rate_cap,
        action_slices,
        endocytosis_cap=endocytosis_cap,
        ts=ts,
    )
    sigma = float(NETWORK_PROFILE_INTERVAL_SIGMA)
    n1_std = sigma * _exp_policy_std_like(n1_ls, n1_mu)
    n5_std = sigma * _exp_policy_std_like(n5_ls, n5_mu)
    n4_std = sigma * _exp_policy_std_like(n4_ls, n4_mu)
    lower = _compute_action_means(
        n1_mu - n1_std,
        n5_mu - n5_std,
        n4_mu - n4_std,
        bd_logits,
        differentiate_logits,
        steps,
        agents,
        dims,
        rate_cap,
        action_slices,
        endocytosis_cap=endocytosis_cap,
        ts=ts,
    )
    upper = _compute_action_means(
        n1_mu + n1_std,
        n5_mu + n5_std,
        n4_mu + n4_std,
        bd_logits,
        differentiate_logits,
        steps,
        agents,
        dims,
        rate_cap,
        action_slices,
        endocytosis_cap=endocytosis_cap,
        ts=ts,
    )
    _overwrite_lifecycle_policy_std_bounds(center, lower, upper, action_slices, sigma=sigma)
    _overwrite_differentiate_policy_std_bounds(
        center,
        lower,
        upper,
        action_slices,
        differentiate_logits,
        sigma=sigma,
    )
    return center, lower, upper


def _apply_effective_proliferation_bounds_with_elapsed_distribution(
    center: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    action_slices: Mapping[str, slice],
    ts=None,
    *,
    division_elapsed_context: Optional[np.ndarray] = None,
    death_elapsed_context: Optional[np.ndarray] = None,
    division_elapsed_samples: Optional[np.ndarray] = None,
    death_elapsed_samples: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    center_eff = _apply_effective_proliferation_with_elapsed_distribution(
        center,
        action_slices,
        ts,
        division_elapsed_context=division_elapsed_context,
        death_elapsed_context=death_elapsed_context,
        division_elapsed_samples=division_elapsed_samples,
        death_elapsed_samples=death_elapsed_samples,
    )
    lower_for_birth = np.array(lower, copy=True)
    upper_for_birth = np.array(upper, copy=True)
    death_slice = _get_action_slice(action_slices, "p_die")
    if death_slice is not None:
        lower_for_birth[..., death_slice] = upper[..., death_slice]
        upper_for_birth[..., death_slice] = lower[..., death_slice]
    lower_eff = _apply_effective_proliferation_with_elapsed_distribution(
        lower_for_birth,
        action_slices,
        ts,
        division_elapsed_context=division_elapsed_context,
        death_elapsed_context=death_elapsed_context,
        division_elapsed_samples=division_elapsed_samples,
        death_elapsed_samples=death_elapsed_samples,
    )
    upper_eff = _apply_effective_proliferation_with_elapsed_distribution(
        upper_for_birth,
        action_slices,
        ts,
        division_elapsed_context=division_elapsed_context,
        death_elapsed_context=death_elapsed_context,
        division_elapsed_samples=division_elapsed_samples,
        death_elapsed_samples=death_elapsed_samples,
    )
    if death_slice is not None:
        death_lower_eff = _apply_effective_proliferation_with_elapsed_distribution(
            lower,
            action_slices,
            ts,
            division_elapsed_context=division_elapsed_context,
            death_elapsed_context=death_elapsed_context,
            division_elapsed_samples=division_elapsed_samples,
            death_elapsed_samples=death_elapsed_samples,
        )
        death_upper_eff = _apply_effective_proliferation_with_elapsed_distribution(
            upper,
            action_slices,
            ts,
            division_elapsed_context=division_elapsed_context,
            death_elapsed_context=death_elapsed_context,
            division_elapsed_samples=division_elapsed_samples,
            death_elapsed_samples=death_elapsed_samples,
        )
        lower_eff[..., death_slice] = death_lower_eff[..., death_slice]
        upper_eff[..., death_slice] = death_upper_eff[..., death_slice]
    return center_eff, lower_eff, upper_eff


def _apply_static_actions(
    action_means: np.ndarray,
    action_slices: Mapping[str, slice],
    ts,
) -> np.ndarray:
    """Overlay static action masks/values from TypeStatic to mirror env behaviour."""
    if ts is None:
        return action_means

    static_fields = {
        "surf_prod": ("static_surf_prod", "static_surf_prod_mask"),
        "surf_decay": ("static_surf_decay", "static_surf_decay_mask"),
        "sec_prod": ("static_sec_prod", "static_sec_prod_mask"),
        "sec_decay": ("static_sec_decay", "static_sec_decay_mask"),
        "sec_release": ("static_sec_release", "static_sec_release_mask"),
        "rec_prod": ("static_rec_prod", "static_rec_prod_mask"),
        "rec_decay": ("static_rec_decay", "static_rec_decay_mask"),
    }

    out = action_means
    for name, (val_attr, mask_attr) in static_fields.items():
        sl = action_slices.get(name)
        if sl is None:
            continue
        static_vals = getattr(ts, val_attr, None)
        static_mask = getattr(ts, mask_attr, None)
        if static_vals is None or static_mask is None:
            continue
        static_vals = np.asarray(static_vals)
        static_mask = np.asarray(static_mask, dtype=bool)
        if static_vals.shape[0] == 0 or static_mask.shape[0] == 0:
            continue
        if static_vals.shape[0] != sl.stop - sl.start or static_mask.shape[0] != sl.stop - sl.start:
            continue  # mismatch; skip silently to avoid shape errors
        segment = out[..., sl]
        segment = np.where(static_mask[None, None, :], static_vals[None, None, :].astype(segment.dtype), segment)
        out[..., sl] = segment

    differentiate_slice = action_slices.get("p_differentiate")
    static_differentiate = getattr(ts, "static_differentiate", None)
    static_differentiate_mask = bool(getattr(ts, "static_differentiate_mask", False))
    if differentiate_slice is not None and static_differentiate is not None and static_differentiate_mask:
        static_vals = np.asarray(static_differentiate)
        if static_vals.shape[0] == differentiate_slice.stop - differentiate_slice.start:
            out[..., differentiate_slice] = static_vals[None, None, :].astype(out.dtype)
    return out


def _aggregate_type_rollout(dataset: TraceDataset, type_name: str) -> Optional[Dict[str, np.ndarray]]:
    obs_batches: List[np.ndarray] = []
    rec_batches: List[np.ndarray] = []
    tf_batches: List[np.ndarray] = []
    n1_batches: List[np.ndarray] = []
    n5_batches: List[np.ndarray] = []
    n4_batches: List[np.ndarray] = []
    bd_batches: List[np.ndarray] = []
    differentiate_batches: List[np.ndarray] = []
    division_elapsed_batches: List[np.ndarray] = []
    death_elapsed_batches: List[np.ndarray] = []
    policy_mutation_active_batches: List[np.ndarray] = []
    policy_mutation_seed_batches: List[np.ndarray] = []
    policy_mutation_scale_batches: List[np.ndarray] = []
    done_batches: List[np.ndarray] = []
    alive_mask_batches: List[np.ndarray] = []
    mutated_batches: List[np.ndarray] = []
    population_counts: List[np.ndarray] = []
    population_pack_batches: List[np.ndarray] = []

    for episode in dataset.episodes:
        try:
            obs_ep = episode.tensor(f"{type_name}/obs").astype(np.float32)
            rec_ep = episode.tensor(f"{type_name}/rec_conc").astype(np.float32)
            done_ep = episode.tensor(f"{type_name}/done").astype(bool)
        except KeyError:
            continue
        steps, agents, _ = obs_ep.shape
        try:
            alive_ep = episode.tensor(f"{type_name}/alive").astype(bool)
        except KeyError:
            alive_ep = ~done_ep
        try:
            mutated_ep = episode.tensor(f"{type_name}/mutated").astype(bool)
        except KeyError:
            mutated_ep = None

        def _maybe(name: str, fallback_dim: int = 0) -> np.ndarray:
            try:
                arr = episode.tensor(f"{type_name}/{name}")
                return np.asarray(arr, dtype=np.float32)
            except KeyError:
                return np.zeros((steps, agents, fallback_dim), dtype=np.float32)

        def _maybe_elapsed(name: str) -> Optional[np.ndarray]:
            try:
                arr = np.asarray(episode.tensor(f"{type_name}/{name}"), dtype=np.float32)
            except KeyError:
                return None
            if arr.ndim == 2:
                if arr.shape != (steps, agents):
                    try:
                        arr = arr.reshape(steps, agents)
                    except ValueError:
                        return None
                arr = arr[..., None]
            return arr

        n1_mu_ep = _maybe("n1_mu", 0)
        n5_mu_ep = _maybe("n5_mu", 0)
        n4_mu_ep = _maybe("n4_mu", 0)
        bd_logits_ep = _maybe("bd_logits", 0)
        differentiate_logits_ep = _maybe("differentiate_logits", 0)
        tf_pre_ep = _maybe("tf_pre", 0)
        division_elapsed_ep = _maybe_elapsed("division_elapsed")
        death_elapsed_ep = _maybe_elapsed("death_elapsed")
        policy_mutation_active_ep = _maybe_elapsed("policy_mutation_active")
        policy_mutation_seed_ep = _maybe_elapsed("policy_mutation_seed")
        policy_mutation_scale_ep = _maybe_elapsed("policy_mutation_scale")

        obs_batches.append(obs_ep)
        rec_batches.append(rec_ep)
        tf_batches.append(tf_pre_ep)
        n1_batches.append(n1_mu_ep)
        n5_batches.append(n5_mu_ep)
        n4_batches.append(n4_mu_ep)
        bd_batches.append(bd_logits_ep)
        differentiate_batches.append(differentiate_logits_ep)
        if division_elapsed_ep is not None:
            division_elapsed_batches.append(division_elapsed_ep)
        if death_elapsed_ep is not None:
            death_elapsed_batches.append(death_elapsed_ep)
        if policy_mutation_active_ep is not None:
            policy_mutation_active_batches.append(policy_mutation_active_ep.astype(bool, copy=False))
        if policy_mutation_seed_ep is not None:
            policy_mutation_seed_batches.append(policy_mutation_seed_ep.astype(np.int32, copy=False))
        if policy_mutation_scale_ep is not None:
            policy_mutation_scale_batches.append(policy_mutation_scale_ep.astype(np.float32, copy=False))
        done_batches.append(done_ep.astype(bool))
        alive_mask_batches.append(alive_ep.astype(bool))
        if mutated_ep is not None:
            mutated_bool = mutated_ep.astype(bool, copy=False)
            alive_bool = alive_ep.astype(bool, copy=False)
            if mutated_bool.shape != alive_bool.shape:
                try:
                    alive_bool = np.broadcast_to(alive_bool, mutated_bool.shape)
                except ValueError:
                    mutated_alive = mutated_bool
                else:
                    mutated_alive = np.logical_and(mutated_bool, alive_bool)
            else:
                mutated_alive = np.logical_and(mutated_bool, alive_bool)
            mutated_batches.append(mutated_alive.astype(bool, copy=False))

        try:
            pop_pack = episode.tensor(f"{type_name}/population_pack")
        except KeyError:
            pop_pack = None
        if pop_pack is not None:
            series = _population_count_series(pop_pack)
            if series is not None and series.size > 0:
                population_counts.append(series[:steps])
            try:
                pop_arr = np.asarray(pop_pack, dtype=np.float32)
                if pop_arr.ndim >= 2:
                    pack_flat = pop_arr.reshape(pop_arr.shape[0], -1)
                else:
                    pack_flat = pop_arr.reshape(-1, 1)
                population_pack_batches.append(pack_flat.astype(np.float32, copy=False))
            except Exception:
                pass

    if not obs_batches:
        return None

    concat_alive = np.concatenate(alive_mask_batches, axis=0) if alive_mask_batches else np.zeros((0, 0), dtype=bool)
    concat_mutated = (
        np.concatenate(mutated_batches, axis=0).astype(bool) if mutated_batches else None
    )
    population_count_arr = np.concatenate(population_counts, axis=0).astype(np.float32) if population_counts else None
    population_pack_arr = (
        np.concatenate(population_pack_batches, axis=0).astype(np.float32, copy=False)
        if population_pack_batches
        else np.zeros((0, 0), dtype=np.float32)
    )

    return {
        "obs": np.concatenate(obs_batches, axis=0),
        "rec_conc": np.concatenate(rec_batches, axis=0),
        "tf_pre": np.concatenate(tf_batches, axis=0) if tf_batches else np.zeros((0, 0, 0), dtype=np.float32),
        "n1_mu": np.concatenate(n1_batches, axis=0) if n1_batches else np.zeros((0, 0, 0), dtype=np.float32),
        "n5_mu": np.concatenate(n5_batches, axis=0) if n5_batches else np.zeros((0, 0, 0), dtype=np.float32),
        "n4_mu": np.concatenate(n4_batches, axis=0) if n4_batches else np.zeros((0, 0, 0), dtype=np.float32),
        "bd_logits": np.concatenate(bd_batches, axis=0) if bd_batches else np.zeros((0, 0, 0), dtype=np.float32),
        "differentiate_logits": (
            np.concatenate(differentiate_batches, axis=0) if differentiate_batches else np.zeros((0, 0, 0), dtype=np.float32)
        ),
        "division_elapsed": (
            np.concatenate(division_elapsed_batches, axis=0) if division_elapsed_batches else np.zeros((0, 0), dtype=np.float32)
        ),
        "death_elapsed": (
            np.concatenate(death_elapsed_batches, axis=0) if death_elapsed_batches else np.zeros((0, 0), dtype=np.float32)
        ),
        "policy_mutation_active": (
            np.concatenate(policy_mutation_active_batches, axis=0).astype(bool, copy=False)
            if policy_mutation_active_batches
            else np.zeros((0, 0), dtype=bool)
        ),
        "policy_mutation_seed": (
            np.concatenate(policy_mutation_seed_batches, axis=0).astype(np.int32, copy=False)
            if policy_mutation_seed_batches
            else np.zeros((0, 0), dtype=np.int32)
        ),
        "policy_mutation_scale": (
            np.concatenate(policy_mutation_scale_batches, axis=0).astype(np.float32, copy=False)
            if policy_mutation_scale_batches
            else np.zeros((0, 0), dtype=np.float32)
        ),
        "done": np.concatenate(done_batches, axis=0).astype(bool),
        "alive_mask": concat_alive,
        "mutated_mask": concat_mutated,
        "population_count": population_count_arr,
        "population_pack": population_pack_arr,
    }


def _pad_heatmap_samples(
    obs_subset: np.ndarray,
    rec_subset: np.ndarray,
    actions_subset: np.ndarray,
    sample_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pad sampled observations/actions to the fixed JAX-friendly batch size."""
    cap = HEATMAP_SAMPLES_CAP
    padded_obs = np.zeros((cap,), dtype=np.float32)
    padded_rec = np.zeros((cap,), dtype=np.float32)
    action_dim = actions_subset.shape[1]
    padded_actions = np.zeros((cap, action_dim), dtype=np.float32)
    sample_mask = np.zeros((cap,), dtype=np.float32)
    if sample_size > 0:
        padded_obs[:sample_size] = obs_subset.astype(np.float32, copy=False)
        padded_rec[:sample_size] = rec_subset.astype(np.float32, copy=False)
        if action_dim > 0:
            padded_actions[:sample_size, :] = actions_subset.astype(np.float32, copy=False)
        sample_mask[:sample_size] = 1.0
    return padded_obs, padded_rec, padded_actions, sample_mask


def _segment_add(grid: jnp.ndarray, row_idx: jnp.ndarray, col_idx: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    """Scatter-add helper compatible with JIT."""
    return grid.at[(row_idx, col_idx)].add(values)


def _heatmap_segment_sums_impl(
    obs_values: jnp.ndarray,
    rec_values: jnp.ndarray,
    action_values: jnp.ndarray,
    sample_mask: jnp.ndarray,
    obs_edges: jnp.ndarray,
    rec_edges: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Vectorised histogram accumulation for heatmap statistics.

    The prior implementation called ``np.histogram2d`` once per action component,
    which repeatedly recomputed identical bin assignments and dominated runtime
    for wide action spaces.  This JAX-backed path reuses the shared bin indices
    to accumulate counts and weighted sums in a single pass.
    """
    obs_bins = obs_edges.shape[0] - 1
    rec_bins = rec_edges.shape[0] - 1

    obs_values = obs_values.astype(jnp.float32)
    rec_values = rec_values.astype(jnp.float32)
    action_values = action_values.astype(jnp.float32)
    sample_mask = sample_mask.astype(jnp.float32)
    obs_edges = obs_edges.astype(jnp.float32)
    rec_edges = rec_edges.astype(jnp.float32)

    obs_idx = jnp.searchsorted(obs_edges, obs_values, side="right") - 1
    rec_idx = jnp.searchsorted(rec_edges, rec_values, side="right") - 1
    valid_obs = (obs_idx >= 0) & (obs_idx < obs_bins)
    valid_rec = (rec_idx >= 0) & (rec_idx < rec_bins)
    valid_mask = valid_obs & valid_rec
    obs_idx = jnp.clip(obs_idx, 0, obs_bins - 1).astype(jnp.int32)
    rec_idx = jnp.clip(rec_idx, 0, rec_bins - 1).astype(jnp.int32)
    contrib_mask = sample_mask * valid_mask.astype(sample_mask.dtype)

    counts = jnp.zeros((obs_bins, rec_bins), dtype=jnp.float32)
    counts = _segment_add(counts, obs_idx, rec_idx, contrib_mask)

    action_dim = action_values.shape[1]
    if action_dim == 0:
        weighted_sums = jnp.zeros((0, obs_bins, rec_bins), dtype=jnp.float32)
    else:
        def accumulate(component_row: jnp.ndarray) -> jnp.ndarray:
            grid = jnp.zeros((obs_bins, rec_bins), dtype=jnp.float32)
            return _segment_add(grid, obs_idx, rec_idx, component_row * contrib_mask)

        weighted_sums = jax.vmap(accumulate)(action_values.T)

    return counts, weighted_sums


_JIT_HEATMAP_SEGMENTS = jax.jit(_heatmap_segment_sums_impl, static_argnums=())


def _compute_heatmap_segment_sums(
    obs_values: np.ndarray,
    rec_values: np.ndarray,
    action_values: np.ndarray,
    sample_mask: np.ndarray,
    obs_edges: np.ndarray,
    rec_edges: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Wrapper that feeds NumPy inputs through the JIT-compiled accumulator."""
    counts, weighted = _JIT_HEATMAP_SEGMENTS(
        jnp.asarray(obs_values),
        jnp.asarray(rec_values),
        jnp.asarray(action_values),
        jnp.asarray(sample_mask),
        jnp.asarray(obs_edges),
        jnp.asarray(rec_edges),
    )
    return np.asarray(counts, dtype=np.float64), np.asarray(weighted, dtype=np.float64)


def _compute_episode_alive_counts(
    episode: TraceEpisode,
    type_names: Sequence[str],
    horizon: int,
) -> Optional[np.ndarray]:
    """Estimate per-step total alive agents for selected types.

    Prefer post-step occupancy from per-agent ``done`` tensors when available.
    In traced rollout episodes, ``capture.py`` records ``type/alive`` from the
    pre-step state but records ``type/done`` from the post-step state after the
    environment transition. For rollout population trajectories we therefore
    want ``~done`` so the counts align with the realized birth/death logic in
    ``marl_env``. The tracer logs ``population_pack`` as the full concatenated
    environment population vector for every type, so its first feature is not a
    reliable per-type count in multi-type runs. Fall back to explicit ``alive``
    only for older traces that lack ``done``, and finally to
    ``population_pack`` when no per-agent occupancy tensors are present.
    """
    alive_counts: List[np.ndarray] = []
    max_length = 0
    step_limit_meta = int(episode.meta.get("step_count", 0)) if episode.meta else 0
    used_population_pack = False

    for type_name in type_names:
        done_tensor = f"{type_name}/done"
        if done_tensor in episode.tensors:
            done = np.asarray(episode.tensor(done_tensor), dtype=bool)
            if done.ndim == 2:
                counts = (~done).astype(np.int32).sum(axis=1)
                alive_counts.append(counts.astype(np.float32))
                max_length = max(max_length, counts.shape[0])
                continue

        alive_tensor = f"{type_name}/alive"
        if alive_tensor in episode.tensors:
            alive_arr = np.asarray(episode.tensor(alive_tensor), dtype=bool)
            if alive_arr.ndim == 2:
                counts = alive_arr.astype(np.int32).sum(axis=1)
                alive_counts.append(counts.astype(np.float32))
                max_length = max(max_length, counts.shape[0])
                continue

        pop_tensor_name = f"{type_name}/population_pack"
        if pop_tensor_name in episode.tensors:
            counts = _population_count_series(episode.tensor(pop_tensor_name))
            if counts is not None and counts.size > 0:
                counts = counts.reshape(-1).astype(np.float32)
                alive_counts.append(counts)
                max_length = max(max_length, counts.shape[0])
                used_population_pack = True
                continue

        continue

    if not alive_counts or max_length == 0:
        return None

    length = min(max_length, horizon)
    if length <= 0:
        return None

    total = np.zeros(length, dtype=np.float32)
    for counts in alive_counts:
        limit = min(length, counts.shape[0])
        if limit == 0:
            continue
        total[:limit] += counts[:limit].astype(np.float32)

    output = np.full(horizon, np.nan, dtype=np.float32)
    output[:length] = total[:length]
    active_length = int(step_limit_meta) if step_limit_meta > 0 else length
    active_length = max(1, min(active_length, length)) if length > 0 else 0
    if length > 0 and length < horizon:
        tail = total[length - 1]
        output[length:] = tail
    if not used_population_pack:
        if active_length > 0 and active_length < horizon:
            base_idx = min(active_length, length) - 1
            tail_active = total[base_idx]
            output[active_length:] = tail_active
    return output


def _finite_dim_stats(
    arr: Optional[np.ndarray],
    expected_dim: int = 0,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-dimension finite max and median with optional padding/masking."""
    if arr is None or not isinstance(arr, np.ndarray) or arr.size == 0:
        if expected_dim > 0:
            zeros = np.zeros((expected_dim,), dtype=np.float32)
            return zeros, zeros
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    else:
        arr = arr.reshape(-1, arr.shape[-1])

    if isinstance(mask, np.ndarray):
        mask = mask.reshape(-1).astype(bool)
        if mask.size == arr.shape[0]:
            arr = arr[mask]

    if arr.size == 0:
        if expected_dim > 0:
            zeros = np.zeros((expected_dim,), dtype=np.float32)
            return zeros, zeros
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    finite_mask = np.isfinite(arr)
    with np.errstate(invalid="ignore"):
        max_vals = np.nanmax(np.where(finite_mask, arr, np.nan), axis=0)
        median_vals = np.nanmedian(np.where(finite_mask, arr, np.nan), axis=0)

    max_vals = np.where(np.isfinite(max_vals), max_vals, 0.0).astype(np.float32, copy=False)
    median_vals = np.where(np.isfinite(median_vals), median_vals, 0.0).astype(np.float32, copy=False)

    def _fit(vec: np.ndarray) -> np.ndarray:
        if expected_dim <= 0:
            return vec
        out = np.zeros((expected_dim,), dtype=np.float32)
        limit = min(expected_dim, vec.shape[0])
        if limit > 0:
            out[:limit] = vec[:limit]
        return out

    return _fit(max_vals), _fit(median_vals)


def _policy_input_stats(
    rollout_data: Mapping[str, np.ndarray],
    ts,
    population_dim: int,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Extract per-dimension max/median stats for policy inputs and renewal timers."""
    if mask is None:
        alive_mask = rollout_data.get("alive_mask")
        if isinstance(alive_mask, np.ndarray) and alive_mask.size > 0:
            mask = alive_mask

    obs_hint = len(getattr(ts, "obs_spec", [])) if hasattr(ts, "obs_spec") else int(getattr(ts, "obs_dim", 0) or 0)
    rec_hint = int(getattr(ts, "R", 0) or 0)
    tf_hint = int(getattr(ts, "tf_dim", 0) or 0)

    obs_max, obs_med = _finite_dim_stats(rollout_data.get("obs"), obs_hint, mask=mask)
    rec_max, rec_med = _finite_dim_stats(rollout_data.get("rec_conc"), rec_hint, mask=mask)
    tf_max, tf_med = _finite_dim_stats(rollout_data.get("tf_pre"), tf_hint, mask=mask)
    pop_max, pop_med = _finite_dim_stats(rollout_data.get("population_pack"), population_dim, mask=mask)
    empty = np.zeros((0,), dtype=np.float32)

    division_elapsed_arr = rollout_data.get("division_elapsed")
    if isinstance(division_elapsed_arr, np.ndarray) and division_elapsed_arr.size > 0:
        division_elapsed_max, division_elapsed_med = _finite_dim_stats(
            division_elapsed_arr,
            1,
            mask=mask,
        )
    else:
        division_elapsed_max, division_elapsed_med = empty.copy(), empty.copy()

    death_elapsed_arr = rollout_data.get("death_elapsed")
    if isinstance(death_elapsed_arr, np.ndarray) and death_elapsed_arr.size > 0:
        death_elapsed_max, death_elapsed_med = _finite_dim_stats(
            death_elapsed_arr,
            1,
            mask=mask,
        )
    else:
        death_elapsed_max, death_elapsed_med = empty.copy(), empty.copy()

    return {
        "obs_max": obs_max,
        "obs_median": obs_med,
        "rec_max": rec_max,
        "rec_median": rec_med,
        "tf_max": tf_max,
        "tf_median": tf_med,
        "pop_max": pop_max,
        "pop_median": pop_med,
        "division_elapsed_max": division_elapsed_max,
        "division_elapsed_median": division_elapsed_med,
        "death_elapsed_max": death_elapsed_max,
        "death_elapsed_median": death_elapsed_med,
    }


def _renewal_elapsed_context_from_stats(
    stats: Mapping[str, np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    def _optional_vector(name: str) -> Optional[np.ndarray]:
        arr = np.asarray(stats.get(name, np.zeros((0,), dtype=np.float32)), dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return None
        return arr

    return _optional_vector("division_elapsed_median"), _optional_vector("death_elapsed_median")


def _sample_scalar_rollout_feature(
    arr: Optional[np.ndarray],
    *,
    mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    if arr is None or not isinstance(arr, np.ndarray) or arr.size == 0:
        return None

    arr_np = np.asarray(arr, dtype=np.float32)
    if arr_np.ndim == 0:
        flat = arr_np.reshape(1)
    else:
        flat = arr_np.reshape(-1)

    if mask is not None:
        mask_flat = np.asarray(mask, dtype=bool).reshape(-1)
        if mask_flat.size == flat.shape[0]:
            flat = flat[mask_flat]

    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        return None
    return flat.astype(np.float32, copy=False)


def _renewal_elapsed_samples_from_rollout(
    rollout_data: Mapping[str, np.ndarray],
    *,
    mask: Optional[np.ndarray] = None,
    sample_size: int = RENEWAL_TIMER_SAMPLE_COUNT,
    sample_seed: int = 0,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if mask is None:
        alive_mask = rollout_data.get("alive_mask")
        if isinstance(alive_mask, np.ndarray) and alive_mask.size > 0:
            mask = alive_mask

    division_elapsed = _sample_scalar_rollout_feature(
        rollout_data.get("division_elapsed"),
        mask=mask,
    )
    death_elapsed = _sample_scalar_rollout_feature(
        rollout_data.get("death_elapsed"),
        mask=mask,
    )

    if division_elapsed is None and death_elapsed is None:
        return None, None

    if division_elapsed is not None and death_elapsed is not None:
        take = min(int(sample_size), int(division_elapsed.size), int(death_elapsed.size))
        if take <= 0:
            return None, None
        if division_elapsed.size > take:
            rng = np.random.default_rng(int(sample_seed) & 0xFFFFFFFF)
            idx = rng.choice(division_elapsed.size, size=take, replace=False)
            division_elapsed = division_elapsed[idx]
            death_elapsed = death_elapsed[idx]
        else:
            division_elapsed = division_elapsed[:take]
            death_elapsed = death_elapsed[:take]
        return (
            division_elapsed.astype(np.float32, copy=False),
            death_elapsed.astype(np.float32, copy=False),
        )

    elapsed = division_elapsed if division_elapsed is not None else death_elapsed
    assert elapsed is not None
    take = min(int(sample_size), int(elapsed.size))
    if take <= 0:
        return None, None
    if elapsed.size > take:
        rng = np.random.default_rng(int(sample_seed) & 0xFFFFFFFF)
        idx = rng.choice(elapsed.size, size=take, replace=False)
        elapsed = elapsed[idx]
    else:
        elapsed = elapsed[:take]
    elapsed = elapsed.astype(np.float32, copy=False)
    if division_elapsed is not None:
        return elapsed, None
    return None, elapsed


def _apply_effective_proliferation_with_elapsed_distribution(
    action_means: np.ndarray,
    action_slices: Mapping[str, slice],
    ts=None,
    *,
    division_elapsed_context: Optional[np.ndarray] = None,
    death_elapsed_context: Optional[np.ndarray] = None,
    division_elapsed_samples: Optional[np.ndarray] = None,
    death_elapsed_samples: Optional[np.ndarray] = None,
    birth_capacity_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    sample_count = 0
    if division_elapsed_samples is not None:
        sample_count = max(sample_count, int(np.asarray(division_elapsed_samples).size))
    if death_elapsed_samples is not None:
        sample_count = max(sample_count, int(np.asarray(death_elapsed_samples).size))

    if sample_count <= 0:
        return _apply_effective_proliferation_to_action_means(
            action_means,
            action_slices,
            ts,
            division_elapsed=division_elapsed_context,
            death_elapsed=death_elapsed_context,
            birth_capacity_mask=birth_capacity_mask,
        )

    expanded = np.repeat(np.asarray(action_means, dtype=np.float32), sample_count, axis=1)

    def _reshape(samples: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if samples is None:
            return None
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return None
        if arr.size != sample_count:
            return None
        return arr.reshape(1, sample_count, 1)

    updated = _apply_effective_proliferation_to_action_means(
        expanded,
        action_slices,
        ts,
        division_elapsed=_reshape(division_elapsed_samples),
        death_elapsed=_reshape(death_elapsed_samples),
        birth_capacity_mask=birth_capacity_mask,
    )
    return np.mean(updated, axis=1, keepdims=True).astype(np.float32, copy=False)


def _positive_span(value: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        return 1e-3
    return float(value)


def _build_policy_input_grid(
    stats: Mapping[str, np.ndarray],
    *,
    obs_bins: int = HEATMAP_BINS,
    rec_bins: int = HEATMAP_BINS,
) -> Optional[Dict[str, Any]]:
    obs_max = stats["obs_max"]
    rec_max = stats["rec_max"]
    if obs_max.size == 0 or rec_max.size == 0:
        return None

    obs_span = _positive_span(float(obs_max[0]))
    rec_span = _positive_span(float(rec_max[0]))

    # Include 0.0 explicitly in the evaluation grid so we can inspect true knockouts.
    obs_edges = np.linspace(0.0, obs_span, obs_bins + 1, dtype=np.float32)
    rec_edges = np.linspace(0.0, rec_span, rec_bins + 1, dtype=np.float32)
    obs_centers = np.linspace(0.0, obs_span, obs_bins, dtype=np.float32)
    rec_centers = np.linspace(0.0, rec_span, rec_bins, dtype=np.float32)

    grid_x, grid_y = np.meshgrid(obs_centers, rec_centers, indexing="ij")
    samples = grid_x.size

    obs_median = np.asarray(stats["obs_median"], dtype=np.float32)
    rec_median = np.asarray(stats["rec_median"], dtype=np.float32)
    tf_median = np.asarray(stats["tf_median"], dtype=np.float32)
    pop_median = np.asarray(stats["pop_median"], dtype=np.float32)

    if obs_median.size == 0 or rec_median.size == 0:
        return None

    obs_vec = np.tile(obs_median, (samples, 1)) if obs_median.size else np.zeros((samples, 0), dtype=np.float32)
    rec_vec = np.tile(rec_median, (samples, 1)) if rec_median.size else np.zeros((samples, 0), dtype=np.float32)
    if obs_vec.shape[1] > 0:
        obs_vec[:, 0] = grid_x.reshape(-1)
    if rec_vec.shape[1] > 0:
        rec_vec[:, 0] = grid_y.reshape(-1)

    tf_dim = tf_median.shape[0]
    if tf_dim > 0:
        tf_vec = np.tile(tf_median, (samples, 1)).astype(np.float32, copy=False)
    else:
        tf_vec = np.zeros((samples, 0), dtype=np.float32)

    return {
        "obs": obs_vec.astype(np.float32, copy=False),
        "rec": rec_vec.astype(np.float32, copy=False),
        "tf": tf_vec.astype(np.float32, copy=False),
        "population": pop_median.astype(np.float32, copy=False),
        "obs_edges": obs_edges,
        "rec_edges": rec_edges,
    }


def _compute_policy_phase_vectors(
    actions_flat: np.ndarray,
    action_slices: Mapping[str, slice],
) -> Tuple[np.ndarray, np.ndarray]:
    """Approximate obs/rec flow from policy action components."""
    num = actions_flat.shape[0]

    def _component_mean(name: str) -> Optional[np.ndarray]:
        sl = action_slices.get(name)
        if sl is None:
            return None
        comp = actions_flat[:, sl]
        if comp.size == 0:
            return None
        return np.mean(comp, axis=1)

    def _ensure(arr: Optional[np.ndarray]) -> np.ndarray:
        if arr is None:
            return np.zeros((num,), dtype=np.float32)
        return np.asarray(arr, dtype=np.float32, copy=False)

    surf_prod = _component_mean("surf_prod")
    surf_decay = _component_mean("surf_decay")
    sec_prod = _component_mean("sec_prod")
    sec_decay = _component_mean("sec_decay")
    sec_release = _component_mean("sec_release")
    rec_prod = _component_mean("rec_prod")
    rec_decay = _component_mean("rec_decay")
    field_endo = _component_mean("field_endocytosis")

    obs_flow = _ensure(sec_prod) + _ensure(sec_release) - _ensure(sec_decay)
    rec_flow = (
        _ensure(rec_prod)
        + _ensure(surf_prod)
        - _ensure(rec_decay)
        - _ensure(surf_decay)
        - _ensure(field_endo)
    )
    return obs_flow.astype(np.float32, copy=False), rec_flow.astype(np.float32, copy=False)


def _build_phase_samples_from_actions(
    obs_values: np.ndarray,
    rec_values: np.ndarray,
    actions_flat: np.ndarray,
    action_slices: Mapping[str, slice],
    pop_vector: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Construct phase-portrait samples from policy outputs."""
    d_obs, d_rec = _compute_policy_phase_vectors(actions_flat, action_slices)
    pop_scalar = float(pop_vector[0]) if pop_vector.size > 0 else 0.0
    population = np.full_like(d_obs, pop_scalar, dtype=np.float32)
    return {
        "obs": np.asarray(obs_values, dtype=np.float32, copy=False),
        "rec": np.asarray(rec_values, dtype=np.float32, copy=False),
        "d_obs": d_obs,
        "d_rec": d_rec,
        "population": population,
    }


def _compute_heatmaps_from_policy(
    adapter: PolicyAdapter,
    params: Mapping[str, Any],
    ts,
    dims: Mapping[str, int],
    move_dim: int,
    policy_meta: Mapping[str, Any],
    rollout_data: Mapping[str, np.ndarray],
    *,
    population_dim: int,
    sample_seed: int,
    compute_phase_samples: bool = True,
) -> Optional[Tuple[HeatmapComputationResult, Optional[Dict[str, np.ndarray]], np.ndarray, np.ndarray]]:
    """Evaluate the policy on a synthetic input grid derived from rollout ranges."""
    stats = _policy_input_stats(rollout_data, ts, population_dim)
    grid = _build_policy_input_grid(stats)
    if grid is None:
        return None
    division_elapsed_context, death_elapsed_context = _renewal_elapsed_context_from_stats(stats)
    division_elapsed_samples, death_elapsed_samples = _renewal_elapsed_samples_from_rollout(
        rollout_data,
        sample_size=RENEWAL_TIMER_SAMPLE_COUNT,
        sample_seed=sample_seed,
    )

    obs_vec = grid["obs"]
    rec_vec = grid["rec"]
    tf_vec = grid["tf"]
    pop_vec = grid["population"]
    obs_edges = grid["obs_edges"]
    rec_edges = grid["rec_edges"]
    batch_size = obs_vec.shape[0]

    pop_input = None if pop_vec.size == 0 else jnp.asarray(pop_vec, dtype=jnp.float32)

    cid = adapter.intermediates(
        params,
        jnp.asarray(obs_vec, dtype=jnp.float32),
        jnp.asarray(tf_vec, dtype=jnp.float32),
        jnp.asarray(rec_vec, dtype=jnp.float32),
        population_vec=pop_input,
    )

    n1_mu = np.asarray(cid.get("n1_mu", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n1_ls = np.asarray(cid.get("n1_ls", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n5_mu = np.asarray(cid.get("n5_mu", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n5_ls = np.asarray(cid.get("n5_ls", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n4_mu = np.asarray(cid.get("n4_mu", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n4_ls = np.asarray(cid.get("n4_ls", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    bd_logits = np.asarray(cid.get("bd_logits", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    differentiate_logits = np.asarray(
        cid.get("differentiate_logits", np.zeros((batch_size, 0), dtype=np.float32)),
        dtype=np.float32,
    )

    # Shape to (steps, agents, dim) for reuse of existing helpers.
    n1_mu = n1_mu.reshape(batch_size, 1, -1)
    n5_mu = n5_mu.reshape(batch_size, 1, -1)
    n4_mu = n4_mu.reshape(batch_size, 1, -1)
    bd_logits = bd_logits.reshape(batch_size, 1, -1)
    differentiate_logits = differentiate_logits.reshape(batch_size, 1, -1)

    action_slices = _build_action_slices(dims, move_dim)
    rate_cap, endocytosis_cap = _resolved_rate_caps_for_type(dims, ts, policy_meta)
    action_means = _compute_action_means(
        n1_mu,
        n5_mu,
        n4_mu,
        bd_logits,
        differentiate_logits,
        batch_size,
        1,
        dims,
        rate_cap,
        action_slices,
        endocytosis_cap=endocytosis_cap,
        ts=ts,
    )
    action_means = _apply_static_actions(action_means, action_slices, ts)
    action_means = _apply_effective_proliferation_with_elapsed_distribution(
        action_means,
        action_slices,
        ts,
        division_elapsed_context=division_elapsed_context,
        death_elapsed_context=death_elapsed_context,
        division_elapsed_samples=division_elapsed_samples,
        death_elapsed_samples=death_elapsed_samples,
    )
    action_means = _apply_realized_differentiate_probabilities_to_action_means(action_means, action_slices)
    actions_flat = action_means.reshape(batch_size, -1)

    component_meta: List[Tuple[str, int]] = []
    for label, sl in action_slices.items():
        width = (sl.stop or 0) - (sl.start or 0)
        if width <= 0:
            continue
        base = sl.start or 0
        for offset in range(width):
            component_meta.append((_action_component_name(label, offset, ts), base + offset))

    indices = np.arange(batch_size, dtype=np.int32)
    heatmap_result = _build_heatmap_result(
        obs_vec,
        rec_vec,
        actions_flat,
        indices,
        obs_edges,
        rec_edges,
        sample_seed,
        component_meta=component_meta,
        type_name=getattr(ts, "name", None),
    )
    if heatmap_result is None:
        return None

    phase_samples = None
    if compute_phase_samples:
        phase_samples = _build_phase_samples_from_actions(
            obs_vec[:, 0],
            rec_vec[:, 0],
            actions_flat,
            action_slices,
            pop_vec,
        )
    return heatmap_result, phase_samples, obs_edges, rec_edges


def _compute_policy_line_profiles_at_rec_median(
    adapter: PolicyAdapter,
    params: Mapping[str, Any],
    ts,
    dims: Mapping[str, int],
    move_dim: int,
    policy_meta: Mapping[str, Any],
    rollout_data: Mapping[str, np.ndarray],
    obs_edges: np.ndarray,
    *,
    population_dim: int,
    stats: Optional[Mapping[str, np.ndarray]] = None,
    obs_points: Optional[int] = None,
    obs_index: int = 0,
    timer_mask: Optional[np.ndarray] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Evaluate policy along an obs sweep while pinning rec[0] to rollout median.

    This keeps receptor concentration fixed to the rollout-derived median
    (post‑mutation) so birth/death profiles reflect typical receptor levels
    rather than the synthetic grid mid-point. When renewal timers are
    available, effective birth/death probabilities are averaged over the
    empirical rollout timer distribution for the selected cohort.
    """
    stats = stats or _policy_input_stats(rollout_data, ts, population_dim)
    obs_median = np.asarray(stats["obs_median"], dtype=np.float32)
    rec_median = np.asarray(stats["rec_median"], dtype=np.float32)
    tf_median = np.asarray(stats["tf_median"], dtype=np.float32)
    pop_median = np.asarray(stats["pop_median"], dtype=np.float32)
    division_elapsed_context, death_elapsed_context = _renewal_elapsed_context_from_stats(stats)
    division_elapsed_samples, death_elapsed_samples = _renewal_elapsed_samples_from_rollout(
        rollout_data,
        mask=timer_mask,
        sample_size=RENEWAL_TIMER_SAMPLE_COUNT,
        sample_seed=0,
    )

    if obs_median.size == 0:
        return {}

    default_points = max(int(obs_edges.shape[0] - 1), 2)
    if obs_points is None:
        num_points = default_points
    else:
        num_points = max(int(obs_points), 2)
    obs_centers = np.linspace(
        float(obs_edges[0]),
        float(obs_edges[-1]),
        num_points,
        dtype=np.float32,
    )
    batch_size = obs_centers.shape[0]

    obs_vec = np.tile(obs_median, (batch_size, 1)).astype(np.float32, copy=False)
    obs_slot = int(np.clip(obs_index, 0, max(obs_median.size - 1, 0)))
    obs_vec[:, obs_slot] = obs_centers

    rec_vec = np.tile(rec_median, (batch_size, 1)).astype(np.float32, copy=False)
    # Important: leave rec_vec[:,0] at the rollout median; do NOT sweep it.

    if tf_median.size > 0:
        tf_vec = np.tile(tf_median, (batch_size, 1)).astype(np.float32, copy=False)
    else:
        tf_vec = np.zeros((batch_size, 0), dtype=np.float32)

    pop_input = None
    if pop_median.size > 0:
        pop_vec = np.tile(pop_median, (batch_size, 1)).astype(np.float32, copy=False)
        pop_input = jnp.asarray(pop_vec, dtype=jnp.float32)
    else:
        pop_vec = np.zeros((batch_size, 0), dtype=np.float32)

    cid = adapter.intermediates(
        params,
        jnp.asarray(obs_vec, dtype=jnp.float32),
        jnp.asarray(tf_vec, dtype=jnp.float32),
        jnp.asarray(rec_vec, dtype=jnp.float32),
        population_vec=pop_input,
    )

    n1_mu = np.asarray(cid.get("n1_mu", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n1_ls = np.asarray(cid.get("n1_ls", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n5_mu = np.asarray(cid.get("n5_mu", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n5_ls = np.asarray(cid.get("n5_ls", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n4_mu = np.asarray(cid.get("n4_mu", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n4_ls = np.asarray(cid.get("n4_ls", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    bd_logits = np.asarray(cid.get("bd_logits", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    differentiate_logits = np.asarray(
        cid.get("differentiate_logits", np.zeros((batch_size, 0), dtype=np.float32)),
        dtype=np.float32,
    )

    # Shape to (steps, agents, dim) to reuse action helpers.
    n1_mu = n1_mu.reshape(batch_size, 1, -1)
    n1_ls = n1_ls.reshape(batch_size, 1, -1)
    n5_mu = n5_mu.reshape(batch_size, 1, -1)
    n5_ls = n5_ls.reshape(batch_size, 1, -1)
    n4_mu = n4_mu.reshape(batch_size, 1, -1)
    n4_ls = n4_ls.reshape(batch_size, 1, -1)
    bd_logits = bd_logits.reshape(batch_size, 1, -1)
    differentiate_logits = differentiate_logits.reshape(batch_size, 1, -1)

    action_slices = _build_action_slices(dims, move_dim)
    rate_cap, endocytosis_cap = _resolved_rate_caps_for_type(dims, ts, policy_meta)
    action_means, action_lower, action_upper = _compute_action_mean_bounds(
        n1_mu,
        n1_ls,
        n5_mu,
        n5_ls,
        n4_mu,
        n4_ls,
        bd_logits,
        differentiate_logits,
        batch_size,
        1,
        dims,
        rate_cap,
        action_slices,
        endocytosis_cap=endocytosis_cap,
        ts=ts,
    )
    action_means = _apply_static_actions(action_means, action_slices, ts)
    action_lower = _apply_static_actions(action_lower, action_slices, ts)
    action_upper = _apply_static_actions(action_upper, action_slices, ts)
    action_means, action_lower, action_upper = _apply_effective_proliferation_bounds_with_elapsed_distribution(
        action_means,
        action_lower,
        action_upper,
        action_slices,
        ts,
        division_elapsed_context=division_elapsed_context,
        death_elapsed_context=death_elapsed_context,
        division_elapsed_samples=division_elapsed_samples,
        death_elapsed_samples=death_elapsed_samples,
    )
    action_means = _apply_realized_differentiate_probabilities_to_action_means(action_means, action_slices)
    action_lower = _apply_realized_differentiate_probabilities_to_action_means(action_lower, action_slices)
    action_upper = _apply_realized_differentiate_probabilities_to_action_means(action_upper, action_slices)
    actions_flat = action_means.reshape(batch_size, -1)
    lower_flat = action_lower.reshape(batch_size, -1)
    upper_flat = action_upper.reshape(batch_size, -1)

    component_meta: List[Tuple[str, int]] = []
    for label, sl in action_slices.items():
        width = (sl.stop or 0) - (sl.start or 0)
        if width <= 0:
            continue
        base = sl.start or 0
        for offset in range(width):
            component_meta.append((_action_component_name(label, offset, ts), base + offset))

    line_profiles: Dict[str, ProfileTuple] = {}
    counts = np.ones_like(obs_centers, dtype=np.float64)
    for comp_name, comp_idx in component_meta:
        if comp_idx >= actions_flat.shape[1]:
            continue
        means = actions_flat[:, comp_idx].astype(np.float64, copy=False)
        lower = lower_flat[:, comp_idx].astype(np.float64, copy=False)
        upper = upper_flat[:, comp_idx].astype(np.float64, copy=False)
        line_profiles[comp_name] = _make_profile(
            obs_centers.astype(np.float64, copy=False),
            means,
            counts.copy(),
            lower,
            upper,
        )

    _, line_profiles = _append_net_growth_components(
        {},
        line_profiles,
        type_name=getattr(ts, "name", None),
    )

    return line_profiles


def _append_cytokine_flux_profile(
    line_profiles: Mapping[str, ProfileTuple],
    *,
    channel_index: int = 0,
) -> Dict[str, ProfileTuple]:
    sec_prod = line_profiles.get(f"sec_prod[{channel_index}]")
    sec_decay = line_profiles.get(f"sec_decay[{channel_index}]")
    sec_release = line_profiles.get(f"sec_release[{channel_index}]")
    if sec_prod is None or sec_decay is None or sec_release is None:
        return dict(line_profiles)

    prod_centers, prod_means, prod_counts, prod_lower, prod_upper = _profile_parts(sec_prod)
    decay_centers, decay_means, decay_counts, decay_lower, decay_upper = _profile_parts(sec_decay)
    release_centers, release_means, release_counts, release_lower, release_upper = _profile_parts(sec_release)

    if (
        prod_centers.shape != decay_centers.shape
        or prod_centers.shape != release_centers.shape
        or not np.allclose(prod_centers, decay_centers, atol=1e-8, rtol=1e-6)
        or not np.allclose(prod_centers, release_centers, atol=1e-8, rtol=1e-6)
    ):
        return dict(line_profiles)

    counts = np.minimum(np.minimum(prod_counts, decay_counts), release_counts).astype(np.float64, copy=False)
    decay_floor = 1e-2
    effective_decay = np.clip(decay_means, decay_floor, np.inf) + release_means
    ratio = np.divide(
        prod_means,
        effective_decay,
        out=np.full_like(prod_means, np.nan, dtype=np.float64),
        where=np.isfinite(effective_decay) & (effective_decay != 0.0),
    )
    flux = ratio * release_means
    valid = (
        (counts > 0)
        & np.isfinite(prod_means)
        & np.isfinite(decay_means)
        & np.isfinite(release_means)
        & np.isfinite(effective_decay)
        & (effective_decay != 0.0)
    )
    flux = np.where(valid, flux, np.nan)

    enriched = dict(line_profiles)
    if (
        prod_lower is not None
        and prod_upper is not None
        and decay_lower is not None
        and decay_upper is not None
        and release_lower is not None
        and release_upper is not None
    ):
        lower_decay = np.clip(decay_upper, decay_floor, np.inf) + release_lower
        upper_decay = np.clip(decay_lower, decay_floor, np.inf) + release_upper
        flux_lower = np.divide(
            prod_lower,
            lower_decay,
            out=np.full_like(prod_lower, np.nan, dtype=np.float64),
            where=np.isfinite(lower_decay) & (lower_decay != 0.0),
        ) * release_lower
        flux_upper = np.divide(
            prod_upper,
            upper_decay,
            out=np.full_like(prod_upper, np.nan, dtype=np.float64),
            where=np.isfinite(upper_decay) & (upper_decay != 0.0),
        ) * release_upper
        flux_lower = np.where(valid, flux_lower, np.nan)
        flux_upper = np.where(valid, flux_upper, np.nan)
        enriched["cytokine_flux"] = _make_profile(
            prod_centers.copy(),
            flux.astype(np.float64, copy=False),
            counts.copy(),
            flux_lower,
            flux_upper,
        )
    else:
        enriched["cytokine_flux"] = _make_profile(
            prod_centers.copy(),
            flux.astype(np.float64, copy=False),
            counts.copy(),
        )
    return enriched


def _aggregate_component_profile(
    line_profiles: Mapping[str, ProfileTuple],
    prefix: str,
) -> Optional[ProfileTuple]:
    return _aggregate_component_profile_aliases(line_profiles, prefix)


def _extract_birth_death_components(
    line_profiles: Mapping[str, ProfileTuple],
    type_name: Optional[str] = None,
) -> Dict[str, ProfileTuple]:
    components: Dict[str, ProfileTuple] = {}
    birth_component = _aggregate_component_profile(line_profiles, "p_birth")
    death_component = _aggregate_component_profile_aliases(line_profiles, "p_die", "p_death")
    self_transition_component = line_profiles.get(f"p_differentiate[{type_name}]") if type_name else None
    if birth_component is not None:
        components["p_birth"] = birth_component
    if death_component is not None:
        components["p_die"] = death_component
    if birth_component is not None and death_component is not None:
        bx, bmean, bcounts, blower, bupper = _profile_parts(self_transition_component or birth_component)
        dx, dmean, dcounts, dlower, dupper = _profile_parts(death_component)
        if bx.shape == dx.shape and np.allclose(bx, dx, atol=1e-8, rtol=1e-6):
            delta_mean = _net_growth_from_effective_proliferation(bmean, dmean)
            delta_counts = np.minimum(bcounts, dcounts)
            if blower is not None and bupper is not None and dlower is not None and dupper is not None:
                delta_lower = _net_growth_from_effective_proliferation(blower, dupper)
                delta_upper = _net_growth_from_effective_proliferation(bupper, dlower)
                components["delta"] = _make_profile(
                    bx.copy(),
                    delta_mean,
                    delta_counts,
                    delta_lower,
                    delta_upper,
                )
            else:
                components["delta"] = _make_profile(bx.copy(), delta_mean, delta_counts)
    flux_component = line_profiles.get("cytokine_flux")
    if flux_component is not None:
        components["cytokine_flux"] = flux_component
    return components


SYMBOLIC_PROFILE_XLIM: Tuple[float, float] = (0.0, 2.5)


SYMBOLIC_TARGET_FIELD_NAMES = ("target", "drug")


SYMBOLIC_TARGET_FIELD_VALUE = 12.0


ESCAPE_MUTANT_HORIZON = 198


ESCAPE_MUTANT_ROLLOUT_SEED = 11


FOCUS_TYPE = "A"


TARGET_CONTEXT_VALUES: Tuple[float, ...] = (4.0, 8.0, 12.0, 16.0)


TARGET_CONTEXT_XLIM: Tuple[float, float] = (0.0, 3.0)


def _pin_symbolic_target_field(exp_cfg: object) -> None:
    for field_name in SYMBOLIC_TARGET_FIELD_NAMES:
        try:
            _pin_world_field(
                exp_cfg,
                field_name=field_name,
                value=SYMBOLIC_TARGET_FIELD_VALUE,
            )
        except (AttributeError, KeyError):
            continue

    try:
        reward_terms = _get_value(_get_value(exp_cfg, "rewards"), "terms")
        proliferation = _get_value(reward_terms, "proliferation")
    except (AttributeError, KeyError):
        return
    try:
        target = _get_value(proliferation, "target")
    except (AttributeError, KeyError):
        target = {}
        _set_value(proliferation, "target", target)
    if isinstance(target, Mapping):
        _set_value(target, FOCUS_TYPE, SYMBOLIC_TARGET_FIELD_VALUE)
    elif hasattr(target, FOCUS_TYPE):
        _set_value(target, FOCUS_TYPE, SYMBOLIC_TARGET_FIELD_VALUE)


FIELD_NAME = "secA"


def _set_value(target: object, key: str, value: object) -> None:
    if isinstance(target, Mapping):
        target[key] = value
    elif hasattr(target, key):
        setattr(target, key, value)


def _set_observation_ko_mutant_prob(exp_cfg: object, per_agent_prob: float) -> None:
    types = getattr(exp_cfg, "types", None)
    type_cfg = types.get(FOCUS_TYPE) if isinstance(types, Mapping) else None
    if type_cfg is None:
        return
    perturbations = getattr(type_cfg, "perturbations", None)
    if perturbations is None:
        return
    mutations = getattr(perturbations, "mutations", None)
    if mutations is None:
        return
    observations = getattr(mutations, "observations", None)
    if observations is None:
        try:
            from biomarl.config.schemas import ObservationMutationCfg
        except ImportError:
            return
        observations = ObservationMutationCfg()
        _set_value(mutations, "observations", observations)

    feature_scales = getattr(observations, "feature_scales", None)
    if not isinstance(feature_scales, Mapping):
        feature_scales = {}
        _set_value(observations, "feature_scales", feature_scales)
    feature_scales[f"field:{FIELD_NAME}:mean"] = 0.0

    _set_value(observations, "mode", "scale")
    _set_value(observations, "per_agent_prob", float(per_agent_prob))
    _set_value(observations, "per_step_prob", 1.0)
    _set_value(observations, "timing", "initialized")

    # Loss of sensing is an observation knockout, not a receptor knockout.
    receptors = getattr(mutations, "receptors", None)
    if receptors is not None:
        _set_value(receptors, "per_agent_prob", 0.0)


def _alive_mask_flat(rollout_data: Mapping[str, np.ndarray]) -> np.ndarray:
    alive_mask = rollout_data.get("alive_mask")
    if alive_mask is None:
        done_arr = rollout_data.get("done")
        if isinstance(done_arr, np.ndarray):
            alive_mask = ~np.asarray(done_arr, dtype=bool, copy=False)
    if alive_mask is None:
        steps, agents = rollout_data["obs"].shape[:2]
        alive_mask = np.ones((steps, agents), dtype=bool)
    return np.asarray(alive_mask, dtype=bool, copy=False).reshape(-1)


def _policy_profiles_for_type(
    env: "BioMAREnv",
    rollout_data: Mapping[str, np.ndarray],
    adapter: "PolicyAdapter",
    params: Mapping[str, object],
    ts: object,
    dims: Mapping[str, int],
    move_dim: int,
    policy_meta: Mapping[str, object],
    sample_seed: int,
) -> Optional[Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray]]:
    population_dim = int(getattr(env, "population_feature_dim", 0) or 0)
    alive_flat = _alive_mask_flat(rollout_data)
    stats = _policy_input_stats(rollout_data, ts, population_dim, mask=alive_flat)

    network_result = _compute_heatmaps_from_policy(
        adapter,
        params,
        ts,
        dims,
        move_dim,
        policy_meta,
        rollout_data,
        population_dim=population_dim,
        sample_seed=sample_seed,
        compute_phase_samples=False,
    )
    if network_result is None:
        return None
    heatmap_result, _, obs_edges, _ = network_result
    _, heatmap_line_profiles, _, _, _ = heatmap_result

    smooth_line_profiles = _compute_policy_line_profiles_at_rec_median(
        adapter,
        params,
        ts,
        dims,
        move_dim,
        policy_meta,
        rollout_data,
        obs_edges,
        population_dim=population_dim,
        stats=stats,
        obs_points=NETWORK_PROFILE_POINTS,
    )
    line_profiles = smooth_line_profiles or heatmap_line_profiles
    line_profiles_with_flux = _append_cytokine_flux_profile(line_profiles)
    return line_profiles_with_flux, obs_edges


def _combined_sample_mask(
    rollout_data: Mapping[str, np.ndarray],
    mask: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    if mask is None:
        return None
    alive_flat = _alive_mask_flat(rollout_data)
    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.size != alive_flat.size:
        return None
    combined = alive_flat & mask_arr.reshape(-1)
    if not np.any(combined):
        return None
    return combined


def _conditioned_line_profiles_for_target(
    env: "BioMAREnv",
    rollout_data: Mapping[str, np.ndarray],
    adapter: "PolicyAdapter",
    params: Mapping[str, object],
    ts: object,
    dims: Mapping[str, int],
    move_dim: int,
    policy_meta: Mapping[str, object],
    *,
    sample_mask: np.ndarray,
    sweep_obs_index: int,
) -> Optional[Dict[str, Tuple[np.ndarray, ...]]]:
    population_dim = int(getattr(env, "population_feature_dim", 0) or 0)
    stats = _policy_input_stats(
        rollout_data,
        ts,
        population_dim,
        mask=sample_mask,
    )
    grid = _build_policy_input_grid(stats)
    if grid is None:
        return None
    obs_edges = np.asarray(grid["obs_edges"], dtype=np.float32)
    line_profiles = _compute_policy_line_profiles_at_rec_median(
        adapter,
        params,
        ts,
        dims,
        move_dim,
        policy_meta,
        rollout_data,
        obs_edges,
        population_dim=population_dim,
        stats=stats,
        obs_points=NETWORK_PROFILE_POINTS,
        obs_index=sweep_obs_index,
        timer_mask=sample_mask,
    )
    if not line_profiles:
        return None
    return _append_cytokine_flux_profile(line_profiles)
