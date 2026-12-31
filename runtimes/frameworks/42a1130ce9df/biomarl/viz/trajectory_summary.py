# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Trajectory summary plotting utilities.

This module complements `renderer.py` by providing lightweight plot functions
that operate on trajectories collected from `BioMAREnv`. Each helper accepts
simple Python/Numpy structures so callers can pass the same snapshots already
used by the renderer or logs emitted during rollouts.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

from biomarl.utils.trajectory import Trajectory, TrajectoryRewards, TrajectorySnapshot

ArrayLike = Union[np.ndarray, "jax.Array", "jax.numpy.ndarray"]  # type: ignore[name-defined]

__all__ = [
    "Trajectory",
    "TrajectoryRewards",
    "TrajectorySnapshot",
    "compute_alive_counts",
    "plot_alive_counts",
    "plot_reward_timeseries",
    "plot_random_agent_biochem",
    "plot_field_mass",
    "plot_birth_death_rates",
]


def _pop_sequence(data: Union[Trajectory, Sequence[Mapping[str, Mapping[str, ArrayLike]]]]) -> Sequence[Mapping[str, Mapping[str, ArrayLike]]]:
    if isinstance(data, Trajectory):
        return data.populations
    return data


def _bio_sequence(data: Union[Trajectory, Sequence[Mapping[str, Mapping[str, ArrayLike]]]]) -> Sequence[Mapping[str, Mapping[str, ArrayLike]]]:
    if isinstance(data, Trajectory):
        return data.biochem
    return data


def _field_sequence(data: Union[Trajectory, Sequence[ArrayLike]]) -> Sequence[ArrayLike]:
    if isinstance(data, Trajectory):
        return data.fields
    return data


def _reward_sequence(
    data: Union[Trajectory, Sequence[Mapping[str, float]]]
) -> Tuple[Sequence[Mapping[str, float]], Optional[Sequence[Optional[Mapping[str, float]]]]]:
    if isinstance(data, Trajectory):
        seq: List[Mapping[str, float]] = []
        alive_seq: List[Optional[Mapping[str, float]]] = []
        for snap in data.snapshots:
            if snap.rewards is None:
                continue
            seq.append(dict(snap.rewards.per_type))
            if snap.rewards.alive_counts is not None:
                alive_seq.append({t: float(v) for t, v in snap.rewards.alive_counts.items()})
            else:
                alive_seq.append(None)
        if not seq:
            raise ValueError("Trajectory contains no reward records.")
        return seq, alive_seq
    return data, None


def _to_numpy(value: ArrayLike) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    try:
        import jax.numpy as jnp  # type: ignore
        if isinstance(value, jnp.ndarray):  # type: ignore[attr-defined]
            return np.asarray(value)
    except Exception:
        pass
    try:
        return np.asarray(value)
    except Exception:
        return np.array(value)


def _discover_types(sequence: Iterable[Mapping[str, Any]]) -> List[str]:
    types: MutableMapping[str, None] = {}
    for entry in sequence:
        for t in entry.keys():
            if t not in types:
                types[t] = None
    return list(types.keys())


def _alive_array(snapshot: Mapping[str, Mapping[str, ArrayLike]], type_name: str) -> np.ndarray:
    type_data = snapshot.get(type_name)
    if not type_data:
        return np.zeros((0,), dtype=bool)
    alive = type_data.get("alive")
    if alive is None:
        return np.zeros((0,), dtype=bool)
    arr = np.asarray(_to_numpy(alive), dtype=bool)
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim > 1:
        return arr.reshape(-1)
    return arr


def compute_alive_counts(pop_sequence: Union[Trajectory, Sequence[Mapping[str, Mapping[str, ArrayLike]]]]) -> Dict[str, np.ndarray]:
    """Return alive-agent counts per type for the provided population sequence."""
    pop_sequence = _pop_sequence(pop_sequence)
    if not pop_sequence:
        return {}
    type_order = _discover_types(pop_sequence)
    counts = {t: np.zeros(len(pop_sequence), dtype=float) for t in type_order}
    for step, pops in enumerate(pop_sequence):
        for t in type_order:
            data = pops.get(t)
            if not data or "alive" not in data:
                continue
            alive = _to_numpy(data["alive"]).astype(float)
            counts[t][step] = float(alive.sum())
    return counts


def _compute_birth_death_counts(
    pop_sequence: Sequence[Mapping[str, Mapping[str, ArrayLike]]],
    type_order: Sequence[str],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    T = len(pop_sequence)
    births = {t: np.zeros(T, dtype=float) for t in type_order}
    deaths = {t: np.zeros(T, dtype=float) for t in type_order}
    if T < 2:
        return births, deaths
    for step in range(1, T):
        prev_snap = pop_sequence[step - 1]
        curr_snap = pop_sequence[step]
        for t in type_order:
            prev_alive = _alive_array(prev_snap, t)
            curr_alive = _alive_array(curr_snap, t)
            if prev_alive.size == 0 and curr_alive.size == 0:
                continue
            size = max(prev_alive.size, curr_alive.size)
            if size == 0:
                continue
            prev_pad = np.zeros(size, dtype=bool)
            curr_pad = np.zeros(size, dtype=bool)
            if prev_alive.size:
                prev_pad[: prev_alive.size] = prev_alive
            if curr_alive.size:
                curr_pad[: curr_alive.size] = curr_alive
            births[t][step] = float(np.logical_and(~prev_pad, curr_pad).sum())
            deaths[t][step] = float(np.logical_and(prev_pad, ~curr_pad).sum())
    return births, deaths


def plot_alive_counts(
    pop_sequence: Union[Trajectory, Sequence[Mapping[str, Mapping[str, ArrayLike]]]],
    *,
    normalize: bool = False,
    ax: Optional[plt.Axes] = None,
    type_order: Optional[Sequence[str]] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot alive agent counts (or normalized counts) per type across time."""
    pop_sequence = _pop_sequence(pop_sequence)
    counts = compute_alive_counts(pop_sequence)
    if not counts:
        raise ValueError("Population sequence is empty or missing alive data.")
    if type_order is None:
        type_order = list(counts.keys())
    times = np.arange(len(pop_sequence))
    fig: plt.Figure
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
    else:
        fig = ax.figure
    for t in type_order:
        series = counts.get(t)
        if series is None:
            continue
        line = series.copy()
        if normalize:
            denom = np.nanmax(line)
            if denom <= 0:
                denom = 1.0
            line = line / denom
        ax.plot(times, line, label=t)
    ax.set_xlabel("step")
    ax.set_ylabel("alive" if not normalize else "alive (normalized)")
    ax.set_title("Alive agents per type")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig, ax


def plot_birth_death_rates(
    pop_sequence: Union[Trajectory, Sequence[Mapping[str, Mapping[str, ArrayLike]]]],
    *,
    ax: Optional[plt.Axes] = None,
    type_order: Optional[Sequence[str]] = None,
    include_total: bool = True,
    per_type: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot per-step birth and death rates (events per alive agent).

    The rate at step *t* represents events that occurred between steps *t-1*
    and *t*, normalized by the alive count at step *t*. Step 0 is shown with
    zero rates because no transitions have occurred yet.
    """

    pop_sequence = _pop_sequence(pop_sequence)
    if len(pop_sequence) < 2:
        raise ValueError("Population sequence requires at least two steps to compute rates.")

    alive_counts_map = compute_alive_counts(pop_sequence)
    if type_order is None:
        type_order = list(alive_counts_map.keys())
    else:
        type_order = list(type_order)
    if not type_order:
        raise ValueError("Unable to infer agent types for population sequence.")

    births, deaths = _compute_birth_death_counts(pop_sequence, type_order)

    times = np.arange(len(pop_sequence))
    fig: plt.Figure
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
    else:
        fig = ax.figure

    def _safe_rate(events: np.ndarray, alive: np.ndarray) -> np.ndarray:
        alive = np.asarray(alive, dtype=float)
        return np.divide(events, alive, out=np.zeros_like(events, dtype=float), where=alive > 0)

    plotted = False
    if per_type:
        for t in type_order:
            alive = alive_counts_map.get(t)
            if alive is None:
                continue
            birth_rates = _safe_rate(births[t], alive)
            death_rates = _safe_rate(deaths[t], alive)
            ax.plot(times, birth_rates, label=f"{t} births")
            ax.plot(times, death_rates, label=f"{t} deaths", linestyle="--")
            plotted = True

    if include_total:
        alive_arrays = [alive_counts_map.get(t, np.zeros(len(pop_sequence), dtype=float)) for t in type_order]
        if alive_arrays:
            total_alive = np.sum(np.vstack(alive_arrays), axis=0)
        else:
            total_alive = np.zeros(len(pop_sequence), dtype=float)
        total_births = np.sum(np.vstack([births[t] for t in type_order]), axis=0)
        total_deaths = np.sum(np.vstack([deaths[t] for t in type_order]), axis=0)
        total_birth_rate = _safe_rate(total_births, total_alive)
        total_death_rate = _safe_rate(total_deaths, total_alive)
        ax.plot(times, total_birth_rate, label="total births", color="black", linewidth=1.2)
        ax.plot(
            times,
            total_death_rate,
            label="total deaths",
            color="black",
            linewidth=1.2,
            linestyle="--",
        )
        plotted = True

    if not plotted:
        raise ValueError("No birth/death events available to plot.")

    ax.set_xlabel("step")
    ax.set_ylabel("events per alive agent")
    ax.set_title("Birth and death rates per step")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig, ax


def _stack_reward_sequence(reward_seq: Sequence[Mapping[str, float]], types: Sequence[str]) -> np.ndarray:
    mat = np.full((len(types), len(reward_seq)), np.nan, dtype=float)
    for ti, t in enumerate(types):
        for step, rew in enumerate(reward_seq):
            if rew is None:
                continue
            val = rew.get(t)
            if val is None:
                continue
            mat[ti, step] = float(val)
    return mat


def plot_reward_timeseries(
    reward_sequence: Union[Trajectory, Sequence[Mapping[str, float]]],
    *,
    pop_sequence: Optional[Union[Trajectory, Sequence[Mapping[str, Mapping[str, ArrayLike]]]]] = None,
    cumulative: bool = False,
    include_total: bool = True,
    ax: Optional[plt.Axes] = None,
    type_order: Optional[Sequence[str]] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot average reward per alive agent (instantaneous or cumulative)."""
    traj_source: Optional[Trajectory] = reward_sequence if isinstance(reward_sequence, Trajectory) else None
    reward_sequence, alive_sequence = _reward_sequence(reward_sequence)
    if not reward_sequence:
        raise ValueError("Reward sequence is empty.")
    if type_order is None:
        type_order = _discover_types(reward_sequence)
    reward_len = len(reward_sequence)

    reward_sums = _stack_reward_sequence(reward_sequence, type_order)
    reward_sums = np.nan_to_num(reward_sums, nan=0.0)
    alive_mat: Optional[np.ndarray] = None

    if alive_sequence is not None and any(entry is not None for entry in alive_sequence):
        alive_mat = np.zeros((len(type_order), reward_len), dtype=float)
        for step, alive_map in enumerate(alive_sequence):
            if alive_map is None:
                continue
            for ti, t in enumerate(type_order):
                val = alive_map.get(t)
                if val is not None:
                    alive_mat[ti, step] = float(val)

    if alive_mat is None:
        pop_source: Optional[Union[Trajectory, Sequence[Mapping[str, Mapping[str, ArrayLike]]]]] = pop_sequence
        reward_indices: Optional[np.ndarray] = None
        if pop_source is None and traj_source is not None:
            pop_source = traj_source
        if isinstance(pop_source, Trajectory):
            reward_indices = np.array([idx for idx, entry in enumerate(pop_source.reward_records) if entry is not None], dtype=int)
            if reward_indices.size != reward_len:
                raise ValueError(
                    "Reward sequence length does not match trajectory reward records; provide aligned inputs."
                )
            pop_source = pop_source.populations
        elif pop_source is not None:
            reward_indices = None

        if pop_source is None:
            raise ValueError("Alive counts are required to compute average rewards; provide a trajectory or population sequence.")

        alive_counts_map = compute_alive_counts(pop_source)

        def _aligned_alive_counts(type_name: str) -> np.ndarray:
            counts = alive_counts_map.get(type_name)
            if counts is None:
                return np.zeros(reward_len, dtype=float)
            arr = np.asarray(counts, dtype=float)
            if reward_indices is not None:
                if reward_indices.size == 0:
                    return np.zeros(reward_len, dtype=float)
                if arr.size <= int(reward_indices.max()):
                    raise ValueError(f"Population sequence shorter than reward sequence for type '{type_name}'.")
                return arr[reward_indices]
            if arr.shape[0] != reward_len:
                raise ValueError(
                    "Population sequence length does not match reward sequence length; "
                    "provide aligned population data or a trajectory."
                )
            return arr

        alive_mat = np.vstack([_aligned_alive_counts(t) for t in type_order]) if type_order else np.zeros((0, reward_len))

    assert alive_mat is not None
    avg_mat = np.divide(reward_sums, alive_mat, out=np.zeros_like(reward_sums), where=alive_mat > 0)
    plot_mat = np.cumsum(avg_mat, axis=1) if cumulative else avg_mat
    times = np.arange(plot_mat.shape[1])
    fig: plt.Figure
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
    else:
        fig = ax.figure
    for ti, t in enumerate(type_order):
        ax.plot(times, plot_mat[ti], label=t)
    if include_total:
        total_rewards = np.sum(reward_sums, axis=0)
        total_alive = np.sum(alive_mat, axis=0)
        total_avg = np.divide(total_rewards, total_alive, out=np.zeros_like(total_rewards), where=total_alive > 0)
        if cumulative:
            total_avg = np.cumsum(total_avg)
        ax.plot(times, total_avg, label="total", linestyle="--", color="black", linewidth=1.2)
    ax.set_xlabel("step")
    ylabel = "cumulative reward per alive agent" if cumulative else "reward per alive agent"
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel.title()} per type")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig, ax


def _flatten_agent_channels(arr: np.ndarray, limit: int) -> np.ndarray:
    if arr.ndim == 0:
        return arr.reshape(1)
    flat = arr.reshape(-1)
    if limit > 0 and flat.shape[0] > limit:
        return flat[:limit]
    return flat


def _agent_alive_mask(
    pop_sequence: Sequence[Mapping[str, Mapping[str, ArrayLike]]],
    agent_type: str,
) -> Optional[np.ndarray]:
    if not pop_sequence:
        return None
    mask_list: List[np.ndarray] = []
    for pops in pop_sequence:
        type_data = pops.get(agent_type)
        if not type_data or "alive" not in type_data:
            continue
        mask_list.append(_to_numpy(type_data["alive"]).astype(bool))
    if not mask_list:
        return None
    min_len = min(m.shape[0] for m in mask_list)
    trimmed = [m[:min_len] for m in mask_list]
    return np.stack(trimmed, axis=0)


def plot_random_agent_biochem(
    biochem_sequence: Union[Trajectory, Sequence[Mapping[str, Mapping[str, ArrayLike]]]],
    agent_type: str,
    *,
    pop_sequence: Optional[Union[Trajectory, Sequence[Mapping[str, Mapping[str, ArrayLike]]]]] = None,
    agent_index: Optional[int] = None,
    rng: Optional[Union[int, np.random.Generator]] = None,
    components: Sequence[str] = ("tf", "surf", "sec", "rec", "rec_act"),
    max_channels: int = 8,
) -> Tuple[plt.Figure, Dict[str, plt.Axes]]:
    """Plot biochemical timeseries for a sampled agent of the given type."""
    biochem_sequence = _bio_sequence(biochem_sequence)
    if isinstance(pop_sequence, Trajectory):
        pop_sequence = pop_sequence.populations
    if not biochem_sequence:
        raise ValueError("Biochemical sequence is empty.")
    avail_components = []
    first = None
    for snap in biochem_sequence:
        if agent_type in snap:
            first = snap[agent_type]
            break
    if first is None:
        raise ValueError(f"Agent type '{agent_type}' not found in biochemical sequence.")
    for comp in components:
        data = first.get(comp)
        if data is None:
            continue
        arr = _to_numpy(data)
        if arr.size == 0:
            continue
        avail_components.append(comp)
    if not avail_components:
        raise ValueError(f"No biochemical channels available for type '{agent_type}'.")
    # choose agent index
    agent_dim = None
    for comp in avail_components:
        arr = first[comp]
        agent_dim = _to_numpy(arr).shape[0]
        if agent_dim > 0:
            break
    if agent_dim is None or agent_dim == 0:
        raise ValueError(f"Unable to infer agent dimension for type '{agent_type}'.")
    if agent_index is None:
        alive_mask = _agent_alive_mask(pop_sequence, agent_type) if pop_sequence is not None else None
        if alive_mask is not None:
            viable = np.where(alive_mask.any(axis=0))[0]
            if viable.size == 0:
                viable = np.arange(agent_dim)
        else:
            viable = np.arange(agent_dim)
        if isinstance(rng, np.random.Generator):
            generator = rng
        else:
            generator = np.random.default_rng(rng)
        agent_index = int(generator.choice(viable))
    if agent_index < 0 or agent_index >= agent_dim:
        raise IndexError(f"Agent index {agent_index} out of range for type '{agent_type}'.")
    # gather time series per component
    series_map: Dict[str, np.ndarray] = {}
    for comp in avail_components:
        per_step: List[np.ndarray] = []
        channel_count: Optional[int] = None
        for snap in biochem_sequence:
            type_data = snap.get(agent_type)
            if not type_data:
                per_step.append(np.full((channel_count or 1,), np.nan))
                continue
            raw = type_data.get(comp)
            if raw is None:
                per_step.append(np.full((channel_count or 1,), np.nan))
                continue
            arr = _to_numpy(raw)
            if agent_index >= arr.shape[0]:
                per_step.append(np.full((channel_count or 1,), np.nan))
                continue
            flat = _flatten_agent_channels(arr[agent_index], max_channels)
            if channel_count is None:
                channel_count = flat.shape[0]
            if flat.shape[0] < channel_count:
                pad = np.full((channel_count - flat.shape[0],), np.nan)
                flat = np.concatenate([flat, pad])
            elif flat.shape[0] > channel_count:
                flat = flat[:channel_count]
            per_step.append(flat.astype(float))
        if channel_count is None or channel_count == 0:
            continue
        data = np.vstack(per_step)
        series_map[comp] = data
    if not series_map:
        raise ValueError(f"No biochemical data collected for type '{agent_type}'.")
    comp_names = list(series_map.keys())
    fig, axes = plt.subplots(len(comp_names), 1, figsize=(6.5, 2.5 * len(comp_names)), sharex=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes_map: Dict[str, plt.Axes] = {}
    times = np.arange(len(biochem_sequence))
    for ax, comp in zip(axes, comp_names):
        data = series_map[comp]
        for ch in range(data.shape[1]):
            ax.plot(times, data[:, ch], label=f"{comp}[{ch}]")
        ax.set_ylabel(comp)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8, ncol=1 if data.shape[1] < 4 else 2)
        axes_map[comp] = ax
    axes[-1].set_xlabel("step")
    fig.suptitle(f"Biochemical traces for {agent_type}[{agent_index}]")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig, axes_map


def plot_field_mass(
    fields_sequence: Union[Trajectory, Sequence[ArrayLike]],
    *,
    field_names: Optional[Sequence[str]] = None,
    ax: Optional[plt.Axes] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Plot total field mass (sum over space) for each channel across time."""
    fields_sequence = _field_sequence(fields_sequence)
    if not fields_sequence:
        raise ValueError("Fields sequence is empty.")
    max_fields = 0
    processed: List[np.ndarray] = []
    for fields in fields_sequence:
        if fields is None:
            processed.append(np.zeros((0,), dtype=float))
            continue
        arr = _to_numpy(fields)
        if arr.ndim == 1:
            arr = arr[:, None]
        elif arr.ndim >= 2:
            arr = arr.reshape((arr.shape[0], -1))
        totals = np.sum(arr, axis=1)
        processed.append(totals)
        max_fields = max(max_fields, totals.shape[0])
    if max_fields == 0:
        raise ValueError("No field channels found.")
    T = len(fields_sequence)
    mass = np.full((max_fields, T), np.nan, dtype=float)
    for step, totals in enumerate(processed):
        if totals.shape[0] == 0:
            continue
        mass[:totals.shape[0], step] = totals
    if field_names is None:
        field_names = [f"field_{i}" for i in range(max_fields)]
    else:
        field_names = list(field_names) + [f"field_{i}" for i in range(len(field_names), max_fields)]
    times = np.arange(T)
    fig: plt.Figure
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
    else:
        fig = ax.figure
    for fi in range(max_fields):
        ax.plot(times, mass[fi], label=field_names[fi])
    ax.set_xlabel("step")
    ax.set_ylabel("total field mass")
    ax.set_title("Field intensity over time")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig, ax