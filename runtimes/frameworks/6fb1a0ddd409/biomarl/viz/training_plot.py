# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Training metrics visualization for MAPPO runs.

This module provides a simple API to plot the per-update metrics returned
by the training loops (list of dicts). It uses matplotlib only (kept out of
core training path). Designed to be robust even if some metrics are NaN
or missing for certain updates (e.g., if a type had no alive agents).

Example:
    from biomarl.viz.training_plot import plot_training_logs, save_training_plot
    params, logs = mappo.train(env, exp)
    fig, axes = plot_training_logs(logs)
    save_training_plot(fig, "training.png")
"""
from __future__ import annotations
from typing import List, Dict, Iterable, Tuple
import math
import numpy as np
import matplotlib.pyplot as plt

# Public API -----------------------------------------------------------------
__all__ = [
    "extract_metric_matrix",
    "plot_training_logs",
    "save_training_plot",
]

def extract_metric_matrix(logs: List[Dict], metric_suffix: str) -> Tuple[np.ndarray, List[str]]:
    """Collect a matrix of shape [num_types, num_updates] for a given metric suffix.

    The training loop stores keys like "type.policy_loss". Provide metric_suffix
    e.g. "policy_loss" and this will group by type automatically.

    Returns (matrix, type_names).
    Missing values are filled with np.nan.
    """
    if not logs:
        return np.zeros((0,0)), []
    # discover all types that have the requested suffix
    types = set()
    for row in logs:
        for k in row.keys():
            if k == 'update':
                continue
            if k.endswith('.' + metric_suffix):
                types.add(k.split('.')[0])
    type_list = sorted(types)
    U = len(logs)
    M = len(type_list)
    mat = np.full((M, U), np.nan, dtype=float)
    for u, row in enumerate(logs):
        for i, t in enumerate(type_list):
            key = f"{t}.{metric_suffix}"
            if key in row:
                val = row[key]
                if val is not None:
                    try:
                        mat[i, u] = float(val)
                    except Exception:
                        pass
    return mat, type_list

def _nan_smooth(y: np.ndarray, window: int = 3) -> np.ndarray:
    if window <= 1:
        return y
    # simple NaN-aware moving average
    out = np.copy(y)
    for i in range(y.shape[0]):
        s = max(0, i - window + 1)
        seg = y[s:i+1]
        seg = seg[~np.isnan(seg)]
        out[i] = np.mean(seg) if seg.size>0 else np.nan
    return out

def plot_training_logs(logs: List[Dict], metrics: Iterable[str] = ("policy_loss","value_loss","entropy","loss"),
                       smooth_window: int = 1, sharex: bool = True):
    """Plot selected metrics over training updates.

    Returns (fig, axes_dict) where axes_dict maps metric name -> Axes.
    """
    if not logs:
        raise ValueError("No logs to plot.")
    updates = [row.get('update', i) for i,row in enumerate(logs)]
    n_metrics = len(tuple(metrics))
    ncols = 2 if n_metrics > 1 else 1
    nrows = math.ceil(n_metrics / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(5*ncols, 3.2*nrows), sharex=sharex)
    if not isinstance(axs, np.ndarray):
        axs = np.array([[axs]])
    axs = axs.flatten()
    axes_map = {}
    last_used = -1
    for idx, metric in enumerate(metrics):
        ax = axs[idx]
        mat, types = extract_metric_matrix(logs, metric)
        for ti, tname in enumerate(types):
            series = mat[ti]
            if smooth_window>1:
                series = _nan_smooth(series, smooth_window)
            ax.plot(updates, series, label=tname)
        ax.set_title(metric)
        ax.set_xlabel('update')
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
        if types:
            ax.legend(frameon=False, fontsize=9)
        axes_map[metric] = ax
        last_used = idx
    # hide any unused axes
    for j in range(last_used+1, len(axs)):
        axs[j].set_visible(False)
    fig.tight_layout()
    return fig, axes_map

def save_training_plot(fig, path: str, dpi: int = 120):
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
