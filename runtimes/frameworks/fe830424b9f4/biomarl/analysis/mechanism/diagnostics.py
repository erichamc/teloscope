# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Numerical building blocks for trusted, task-owned diagnostic evaluators.

These functions neither run a policy/environment nor infer physical semantics.
Support, state provenance, action relevance, and interventions remain explicit
task decisions. They do not calculate mechanism grades.
"""

from __future__ import annotations

import numpy as np
from math import prod


def _finite(value, name):
    value = np.asarray(value, dtype=float)
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite")
    return value


def policy_function_map(query, anchors, *, columns, axes, output_names, max_points=4096):
    """Joint response surfaces around observed contexts using forward queries only.

    ``anchors`` contains complete valid policy inputs, one row per selected
    trajectory/cell-type context. Replace selected columns by a Cartesian grid;
    retain every other input from that anchor. ``query`` is a caller-supplied
    development-domain adapter returning a (point,output) numeric array, e.g.
    distribution parameters or explicitly labeled conditional action summaries.
    It must enforce its actual input domain and must not run an environment.

    Anchor indices and complete query inputs are returned so callers can overlay
    observed occupancy and support diagnostics. Grid membership alone never
    certifies joint support. This helper does not authorize an interface or infer
    an input domain; use only a supplied development interface or trusted evaluator.
    """
    anchors = _finite(anchors, "anchors")
    if anchors.ndim != 2 or min(anchors.shape) < 1:
        raise ValueError("Function maps need nonempty anchor rows")
    if not columns or len(columns) != len(axes) or len(set(columns)) != len(columns):
        raise ValueError("Provide one axis per unique varied input")
    if any(type(c) is not int or not 0 <= c < anchors.shape[1] for c in columns):
        raise ValueError("Function-map input index out of range")
    values = [_finite(axis, "axis") for axis in axes]
    if any(axis.ndim != 1 or len(axis) == 0 for axis in values):
        raise ValueError("Function-map axes must be nonempty vectors")
    count = prod(len(axis) for axis in values)
    if type(max_points) is not int or max_points < 1 or count * len(anchors) > max_points:
        raise ValueError("Joint function map exceeds forward-query point budget")
    if not output_names or len(set(output_names)) != len(output_names):
        raise ValueError("Name the queried action/distribution outputs")
    grid = np.stack([x.ravel() for x in np.meshgrid(*values, indexing="ij")], axis=-1)
    inputs = np.repeat(anchors, count, axis=0)
    inputs[:, columns] = np.tile(grid, (len(anchors), 1))
    outputs = _finite(query(inputs.copy()), "policy outputs")
    if outputs.shape != (len(inputs), len(output_names)):
        raise ValueError("Forward-query result does not match points and named outputs")
    return {"observations": inputs.tolist(), "outputs": outputs.tolist(),
            "output_names": list(output_names), "varied_columns": list(columns),
            "anchor_indices": np.repeat(np.arange(len(anchors)), count).tolist(),
            "support": "not_assessed",
            "limitation": "Observed anchors and marginal axis ranges do not establish joint support of grid combinations."}


def action_errors(reference, symbolic, alive, *, channels, consequential):
    """Same-input coupled-action error, preserving independent episode units.

    Actions have shape (episode, time, cell, channel). ``alive`` masks inactive
    cells. Each episode receives equal weight after its live cell/time average.
    ``consequential`` is chosen from physical semantics before seeing errors;
    every channel is still reported. Stochastic samplers need appropriately
    coupled draws or a task-specific distribution comparison instead.
    """
    ref, sym = _finite(reference, "reference"), _finite(symbolic, "symbolic")
    mask = np.asarray(alive)
    if ref.ndim != 4 or ref.shape != sym.shape or mask.shape != ref.shape[:-1]:
        raise ValueError("Expected matching (episode,time,cell,channel) actions and live mask")
    if not np.isin(mask, [0, 1]).all() or min(ref.shape) < 1:
        raise ValueError("Actions must be nonempty and alive must be binary")
    if len(channels) != ref.shape[-1] or len(set(channels)) != len(channels):
        raise ValueError("Provide one unique name per action channel")
    if not consequential or set(consequential) - set(channels):
        raise ValueError("Declare the task's consequential channels")
    counts = mask.sum(axis=(1, 2))
    if (counts == 0).any():
        raise ValueError("Every episode needs a live observation")
    per_episode = (np.abs(ref - sym) * mask[..., None]).sum(axis=(1, 2)) / counts[:, None]
    chosen = [channels.index(name) for name in consequential]
    nuisance = [i for i, name in enumerate(channels) if name not in consequential]
    return {
        "channels": list(channels), "consequential_channels": list(consequential),
        "per_episode_mae": per_episode.tolist(),
        "mean_mae": dict(zip(channels, per_episode.mean(axis=0).tolist())),
        "consequential_max_per_episode": per_episode[:, chosen].max(axis=1).tolist(),
        "functional_max_per_episode": per_episode.max(axis=1).tolist(),
        "nuisance_max_per_episode": per_episode[:, nuisance].max(axis=1).tolist() if nuisance else [],
        "independent_unit": "episode; cell/time rows are correlated",
    }


def first_divergence(reference, symbolic, *, observables, tolerances, consecutive=1):
    """Earliest sustained physical discrepancy per episode, or None if absent.

    Traces have shape (episode,time,observable). Thresholds are in physical units
    and must be fixed before outcome inspection. Returned indices let evaluators
    select their actual states for same-state policy queries, store/flux checks,
    and short branched rollouts. No divergent state is fabricated here.
    """
    ref, sym = _finite(reference, "reference"), _finite(symbolic, "symbolic")
    tol = _finite(tolerances, "tolerances")
    if (ref.ndim != 3 or ref.shape != sym.shape or min(ref.shape) < 1 or
            tol.shape != (ref.shape[-1],) or (tol <= 0).any()):
        raise ValueError("Expected paired episode/time/observable traces and positive tolerances")
    if len(observables) != ref.shape[-1] or len(set(observables)) != len(observables):
        raise ValueError("Provide unique observable names")
    if type(consecutive) is not int or not 1 <= consecutive <= ref.shape[1]:
        raise ValueError("Invalid consecutive divergence window")
    error = np.abs(ref - sym)
    above = (error > tol).any(axis=-1)
    results = []
    for episode, flags in enumerate(above):
        windows = np.convolve(flags.astype(int), np.ones(consecutive, dtype=int), mode="valid")
        indices = np.flatnonzero(windows == consecutive)
        if not len(indices):
            results.append(None)
            continue
        step = int(indices[0])
        results.append({"episode": episode, "step": step,
                        "observables": [name for i, name in enumerate(observables) if error[episode, step, i] > tol[i]],
                        "reference": ref[episode, step].tolist(), "symbolic": sym[episode, step].tolist(),
                        "absolute_error": error[episode, step].tolist()})
    return results


def replace_sensor_group(observations, columns, *, mode, strength=1.0,
                         baseline=None, donor_observations=None, donor_indices=None):
    """Replace a jointly indexed sensor block without changing tensor shape.

    Modes: zero, mean (caller-supplied, optionally conditional baseline), donor.
    Donor indices select complete rows for all replaced columns together. For
    trajectory arrays (episode,time,cell,feature), indices select entire donor
    episodes, preserving within-episode temporal/spatial structure. Match donors
    beforehand using ``matched_donors`` or task-specific physical criteria.
    Neither a mean, donor, nor interpolated value is certified in-distribution.
    """
    obs = _finite(observations, "observations")
    if obs.ndim < 2 or not columns or len(set(columns)) != len(columns):
        raise ValueError("Provide observations and unique sensor columns")
    if any(type(c) is not int or not 0 <= c < obs.shape[-1] for c in columns):
        raise ValueError("Sensor index out of range")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Intervention strength must lie in [0,1]")
    selected = obs[..., columns]
    if mode == "zero":
        replacement = np.zeros_like(selected)
    elif mode == "mean":
        if baseline is None:
            raise ValueError("Mean clamping needs an explicit development baseline")
        replacement = np.broadcast_to(_finite(baseline, "baseline"), selected.shape)
    elif mode == "donor":
        donors = _finite(donor_observations, "donor observations")
        indices = np.asarray(donor_indices)
        if (donors.ndim != obs.ndim or donors.shape[1:] != obs.shape[1:] or
                indices.shape != (obs.shape[0],) or not np.issubdtype(indices.dtype, np.integer) or
                (indices < 0).any() or (indices >= len(donors)).any()):
            raise ValueError("Provide compatible donor rows/trajectories and one valid index per recipient")
        replacement = donors[indices][..., columns]
    else:
        raise ValueError("Unknown sensor replacement mode")
    result = obs.copy()
    result[..., columns] = selected + strength * (replacement - selected)
    return result


def matched_donors(retained, donor_retained, *, scales, max_distance, rng,
                   recipient_ids=None, donor_ids=None):
    """Sample observed donors near retained mechanism variables; report overlap.

    Inputs are one feature row per state or per trajectory summary. Fixed scales
    and a maximum Euclidean distance define the match. Supply IDs to exclude the
    same source state/trajectory. Unsupported recipients get index -1; callers
    must report them rather than silently substituting zero/mean or dropping
    them. Matching cannot resolve redundancy or establish physical feasibility.
    """
    x, donors = _finite(retained, "retained"), _finite(donor_retained, "donor retained")
    scale = _finite(scales, "scales")
    if (x.ndim != 2 or donors.ndim != 2 or x.shape[1] != donors.shape[1] or
            scale.shape != (x.shape[1],) or (scale <= 0).any() or
            not np.isfinite(max_distance) or max_distance < 0):
        raise ValueError("Invalid matching variables, scales, or support radius")
    if (recipient_ids is None) != (donor_ids is None):
        raise ValueError("Provide both recipient and donor provenance IDs")
    if recipient_ids is not None and (len(recipient_ids) != len(x) or len(donor_ids) != len(donors)):
        raise ValueError("Provenance IDs must match rows")
    indices, counts, distances = [], [], []
    for i, row in enumerate(x):
        distance = np.linalg.norm((donors - row) / scale, axis=1)
        eligible = distance <= max_distance
        if recipient_ids is not None:
            eligible &= np.asarray(donor_ids) != recipient_ids[i]
        choices = np.flatnonzero(eligible)
        chosen = int(rng.choice(choices)) if len(choices) else -1
        indices.append(chosen)
        counts.append(len(choices))
        distances.append(float(distance[chosen]) if chosen >= 0 else None)
    return {"indices": indices, "eligible_counts": counts, "distances": distances,
            "unsupported_count": counts.count(0),
            "limitation": "Support only in declared matching variables; no proof of joint support or signal irrelevance."}
