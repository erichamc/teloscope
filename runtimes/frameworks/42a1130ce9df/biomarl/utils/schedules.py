# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.nn as jnn
import jax.numpy as jnp


def schedule_field(schedule: Any, name: str, default=None):
    if hasattr(schedule, name):
        return getattr(schedule, name)
    if isinstance(schedule, Mapping):
        return schedule.get(name, default)
    return default


def _schedule_float(schedule: Any, name: str, default: float, *, schedule_name: str) -> float:
    value = schedule_field(schedule, name, default)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{schedule_name} '{name}' must be a float, got {value!r}"
        ) from exc


def _schedule_steps(schedule: Any, *, schedule_name: str) -> int:
    steps_raw = schedule_field(schedule, "steps", None)
    if steps_raw is None:
        return 1
    try:
        steps = int(steps_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{schedule_name} 'steps' must be an integer, got {steps_raw!r}"
        ) from exc
    return max(steps, 1)


def _sigmoid_progress(frac: jnp.ndarray, schedule: Any, *, schedule_name: str) -> jnp.ndarray:
    midpoint = _schedule_float(schedule, "midpoint", 0.5, schedule_name=schedule_name)
    if midpoint < 0.0 or midpoint > 1.0:
        raise ValueError(f"{schedule_name} 'midpoint' must lie in [0, 1], got {midpoint!r}")

    steepness = _schedule_float(schedule, "steepness", 3.0, schedule_name=schedule_name)
    if steepness <= 0.0:
        raise ValueError(f"{schedule_name} 'steepness' must be > 0, got {steepness!r}")

    midpoint_value = jnp.asarray(midpoint, dtype=frac.dtype)
    steepness_value = jnp.asarray(steepness, dtype=frac.dtype)
    zero = jnp.asarray(0.0, dtype=frac.dtype)
    one = jnp.asarray(1.0, dtype=frac.dtype)

    start_raw = jnn.sigmoid(steepness_value * (zero - midpoint_value))
    end_raw = jnn.sigmoid(steepness_value * (one - midpoint_value))
    current_raw = jnn.sigmoid(steepness_value * (frac - midpoint_value))
    progress = (current_raw - start_raw) / (end_raw - start_raw)
    return jnp.clip(progress, 0.0, 1.0)


def _cosine_progress(frac: jnp.ndarray) -> jnp.ndarray:
    half = jnp.asarray(0.5, dtype=frac.dtype)
    pi = jnp.asarray(jnp.pi, dtype=frac.dtype)
    return half - half * jnp.cos(pi * frac)


def scheduled_scalar(base_value: Any, schedule: Any, step_idx: Any, *, schedule_name: str) -> jnp.ndarray:
    base = jnp.asarray(base_value, dtype=jnp.float32)
    if schedule is None:
        return base

    enabled = bool(schedule_field(schedule, "enabled", False))
    if not enabled:
        return base

    kind = schedule_field(schedule, "kind", "linear")
    start = schedule_field(schedule, "start", None)
    end = schedule_field(schedule, "end", None)
    start_value = base if start is None else jnp.asarray(start, dtype=jnp.float32)
    end_value = base if end is None else jnp.asarray(end, dtype=jnp.float32)

    steps = _schedule_steps(schedule, schedule_name=schedule_name)
    step_value = jnp.asarray(0 if step_idx is None else step_idx, dtype=jnp.float32)
    frac = jnp.clip(step_value / jnp.asarray(steps, dtype=jnp.float32), 0.0, 1.0)

    if kind == "linear":
        progress = frac
    elif kind == "cosine":
        progress = _cosine_progress(frac)
    elif kind == "sigmoid":
        progress = _sigmoid_progress(frac, schedule, schedule_name=schedule_name)
    else:
        raise ValueError(f"Unsupported {schedule_name} kind '{kind}'")

    return start_value + (end_value - start_value) * progress
