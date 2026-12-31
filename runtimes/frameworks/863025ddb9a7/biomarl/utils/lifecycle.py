# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Mapping

import jax.numpy as jnp


TIME_UNIT_TO_SECONDS: Mapping[str, float] = {
    "second": 1.0,
    "minute": 60.0,
    "hour": 3600.0,
    "day": 86400.0,
}


def duration_in_unit(duration: float, from_unit: str, to_unit: str) -> float:
    if from_unit not in TIME_UNIT_TO_SECONDS:
        raise ValueError(f"Unsupported time unit '{from_unit}'")
    if to_unit not in TIME_UNIT_TO_SECONDS:
        raise ValueError(f"Unsupported time unit '{to_unit}'")
    seconds = float(duration) * TIME_UNIT_TO_SECONDS[from_unit]
    return seconds / TIME_UNIT_TO_SECONDS[to_unit]


def hazard_to_step_probability(hazard, step_duration):
    hazard = jnp.clip(jnp.asarray(hazard), 0.0, jnp.inf)
    step_duration = jnp.clip(jnp.asarray(step_duration, dtype=hazard.dtype), 0.0, jnp.inf)
    return 1.0 - jnp.exp(-hazard * step_duration)


def clip_step_probability(probability):
    probability = jnp.asarray(probability)
    return jnp.clip(probability, 0.0, 1.0)


def refractory_mask(elapsed_time, refractory_time):
    elapsed_time = jnp.asarray(elapsed_time)
    refractory_time = jnp.asarray(refractory_time, dtype=elapsed_time.dtype)
    return elapsed_time >= refractory_time


def renewal_step_probability_from_probability(step_probability, elapsed_time, refractory_time):
    step_probability = clip_step_probability(step_probability)
    active = refractory_mask(elapsed_time, refractory_time)
    return jnp.where(active, step_probability.astype(step_probability.dtype), jnp.zeros_like(step_probability))


def renewal_step_probability(total_hazard, elapsed_time, refractory_time, step_duration):
    total_hazard = jnp.clip(jnp.asarray(total_hazard), 0.0, jnp.inf)
    active = refractory_mask(elapsed_time, refractory_time)
    p_active = hazard_to_step_probability(total_hazard, step_duration).astype(total_hazard.dtype)
    return jnp.where(active, p_active, jnp.zeros_like(p_active))


def steady_state_effective_rate(total_hazard, refractory_time):
    total_hazard = jnp.clip(jnp.asarray(total_hazard), 0.0, jnp.inf)
    refractory_time = jnp.clip(jnp.asarray(refractory_time, dtype=total_hazard.dtype), 0.0, jnp.inf)
    return total_hazard / (1.0 + total_hazard * refractory_time)


def steady_state_step_probability(total_hazard, refractory_time, step_duration):
    return hazard_to_step_probability(
        steady_state_effective_rate(total_hazard, refractory_time),
        step_duration,
    )


def steady_state_step_probability_from_probability(step_probability, refractory_time, step_duration):
    step_probability = clip_step_probability(step_probability)
    refractory_time = jnp.clip(jnp.asarray(refractory_time, dtype=step_probability.dtype), 0.0, jnp.inf)
    step_duration = jnp.asarray(step_duration, dtype=step_probability.dtype)
    safe_step_duration = jnp.maximum(step_duration, jnp.asarray(1e-12, dtype=step_probability.dtype))
    refractory_steps = refractory_time / safe_step_duration
    return step_probability / (1.0 + step_probability * refractory_steps)
