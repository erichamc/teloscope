# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Bounded physical velocity density in the orthonormal frame of a local cue."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...envs.core.so2 import local_vectors


def _safe_norm(x):
    squared = jnp.sum(jnp.square(x), axis=-1)
    return jnp.where(squared > 0, jnp.sqrt(jnp.where(squared > 0, squared, 1.0)), 0.0)


class Velocity(NamedTuple):
    mean: jax.Array
    # Lower triangular factor of sum_i (sigma_i v_i)(sigma_i v_i)^T.
    xx: jax.Array
    yx: jax.Array
    yy: jax.Array
    rank: jax.Array


def distribution(obs, layout, weights, log_scales):
    cues = local_vectors(obs.astype(jnp.float32), layout)
    return from_cues(cues, weights, log_scales)


def from_cues(cues, weights, log_scales):
    """Use row Gram-Schmidt to avoid subtracting two nearly equal variances."""
    x, y = cues[..., 0], cues[..., 1]
    largest = jnp.max(jnp.abs(x), axis=-1)
    # Trigonometric roundoff in nominally collinear FP32 vectors is not a new direction.
    has_plane = jnp.max(jnp.abs(y), axis=-1) > 8 * jnp.finfo(jnp.float32).eps * largest
    y = jnp.where(has_plane[:, None], y, 0.0)
    mean = jnp.stack((jnp.sum(weights * x, axis=-1), jnp.sum(weights * y, axis=-1)), axis=-1)
    scale = jnp.exp(jnp.clip(log_scales, -10.0, 6.0))
    sx, sy = scale * x, scale * y
    xx = _safe_norm(sx)
    unit = sx / jnp.where(xx > 0, xx, 1.0)[:, None]
    yx = jnp.sum(sy * unit, axis=-1)
    yy = _safe_norm(sy - yx[:, None] * unit)
    rank = (xx > 0).astype(jnp.int32) + has_plane.astype(jnp.int32)
    return Velocity(mean, xx, yx, yy, rank)


def _log_volume(dist):
    return (jnp.log(jnp.where(dist.rank >= 1, dist.xx, 1.0))
            + jnp.log(jnp.where(dist.rank == 2, dist.yy, 1.0)))


def bound_velocity(raw, cap):
    """Map a cue-frame velocity into the open speed disk."""
    if cap <= 0:
        return jnp.zeros_like(raw)
    return raw / (1.0 + (_safe_norm(raw) / cap)[:, None])


def log_prob(velocity, dist, cap):
    """Density in physical speed units on the point, line or plane support."""
    if cap <= 0:
        return jnp.where(jnp.all(velocity == 0, axis=-1), 0.0, -jnp.inf)
    speed_fraction = _safe_norm(velocity) / cap
    inside = speed_fraction < 1.0
    remaining = jnp.where(inside, 1.0 - speed_fraction, 1.0)
    raw = velocity / remaining[:, None]
    delta = raw - dist.mean
    z0 = delta[:, 0] / jnp.where(dist.rank >= 1, dist.xx, 1.0)
    z1 = (delta[:, 1] - dist.yx * z0) / jnp.where(dist.rank == 2, dist.yy, 1.0)
    base = -0.5 * (dist.rank * jnp.log(2 * jnp.pi) + z0**2 + z1**2) - _log_volume(dist)
    # u -> u/(1 + |u|/cap) has determinant (1 - |v|/cap)^(rank + 1).
    density = base - (dist.rank + 1) * jnp.log(remaining)
    supported = ((dist.rank >= 1) | (velocity[:, 0] == 0)) & ((dist.rank == 2) | (velocity[:, 1] == 0))
    return jnp.where(inside & supported, density, -jnp.inf)


def sample(dist, cap, key):
    if cap <= 0:
        zeros = jnp.zeros_like(dist.xx)
        return jnp.zeros_like(dist.mean), zeros, zeros
    z = jax.random.normal(key, dist.mean.shape, dtype=jnp.float32)
    noise = jnp.stack((dist.xx * z[:, 0], dist.yx * z[:, 0] + dist.yy * z[:, 1]), axis=-1)
    raw = dist.mean + noise
    fraction = _safe_norm(raw) / cap
    velocity = bound_velocity(raw, cap)
    # Analytic Gaussian entropy plus a reparameterized estimate of the radial Jacobian.
    entropy = (0.5 * dist.rank * (1 + jnp.log(2 * jnp.pi))
               + _log_volume(dist) - (dist.rank + 1) * jnp.log1p(fraction))
    return velocity, log_prob(velocity, dist, cap), entropy
