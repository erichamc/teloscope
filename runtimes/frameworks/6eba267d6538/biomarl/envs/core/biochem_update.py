# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0


import jax.numpy as jnp

MIN_DECAY_RATE = 1e-2


def _stable_linear_step(x, prod, decay, dt):
    """Advance ``dx/dt = prod - decay*x`` in FP32 with a stable exact step."""

    x32 = jnp.asarray(x, dtype=jnp.float32)
    prod32 = jnp.clip(jnp.asarray(prod, dtype=jnp.float32), 0.0, jnp.inf)
    decay32 = jnp.clip(
        jnp.asarray(decay, dtype=jnp.float32),
        jnp.asarray(MIN_DECAY_RATE, dtype=jnp.float32),
        jnp.inf,
    )
    dt32 = jnp.asarray(dt, dtype=jnp.float32)
    kdt = decay32 * dt32
    exp_term = jnp.exp(-kdt)
    one_minus = -jnp.expm1(-kdt)
    return jnp.clip(
        x32 * exp_term + (prod32 / decay32) * one_minus,
        0.0,
        jnp.inf,
    )


def update_surface(conc, prod, decay, dt):
    return _stable_linear_step(conc, prod, decay, dt)


def update_secreted_internal(conc, prod, decay, release, dt):
    # Treat release as a first-order efflux rate and return the integrated amount
    # released over the timestep so field deposition matches the internal-state update.
    # Evaluate both the state and integral in FP32. ``expm1`` preserves small
    # changes that disappear under ``1 - exp(-z)`` in reduced precision.
    conc32 = jnp.asarray(conc, dtype=jnp.float32)
    prod32 = jnp.clip(jnp.asarray(prod, dtype=jnp.float32), 0.0, jnp.inf)
    decay32 = jnp.asarray(decay, dtype=jnp.float32)
    release32 = jnp.clip(jnp.asarray(release, dtype=jnp.float32), 0.0, jnp.inf)
    dt32 = jnp.asarray(dt, dtype=jnp.float32)
    total_decay = jnp.clip(
        decay32 + release32,
        jnp.asarray(MIN_DECAY_RATE, dtype=jnp.float32),
        jnp.inf,
    )
    inv_decay = 1.0 / total_decay
    kdt = total_decay * dt32
    exp_term = jnp.exp(-kdt)
    one_minus = -jnp.expm1(-kdt)
    steady = prod32 * inv_decay
    next_c = (conc32 * exp_term + steady * one_minus).clip(0.0, jnp.inf)

    # Integral factors for c(t) = c0*exp(-kt) + steady*(1-exp(-kt)).
    # The direct ``1 - one_minus/kdt`` expression cancels for small kdt, so
    # use its Taylor expansion there.
    small_kdt = jnp.abs(kdt) < 1e-3
    phi1_direct = one_minus / kdt
    phi1_series = 1.0 + kdt * (
        -0.5 + kdt * (1.0 / 6.0 + kdt * (-1.0 / 24.0))
    )
    phi1 = jnp.where(small_kdt, phi1_series, phi1_direct)
    phi2_direct = 1.0 - phi1
    phi2_series = kdt * (
        0.5 + kdt * (-1.0 / 6.0 + kdt * (1.0 / 24.0))
    )
    phi2 = jnp.where(small_kdt, phi2_series, phi2_direct)
    released_amount = (
        release32 * dt32 * (conc32 * phi1 + steady * phi2)
    ).clip(0.0, jnp.inf)
    return next_c, released_amount


def update_receptors(conc, prod, decay, dt):
    return _stable_linear_step(conc, prod, decay, dt)
