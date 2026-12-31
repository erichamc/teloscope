# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compact action-applicability metadata shared by the env and MAPPO."""

from __future__ import annotations

import jax.numpy as jnp


LIFECYCLE_BIRTH_BIT = 1
LIFECYCLE_DIFFERENTIATE_BIT = 2
LIFECYCLE_DEATH_BIT = 4
LIFECYCLE_SCORE_WIDTH = 3


def set_lifecycle_score_bit(
    bits: jnp.ndarray,
    active: jnp.ndarray,
    bit: int,
) -> jnp.ndarray:
    """Set one lifecycle score bit wherever ``active`` is true."""
    bit_value = jnp.asarray(bit, dtype=jnp.uint8)
    return jnp.bitwise_or(bits, jnp.where(active, bit_value, jnp.uint8(0)))


def sum_lifecycle_scores(
    birth: jnp.ndarray,
    differentiate: jnp.ndarray,
    death: jnp.ndarray,
    bits: jnp.ndarray,
) -> jnp.ndarray:
    """Gate separate lifecycle scores directly from the packed bitfield."""
    bits = jnp.asarray(bits, dtype=jnp.uint8)
    dtype = birth.dtype
    birth_active = (
        jnp.bitwise_and(bits, jnp.uint8(LIFECYCLE_BIRTH_BIT)) != 0
    ).astype(dtype)
    differentiate_active = (
        jnp.bitwise_and(bits, jnp.uint8(LIFECYCLE_DIFFERENTIATE_BIT)) != 0
    ).astype(dtype)
    death_active = (
        jnp.bitwise_and(bits, jnp.uint8(LIFECYCLE_DEATH_BIT)) != 0
    ).astype(dtype)
    return (
        birth * birth_active
        + differentiate * differentiate_active
        + death * death_active
    )
