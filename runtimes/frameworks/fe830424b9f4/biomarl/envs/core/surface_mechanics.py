# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import NamedTuple, Optional

import jax.numpy as jnp


class SurfaceMechanicsPairStrength(NamedTuple):
    adhesion: jnp.ndarray
    repulsion: jnp.ndarray


def _mass_action_pair_strength(
    surface: jnp.ndarray,
    idx: jnp.ndarray,
    affinity: jnp.ndarray,
) -> jnp.ndarray:
    """Return directed pair scores `surface[i] @ affinity @ surface[j]`."""
    transformed = surface @ affinity
    neighbor_surface = surface[idx]
    return jnp.sum(transformed[:, None, :] * neighbor_surface, axis=-1)


def surface_mechanics_pair_strengths(
    surface: jnp.ndarray,
    idx: jnp.ndarray,
    mask: jnp.ndarray,
    adhesion_affinity: jnp.ndarray,
    repulsion_affinity: jnp.ndarray,
    *,
    adhesion_scale: float = 1.0,
    repulsion_scale: float = 1.0,
    max_pair_strength: Optional[float] = None,
) -> SurfaceMechanicsPairStrength:
    """Compute molecule-derived pair strengths for existing neighbor geometry.

    `surface` is `[total_agents, molecules]`; `idx` and `mask` are the directed
    neighbor slots from `NeighborGeometry`. Affinity matrices are static and
    aligned to the molecule axis.
    """
    if surface.shape[1] == 0 or idx.shape[1] == 0:
        zeros = jnp.zeros(idx.shape, dtype=surface.dtype)
        return SurfaceMechanicsPairStrength(adhesion=zeros, repulsion=zeros)

    surface_f = surface.astype(adhesion_affinity.dtype)
    adhesion = _mass_action_pair_strength(surface_f, idx, adhesion_affinity)
    repulsion = _mass_action_pair_strength(surface_f, idx, repulsion_affinity)
    adhesion = adhesion * jnp.asarray(float(adhesion_scale), dtype=surface_f.dtype)
    repulsion = repulsion * jnp.asarray(float(repulsion_scale), dtype=surface_f.dtype)

    if max_pair_strength is not None:
        limit = jnp.asarray(float(max_pair_strength), dtype=surface_f.dtype)
        adhesion = jnp.minimum(adhesion, limit)
        repulsion = jnp.minimum(repulsion, limit)

    adhesion = jnp.where(mask, jnp.maximum(adhesion, 0.0), 0.0)
    repulsion = jnp.where(mask, jnp.maximum(repulsion, 0.0), 0.0)
    return SurfaceMechanicsPairStrength(adhesion=adhesion, repulsion=repulsion)
