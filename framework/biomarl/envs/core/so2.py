# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Rotation-invariant 2-D observations and local cue frames in mathematical (x, y)."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class SO2Layout:
    """Scalar and vector declarations in their original within-group order."""

    scalars: tuple[str, ...]
    vectors: tuple[str, ...]

    @classmethod
    def from_features(cls, features: Sequence[str]) -> "SO2Layout":
        if len(set(features)) != len(features):
            raise ValueError("Duplicate SO(2) observable declaration")
        scalars, vectors = [], []
        for feature in features:
            parts = feature.split(":")
            if parts[0] in ("grad", "contactdir"):
                if len(parts) != 2 or not parts[1]:
                    raise ValueError(f"SO(2) vector declarations take one channel: {feature}")
                vectors.append(feature)
            elif len(parts) == 3 and parts[1] and (
                parts[0] == "contact" or (parts[0] == "field" and parts[2] == "mean")
            ):
                scalars.append(feature)
            else:
                raise ValueError(f"Expected a local scalar or vector observable, got {feature!r}")
        return cls(tuple(scalars), tuple(vectors))

    @property
    def cues(self) -> tuple[str, ...]:
        """Mutation state has one entry per measured scalar or vector."""
        return self.scalars + self.vectors

    @property
    def sources(self) -> tuple[str, ...]:
        components = tuple(f"{v}:{a}" for v in self.vectors for a in ("x", "y"))
        return self.scalars + components

    @property
    def names(self) -> tuple[str, ...]:
        pairs = tuple(combinations(self.vectors, 2))
        norms = tuple(f"norm:{v}" for v in self.vectors)
        products = tuple(f"{kind}:{a}|{b}" for kind in ("dot", "cross") for a, b in pairs)
        return self.scalars + norms + products

    def split_sources(self, raw):
        s = len(self.scalars)
        return raw[..., :s], raw[..., s:].reshape((*raw.shape[:-1], len(self.vectors), 2))

    def scale_sources(self, raw, gains):
        s = len(self.scalars)
        component_gains = jnp.repeat(gains[..., s:], 2, axis=-1)
        return raw * jnp.concatenate((gains[..., :s], component_gains), axis=-1)

    def saves_replay_bytes(self, policy_dtype) -> bool:
        source_bytes = len(self.sources) * jnp.dtype(jnp.float32).itemsize
        encoded_bytes = len(self.names) * jnp.dtype(policy_dtype).itemsize
        return source_bytes < encoded_bytes

    def encode_sources(self, raw):
        """Recover the policy features of gathered PPO rows using the rollout encoder."""
        return encode(*self.split_sources(raw))


def encode(scalars, vectors):
    """One batched Gram matrix and oriented areas, retaining strict upper triangles."""
    v = vectors.astype(jnp.float32)
    x, y = v[..., 0], v[..., 1]
    gram = jnp.matmul(v, jnp.swapaxes(v, -1, -2), precision=jax.lax.Precision.HIGHEST)
    i, j = np.triu_indices(v.shape[-2], 1)
    norms = jnp.linalg.norm(v, axis=-1)
    crosses = x[..., i] * y[..., j] - y[..., i] * x[..., j]
    return jnp.concatenate((scalars, norms, gram[..., i, j], crosses), axis=-1)


def world_axis(vectors):
    """First strongest cue fixes an orthonormal basis; the zero span has no axis."""
    norms = jnp.linalg.norm(vectors, axis=-1)
    pivot = jnp.argmax(norms, axis=-1)
    v = vectors[jnp.arange(len(vectors)), pivot]
    length = jnp.max(norms, axis=-1, keepdims=True)
    return v / jnp.where(length > 0, length, 1.0)


def world_velocity_yx(local, axis):
    parallel, transverse = local[..., :1], local[..., 1:]
    perpendicular = jnp.stack((-axis[..., 1], axis[..., 0]), axis=-1)
    return (parallel * axis + transverse * perpendicular)[..., ::-1]


def local_vectors(obs, layout):
    """Recover all cues in the strongest cue's frame using its Gram/cross rows."""
    s, k = len(layout.scalars), len(layout.vectors)
    n_pairs = k * (k - 1) // 2
    norms = obs[:, s:s + k].astype(jnp.float32)
    pivot = jnp.argmax(norms, axis=1)
    if k == 1:
        return jnp.stack((norms, jnp.zeros_like(norms)), axis=-1)
    length = jnp.max(norms, axis=1, keepdims=True)
    dots = obs[:, s + k:s + k + n_pairs]
    areas = obs[:, s + k + n_pairs:s + k + 2 * n_pairs]

    # This integer table is static at trace time. Each cell only gathers its pivot row.
    i, j = np.triu_indices(k, 1)
    pair_index = np.zeros((k, k), dtype=np.int32)
    pair_index[i, j] = pair_index[j, i] = np.arange(n_pairs)
    index = jnp.asarray(pair_index)[pivot]
    channels = jnp.arange(k)[None, :]
    dot = jnp.take_along_axis(dots, index, axis=1)
    area = jnp.take_along_axis(areas, index, axis=1)
    divisor = jnp.where(length > 0, length, 1)
    x = jnp.where(channels == pivot[:, None], length, dot / divisor)
    y = jnp.sign(channels - pivot[:, None]) * area / divisor
    return jnp.stack((x, y), axis=-1)
