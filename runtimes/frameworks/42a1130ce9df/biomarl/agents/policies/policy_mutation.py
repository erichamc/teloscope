# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

from ...envs.core.perturbations import PolicyMutationState


POLICY_MUTATION_CODEBOOK_SIZE = 256
_POLICY_MUTATION_GAMMA_CODEBOOK_SEED = 0x5EED1234
_POLICY_MUTATION_BETA_CODEBOOK_SEED = 0xB37A4A11
_POLICY_MUTATION_GAMMA_SALT = jnp.uint32(0x9E3779B9)
_POLICY_MUTATION_BETA_SALT = jnp.uint32(0x7F4A7C15)


def normalize_rows(x, *, dtype=jnp.float32):
    x = jnp.asarray(x, dtype=dtype)
    rms = jnp.sqrt(jnp.maximum(jnp.mean(jnp.square(x), axis=-1, keepdims=True), jnp.asarray(1e-12, dtype=dtype)))
    return x / rms


def mix_u32(x):
    x = jnp.asarray(x, dtype=jnp.uint32)
    x = x + jnp.uint32(0x9E3779B9)
    x = (x ^ (x >> 16)) * jnp.uint32(0x85EBCA6B)
    x = (x ^ (x >> 13)) * jnp.uint32(0xC2B2AE35)
    return x ^ (x >> 16)


def build_policy_mutation_codebooks(latent_width: int, *, dtype=jnp.float32) -> Tuple[jnp.ndarray, jnp.ndarray]:
    gamma_codebook, beta_codebook = _cached_policy_mutation_codebooks(int(latent_width), jnp.dtype(dtype).name)
    return jnp.asarray(gamma_codebook, dtype=dtype), jnp.asarray(beta_codebook, dtype=dtype)


@lru_cache(maxsize=None)
def _cached_policy_mutation_codebooks(latent_width: int, dtype_name: str):
    dtype = np.dtype(dtype_name)
    gamma_rng = np.random.default_rng(_POLICY_MUTATION_GAMMA_CODEBOOK_SEED)
    beta_rng = np.random.default_rng(_POLICY_MUTATION_BETA_CODEBOOK_SEED)
    gamma_codebook = gamma_rng.standard_normal((POLICY_MUTATION_CODEBOOK_SIZE, latent_width), dtype=dtype)
    beta_codebook = beta_rng.standard_normal((POLICY_MUTATION_CODEBOOK_SIZE, latent_width), dtype=dtype)
    gamma_rms = np.sqrt(np.maximum(np.mean(np.square(gamma_codebook), axis=-1, keepdims=True), np.asarray(1e-12, dtype=dtype)))
    beta_rms = np.sqrt(np.maximum(np.mean(np.square(beta_codebook), axis=-1, keepdims=True), np.asarray(1e-12, dtype=dtype)))
    gamma_codebook = gamma_codebook / gamma_rms
    beta_codebook = beta_codebook / beta_rms
    return gamma_codebook, beta_codebook


def _policy_mutation_index(seed, salt):
    mixed = mix_u32(jnp.asarray(seed, dtype=jnp.uint32) ^ jnp.asarray(salt, dtype=jnp.uint32))
    return (mixed % jnp.uint32(POLICY_MUTATION_CODEBOOK_SIZE)).astype(jnp.int32)


def policy_mutation_deltas(
    policy_mutation: PolicyMutationState | None,
    latent_width: int,
    *,
    dtype=jnp.float32,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    if policy_mutation is None:
        zeros = jnp.zeros((0, latent_width), dtype=dtype)
        return zeros, zeros

    scale = jnp.asarray(policy_mutation.scale, dtype=dtype)
    if scale.ndim == 0:
        scale = scale[None]
    elif scale.ndim > 1:
        scale = scale.reshape((scale.shape[0], -1))[:, 0]
    batch_size = scale.shape[0]
    if batch_size == 0:
        zeros = jnp.zeros((0, latent_width), dtype=dtype)
        return zeros, zeros

    active = jnp.asarray(policy_mutation.active, dtype=jnp.bool_)
    if active.ndim == 0:
        active = jnp.broadcast_to(active[None], (batch_size,))
    elif active.ndim > 1:
        active = active.reshape((batch_size, -1))[:, 0]

    seed = jnp.asarray(policy_mutation.seed, dtype=jnp.uint32)
    if seed.ndim == 0:
        seed = jnp.broadcast_to(seed[None], (batch_size,))
    elif seed.ndim > 1:
        seed = seed.reshape((batch_size, -1))[:, 0]

    scale = jnp.where(active, scale, jnp.zeros_like(scale))
    zeros = jnp.zeros((batch_size, latent_width), dtype=dtype)

    def _compute_dirs(_):
        gamma_codebook, beta_codebook = build_policy_mutation_codebooks(latent_width, dtype=dtype)
        gamma_idx = _policy_mutation_index(seed, _POLICY_MUTATION_GAMMA_SALT)
        beta_idx = _policy_mutation_index(seed, _POLICY_MUTATION_BETA_SALT)
        scale_exp = scale[:, None]
        return gamma_codebook[gamma_idx] * scale_exp, beta_codebook[beta_idx] * scale_exp

    has_any = jnp.any(active) & jnp.any(scale != 0)
    return jax.lax.cond(has_any, _compute_dirs, lambda _: (zeros, zeros), operand=None)
