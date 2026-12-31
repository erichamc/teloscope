# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0


import jax.numpy as jnp


def reduce_neighbors(values, idx, mask, reducer="mean", quantile=0.5):
    """Reduce neighbor features, returning finite zeros for empty rows."""

    row_count = idx.shape[0]
    feature_count = values.shape[1]
    if idx.shape[1] == 0:
        return jnp.zeros((row_count, feature_count), dtype=values.dtype)

    gathered = values[idx]
    mask_expanded = mask[..., None]
    zeros = jnp.zeros_like(gathered)
    gathered_zeroed = jnp.where(mask_expanded, gathered, zeros)
    count_i = mask.sum(axis=1, keepdims=True)
    count = count_i.astype(values.dtype)
    safe_count = jnp.maximum(count, jnp.asarray(1.0, dtype=values.dtype))
    if reducer == "mean":
        mean = gathered_zeroed.sum(axis=1) / safe_count
        return jnp.where(count_i > 0, mean, jnp.zeros_like(mean))
    if reducer == "sum":
        return gathered_zeroed.sum(axis=1)
    if reducer == "count":
        return jnp.repeat(count, feature_count, axis=1)
    if reducer == "max":
        masked = jnp.where(
            mask_expanded,
            gathered,
            jnp.asarray(-jnp.inf, dtype=values.dtype),
        )
        maximum = jnp.max(masked, axis=1)
        return jnp.where(count_i > 0, maximum, jnp.zeros_like(maximum))
    if reducer == "quantile":
        masked = jnp.where(
            mask_expanded,
            gathered,
            jnp.asarray(jnp.inf, dtype=values.dtype),
        )
        sorted_values = jnp.sort(masked, axis=1)
        q = jnp.asarray(jnp.clip(quantile, 0.0, 1.0), dtype=values.dtype)
        rank = jnp.floor(q * jnp.maximum(count - 1.0, 0.0)).astype(jnp.int32)
        selected = jnp.take_along_axis(
            sorted_values,
            rank[:, :, None],
            axis=1,
        ).squeeze(axis=1)
        return jnp.where(count_i > 0, selected, jnp.zeros_like(selected))
    raise ValueError(f"unknown reducer {reducer}")
