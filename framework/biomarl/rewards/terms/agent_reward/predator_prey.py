# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax.numpy as jnp

from ..common import term_weight


def predator_capture_reward(pred_pos, prey_pos, pred_alive, prey_alive, radius):
    """Reward each predator by the number of live prey within capture radius."""
    if pred_pos.shape[1] == 0 or prey_pos.shape[1] == 0:
        return jnp.zeros((pred_pos.shape[0],), jnp.float32)
    diffs = pred_pos[:, None, :] - prey_pos[None, :, :]
    dist2 = jnp.sum(diffs ** 2, axis=-1)
    hits = (dist2 <= radius ** 2) & prey_alive[None, :]
    counts = jnp.sum(hits, axis=1).astype(jnp.float32)
    return jnp.where(pred_alive, counts, 0.0)


def prey_escape_reward(pred_pos, prey_pos, pred_alive, prey_alive, radius):
    """Reward each prey with 1 if no live predator is within radius, else 0."""
    if prey_pos.shape[1] == 0 or pred_pos.shape[1] == 0:
        return prey_alive.astype(jnp.float32)
    diffs = prey_pos[:, None, :] - pred_pos[None, :, :]
    dist2 = jnp.sum(diffs ** 2, axis=-1)
    close_pred = (dist2 <= radius ** 2) & pred_alive[None, :]
    any_close = jnp.any(close_pred, axis=1)
    esc = (~any_close) & prey_alive
    return esc.astype(jnp.float32)


def predator_capture_term(term, signals, _types):
    weight = term_weight(term)
    pred = term.predator_type
    prey = term.prey_type
    radius = float(term.radius or 1.0)
    rewards = weight * predator_capture_reward(
        signals["pos"][pred],
        signals["pos"][prey],
        signals["alive"][pred],
        signals["alive"][prey],
        radius,
    )
    return [(signals["agent_names"][pred], rewards)]


def prey_escape_term(term, signals, _types):
    weight = term_weight(term)
    pred = term.predator_type
    prey = term.prey_type
    radius = float(term.radius or 1.0)
    rewards = weight * prey_escape_reward(
        signals["pos"][pred],
        signals["pos"][prey],
        signals["alive"][pred],
        signals["alive"][prey],
        radius,
    )
    return [(signals["agent_names"][prey], rewards)]
