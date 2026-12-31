# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
from flax import struct


def sample_focal_center(key, *, x, y, x_range, y_range):
    """Sample one center in (x, y) order, with independent optional axis ranges."""
    key_x, key_y = jax.random.split(key)

    def sample_axis(axis_key, fixed, bounds):
        if bounds is None:
            return jnp.asarray(fixed, dtype=jnp.float32)
        low, high = bounds
        if low == high:
            return jnp.asarray(low, dtype=jnp.float32)
        return jax.random.uniform(axis_key, (), minval=low, maxval=high, dtype=jnp.float32)

    return sample_axis(key_x, x, x_range), sample_axis(key_y, y, y_range)


def focal_overlap_mask(pos, cell_radius, *, kind, x, y, radius, width, height, angle_degrees):
    """Intersect physical cell discs with a closed, nonperiodic 2-D region.

    Positions are stored as (y, x). Positive angles rotate +x toward +y.
    The caller must mask dead slots and validate the static region parameters.
    """
    dx = pos[:, 1] - x
    dy = pos[:, 0] - y
    if kind == "disc":
        return dx * dx + dy * dy <= jnp.square(radius + cell_radius)
    if kind != "rectangle":
        raise ValueError(f"Unknown focal region kind: {kind}")
    angle = jnp.deg2rad(jnp.asarray(angle_degrees, dtype=pos.dtype))
    cos_angle, sin_angle = jnp.cos(angle), jnp.sin(angle)
    local_x = cos_angle * dx + sin_angle * dy
    local_y = -sin_angle * dx + cos_angle * dy
    # Distance to the nearest rectangle point gives exact rounded corners.
    outside_x = jnp.maximum(jnp.abs(local_x) - width / 2.0, 0.0)
    outside_y = jnp.maximum(jnp.abs(local_y) - height / 2.0, 0.0)
    return outside_x * outside_x + outside_y * outside_y <= jnp.square(cell_radius)

@struct.dataclass
class PolicyMutationState:
    active: jnp.ndarray
    seed: jnp.ndarray
    scale: jnp.ndarray


@struct.dataclass
class ActionScaleMutationState:
    surface_prod_mask: jnp.ndarray
    surface_prod_val: jnp.ndarray
    surface_decay_mask: jnp.ndarray
    surface_decay_val: jnp.ndarray
    secreted_prod_mask: jnp.ndarray
    secreted_prod_val: jnp.ndarray
    secreted_decay_mask: jnp.ndarray
    secreted_decay_val: jnp.ndarray
    secreted_release_mask: jnp.ndarray
    secreted_release_val: jnp.ndarray
    receptor_prod_mask: jnp.ndarray
    receptor_prod_val: jnp.ndarray
    receptor_decay_mask: jnp.ndarray
    receptor_decay_val: jnp.ndarray
    field_endocytosis_mask: jnp.ndarray
    field_endocytosis_val: jnp.ndarray


@struct.dataclass
class MutationState:
    surf_mask: jnp.ndarray
    surf_val: jnp.ndarray
    sec_mask: jnp.ndarray
    sec_val: jnp.ndarray
    rec_mask: jnp.ndarray
    rec_val: jnp.ndarray
    tf_mask: jnp.ndarray
    tf_val: jnp.ndarray
    obs_mask: jnp.ndarray
    obs_val: jnp.ndarray
    lifecycle_mask: jnp.ndarray
    lifecycle_val: jnp.ndarray
    policy: PolicyMutationState
    action_scale: ActionScaleMutationState


def init_policy_mutation_state(N: int, dtype=jnp.float16) -> PolicyMutationState:
    return PolicyMutationState(
        active=jnp.zeros((N,), dtype=jnp.bool_),
        seed=jnp.zeros((N,), dtype=jnp.int32),
        scale=jnp.zeros((N,), dtype=dtype),
    )


def init_action_scale_mutation_state(N: int, widths=None, dtype=jnp.float16) -> ActionScaleMutationState:
    widths = {} if widths is None else dict(widths)

    def _zeros(head: str):
        return jnp.zeros((N, int(widths.get(head, 0))), dtype)

    def _mask(head: str):
        return jnp.zeros((N, int(widths.get(head, 0))), bool)

    return ActionScaleMutationState(
        surface_prod_mask=_mask("surface_prod"),
        surface_prod_val=_zeros("surface_prod"),
        surface_decay_mask=_mask("surface_decay"),
        surface_decay_val=_zeros("surface_decay"),
        secreted_prod_mask=_mask("secreted_prod"),
        secreted_prod_val=_zeros("secreted_prod"),
        secreted_decay_mask=_mask("secreted_decay"),
        secreted_decay_val=_zeros("secreted_decay"),
        secreted_release_mask=_mask("secreted_release"),
        secreted_release_val=_zeros("secreted_release"),
        receptor_prod_mask=_mask("receptor_prod"),
        receptor_prod_val=_zeros("receptor_prod"),
        receptor_decay_mask=_mask("receptor_decay"),
        receptor_decay_val=_zeros("receptor_decay"),
        field_endocytosis_mask=_mask("field_endocytosis"),
        field_endocytosis_val=_zeros("field_endocytosis"),
    )


def init_mutation_state(N: int, L: int, P: int, R: int, K: int, O: int, action_scale_widths=None, dtype=jnp.float16):
    zeros_lp = jnp.zeros((N, L), dtype)
    zeros_p = jnp.zeros((N, P), dtype)
    zeros_r = jnp.zeros((N, R), dtype)
    zeros_k = jnp.zeros((N, K), dtype)
    zeros_o = jnp.zeros((N, O), dtype)
    zeros_lifecycle = jnp.zeros((N, 2), dtype)
    mask_lp = jnp.zeros((N, L), bool)
    mask_p = jnp.zeros((N, P), bool)
    mask_r = jnp.zeros((N, R), bool)
    mask_k = jnp.zeros((N, K), bool)
    mask_o = jnp.zeros((N, O), bool)
    mask_lifecycle = jnp.zeros((N, 2), bool)
    return MutationState(
        surf_mask=mask_lp, surf_val=zeros_lp,
        sec_mask=mask_p, sec_val=zeros_p,
        rec_mask=mask_r, rec_val=zeros_r,
        tf_mask=mask_k, tf_val=zeros_k,
        obs_mask=mask_o, obs_val=zeros_o,
        lifecycle_mask=mask_lifecycle, lifecycle_val=zeros_lifecycle,
        policy=init_policy_mutation_state(N, dtype=dtype),
        action_scale=init_action_scale_mutation_state(N, action_scale_widths, dtype=dtype),
    )


def apply_channel_mutations(
    rng,
    values,
    mask,
    pinned_vals,
    candidate_idx,
    per_step_prob,
    per_agent_prob,
    value_sampler,
    eligible_agents=None,
    allow_remutation=False,
):
    """Vectorized mutation application for one biochemical group.

    Args:
      rng: jax.random.PRNGKey
      values: [N, C] current values (not yet pinned)
      mask: [N, C] bool existing mutation mask
      pinned_vals: [N, C] float existing pinned values
      candidate_idx: [G] indices within C allowed to mutate
      per_step_prob: scalar probability that mutation process triggers globally this step
      per_agent_prob: scalar probability per (alive) agent-channel when global trigger passes
      value_sampler: function(rng, shape)-> sampled values in allowed channel range
      eligible_agents: optional [N] bool mask indicating which agents participate
        in the per-agent Bernoulli draw. When None, all agents are eligible.
      allow_remutation: when True, candidate channels already marked mutated
        remain eligible for new mutation draws.
    Returns: (new_values, new_mask, new_pinned_vals, hit_mask)
    """
    G = candidate_idx.shape[0]
    value_dtype = values.dtype
    # Keep mutation pin buffers in sync with the live value dtype to avoid lax.cond mismatches.
    if pinned_vals.dtype != value_dtype:
        pinned_vals = pinned_vals.astype(value_dtype)
    if G == 0:
        return values, mask, pinned_vals, jnp.zeros_like(mask, dtype=jnp.bool_)
    if eligible_agents is None:
        eligible_agents = jnp.ones((values.shape[0],), dtype=jnp.bool_)
    else:
        eligible_agents = eligible_agents.astype(jnp.bool_)
    # Global gate
    rng, k_gate, k_agents, k_vals = jax.random.split(rng, 4)
    gate = jax.random.uniform(k_gate, ()) < per_step_prob
    def _do():
        # Sample Bernoulli per agent per candidate channel.
        # By default, already-mutated channels are excluded.
        if allow_remutation:
            mutable_submask = eligible_agents[:, None]  # [N,G]
        else:
            mutable_submask = (~mask[:, candidate_idx]) & eligible_agents[:, None]  # [N,G]
        # Bernoulli draws
        u = jax.random.uniform(k_agents, mutable_submask.shape)
        new_hits = (u < per_agent_prob) & mutable_submask
        any_new = jnp.any(new_hits)
        def _apply_hits():
            # Sample new values for each hit
            sampled = value_sampler(k_vals, new_hits.shape)
            # Scatter into full pinned_vals
            full_hits = jnp.zeros_like(mask)
            full_hits = full_hits.at[:, candidate_idx].set(new_hits)
            full_sampled = jnp.zeros_like(pinned_vals)
            full_sampled = full_sampled.at[:, candidate_idx].set(sampled)
            new_mask = mask | full_hits
            new_pinned = jnp.where(full_hits, full_sampled, pinned_vals)
            # Enforce pinning immediately
            new_values = jnp.where(new_mask, new_pinned, values)
            return new_values, new_mask, new_pinned, full_hits
        return jax.lax.cond(
            any_new,
            _apply_hits,
            lambda: (values, mask, pinned_vals, jnp.zeros_like(mask, dtype=jnp.bool_)),
        )
    return jax.lax.cond(
        gate,
        _do,
        lambda: (values, mask, pinned_vals, jnp.zeros_like(mask, dtype=jnp.bool_)),
    )


def apply_one_hot_channel_mutations(
    rng,
    values,
    mask,
    pinned_vals,
    candidate_idx,
    per_step_prob,
    per_agent_prob,
    active_value=1.0,
    eligible_agents=None,
    allow_remutation=False,
):
    """Pin a candidate-channel group to one active channel per mutation event.

    The Bernoulli event is sampled once per eligible agent. Every candidate
    channel is then marked mutated, with one uniformly selected channel pinned
    to ``active_value`` and the remainder pinned to zero.
    """
    group_width = candidate_idx.shape[0]
    value_dtype = values.dtype
    if pinned_vals.dtype != value_dtype:
        pinned_vals = pinned_vals.astype(value_dtype)
    if group_width == 0:
        return values, mask, pinned_vals, jnp.zeros_like(mask, dtype=jnp.bool_)
    if eligible_agents is None:
        eligible_agents = jnp.ones((values.shape[0],), dtype=jnp.bool_)
    else:
        eligible_agents = eligible_agents.astype(jnp.bool_)

    _, gate_key, agent_key, choice_key = jax.random.split(rng, 4)
    gate = jax.random.uniform(gate_key, ()) < per_step_prob

    def _no_change():
        return values, mask, pinned_vals, jnp.zeros_like(mask, dtype=jnp.bool_)

    def _apply():
        if allow_remutation:
            mutable_agents = eligible_agents
        else:
            already_mutated = jnp.any(mask[:, candidate_idx], axis=1)
            mutable_agents = eligible_agents & ~already_mutated
        agent_hits = (
            jax.random.uniform(agent_key, mutable_agents.shape) < per_agent_prob
        ) & mutable_agents
        choices = jax.random.randint(
            choice_key,
            (values.shape[0],),
            minval=0,
            maxval=group_width,
        )
        one_hot = jax.nn.one_hot(choices, group_width, dtype=value_dtype)
        sampled = one_hot * jnp.asarray(active_value, dtype=value_dtype)
        group_hits = jnp.broadcast_to(agent_hits[:, None], sampled.shape)
        full_hits = jnp.zeros_like(mask).at[:, candidate_idx].set(group_hits)
        full_sampled = jnp.zeros_like(pinned_vals).at[:, candidate_idx].set(sampled)
        next_mask = mask | full_hits
        next_pinned = jnp.where(full_hits, full_sampled, pinned_vals)
        next_values = jnp.where(next_mask, next_pinned, values)
        return next_values, next_mask, next_pinned, full_hits

    return jax.lax.cond(gate, _apply, _no_change)


def enforce_pinning(values, mask, pinned_vals):
    return jnp.where(mask, pinned_vals, values)


def apply_policy_mutation(
    rng,
    policy: PolicyMutationState,
    *,
    per_step_prob,
    per_agent_prob,
    scale_min,
    scale_max,
    eligible_agents=None,
    allow_remutation=False,
):
    """Apply clone-persistent policy mutation state updates."""
    active = policy.active
    seed = policy.seed
    scale = policy.scale
    if eligible_agents is None:
        eligible_agents = jnp.ones_like(active, dtype=jnp.bool_)
    else:
        eligible_agents = eligible_agents.astype(jnp.bool_)

    rng, k_gate, k_agents, k_seed, k_scale = jax.random.split(rng, 5)
    gate = jax.random.uniform(k_gate, ()) < per_step_prob

    def _no_change():
        return policy, jnp.zeros_like(active, dtype=jnp.bool_)

    def _apply():
        mutable = eligible_agents if allow_remutation else (eligible_agents & ~active.astype(jnp.bool_))
        hits = (jax.random.uniform(k_agents, active.shape) < per_agent_prob) & mutable
        any_hits = jnp.any(hits)

        def _apply_hits():
            new_seed = jax.random.randint(
                k_seed,
                seed.shape,
                minval=1,
                maxval=jnp.iinfo(jnp.int32).max,
                dtype=jnp.int32,
            )
            sampled_scale = jax.random.uniform(
                k_scale,
                scale.shape,
                minval=jnp.asarray(scale_min, dtype=scale.dtype),
                maxval=jnp.asarray(scale_max, dtype=scale.dtype),
                dtype=scale.dtype,
            )
            if float(scale_min) == float(scale_max):
                sampled_scale = jnp.full(scale.shape, jnp.asarray(scale_min, dtype=scale.dtype), dtype=scale.dtype)
            next_active = active | hits
            next_seed = jnp.where(hits, new_seed, seed)
            next_scale = jnp.where(hits, sampled_scale, scale)
            return PolicyMutationState(active=next_active, seed=next_seed, scale=next_scale), hits

        return jax.lax.cond(any_hits, _apply_hits, _no_change)

    return jax.lax.cond(gate, _apply, _no_change)


def apply_action_scale_mutations(
    rng,
    mask,
    scale_vals,
    candidate_idx,
    *,
    std,
    per_step_prob,
    per_agent_prob,
    eligible_agents=None,
    allow_remutation=False,
):
    """Apply clone-persistent multiplicative action-scale updates for one rate head."""
    G = candidate_idx.shape[0]
    full_candidate_width = G == mask.shape[1]

    def _no_change():
        return mask, scale_vals, jnp.zeros_like(mask, dtype=jnp.bool_)

    if G == 0 or float(per_step_prob) <= 0.0 or float(per_agent_prob) <= 0.0:
        return _no_change()
    if eligible_agents is None:
        eligible_agents = jnp.ones((mask.shape[0],), dtype=jnp.bool_)
    else:
        eligible_agents = eligible_agents.astype(jnp.bool_)

    needs_gate_rng = float(per_step_prob) < 1.0
    needs_agent_rng = float(per_agent_prob) < 1.0
    needs_scale_rng = float(std) != 0.0
    key_count = int(needs_gate_rng) + int(needs_agent_rng) + int(needs_scale_rng)
    split_keys = jax.random.split(rng, key_count) if key_count else ()
    key_pos = 0
    k_gate = split_keys[key_pos] if needs_gate_rng else None
    key_pos += int(needs_gate_rng)
    k_agents = split_keys[key_pos] if needs_agent_rng else None
    key_pos += int(needs_agent_rng)
    k_scale = split_keys[key_pos] if needs_scale_rng else None

    def _apply():
        if allow_remutation:
            target_shape = mask.shape if full_candidate_width else (mask.shape[0], G)
            mutable_submask = jnp.broadcast_to(eligible_agents[:, None], target_shape)
        elif full_candidate_width:
            mutable_submask = (~mask) & eligible_agents[:, None]
        else:
            mutable_submask = (~mask[:, candidate_idx]) & eligible_agents[:, None]
        if float(per_agent_prob) >= 1.0:
            hits = mutable_submask
        else:
            hits = (jax.random.uniform(k_agents, mutable_submask.shape) < per_agent_prob) & mutable_submask
        any_hits = jnp.any(hits)

        def _apply_hits():
            if float(std) == 0.0:
                sampled = jnp.ones(hits.shape, dtype=scale_vals.dtype)
            else:
                noise = jax.random.normal(k_scale, hits.shape, dtype=scale_vals.dtype)
                sampled = jnp.asarray(1.0, dtype=scale_vals.dtype) + jnp.asarray(std, dtype=scale_vals.dtype) * noise
            if full_candidate_width:
                next_mask = mask | hits
                next_vals = jnp.where(hits, sampled, scale_vals)
                return next_mask, next_vals, hits
            full_hits = jnp.zeros_like(mask, dtype=jnp.bool_)
            full_hits = full_hits.at[:, candidate_idx].set(hits)
            full_sampled = jnp.zeros_like(scale_vals)
            full_sampled = full_sampled.at[:, candidate_idx].set(sampled)
            next_mask = mask | full_hits
            next_vals = jnp.where(full_hits, full_sampled, scale_vals)
            return next_mask, next_vals, full_hits

        return jax.lax.cond(any_hits, _apply_hits, _no_change)

    if float(per_step_prob) >= 1.0:
        return _apply()
    gate = jax.random.uniform(k_gate, ()) < per_step_prob
    return jax.lax.cond(gate, _apply, _no_change)


def apply_lifecycle_mutations(
    rng,
    mask,
    pinned_vals,
    candidate_idx,
    candidate_vals,
    per_step_prob,
    per_agent_prob,
    eligible_agents=None,
    allow_remutation=False,
):
    """Apply clone-persistent lifecycle action pins as one event per agent.

    Unlike biochemical channel mutation, lifecycle mutation should set all
    configured action pins together: e.g. p_birth=1 and p_die=0 are one mutant
    phenotype, not two independently sampled channel hits.
    """
    G = candidate_idx.shape[0]
    if G == 0:
        return mask, pinned_vals, jnp.zeros((mask.shape[0],), dtype=jnp.bool_)
    if eligible_agents is None:
        eligible_agents = jnp.ones((mask.shape[0],), dtype=jnp.bool_)
    else:
        eligible_agents = eligible_agents.astype(jnp.bool_)

    rng, k_gate, k_agents = jax.random.split(rng, 3)
    gate = jax.random.uniform(k_gate, ()) < per_step_prob

    def _no_change():
        return mask, pinned_vals, jnp.zeros((mask.shape[0],), dtype=jnp.bool_)

    def _apply():
        if allow_remutation:
            mutable = eligible_agents
        else:
            mutable = eligible_agents & ~jnp.any(mask[:, candidate_idx], axis=1)
        hits = (jax.random.uniform(k_agents, mutable.shape) < per_agent_prob) & mutable
        any_hits = jnp.any(hits)

        def _apply_hits():
            full_hits = jnp.zeros_like(mask, dtype=jnp.bool_)
            hit_updates = jnp.broadcast_to(hits[:, None], (mask.shape[0], G))
            full_hits = full_hits.at[:, candidate_idx].set(hit_updates)
            full_vals = jnp.zeros_like(pinned_vals)
            vals = candidate_vals[candidate_idx].astype(pinned_vals.dtype)
            val_updates = jnp.broadcast_to(vals[None, :], (mask.shape[0], G))
            full_vals = full_vals.at[:, candidate_idx].set(val_updates)
            next_mask = mask | full_hits
            next_vals = jnp.where(full_hits, full_vals, pinned_vals)
            return next_mask, next_vals, hits

        return jax.lax.cond(any_hits, _apply_hits, _no_change)

    return jax.lax.cond(gate, _apply, _no_change)
