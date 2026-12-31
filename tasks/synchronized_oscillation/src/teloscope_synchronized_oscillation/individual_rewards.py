# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Individual oscillation credit using existing MAPPO episode buffers.

Global v2 rewards remain unchanged. Neighbors are other A cells within the
physical interaction range at the scored window's final pre-action state.
"""
import jax
import jax.numpy as jnp
from biomarl.rewards import RewardDefinition
from .progress_rewards import ProgressParams, ENTRAINED, cycle_fit, targets, _validate as validate_progress
from .rewards import PROVIDER, secretion_reader


def cell_components(values, theta, recent, previous, p):
    q, u, amp = cycle_fit(values, theta, recent, p)
    old_q, old_u, old_amp = cycle_fit(values, theta, previous, p)
    pooled_q, pooled_u, _ = cycle_fit(values, theta, recent | previous, p)
    two_complete = (jnp.sum(previous, axis=0) >= jnp.sum(recent, axis=0))[:, None]
    quality = jnp.where(two_complete, pooled_q, q)
    phase = jnp.where(two_complete[..., None], pooled_u, u)
    agreement = jnp.clip((1 + jnp.sum(u * old_u, axis=-1)) / 2, 0., 1.) ** 2
    balance = (2 * jnp.minimum(amp, old_amp) / jnp.maximum(amp + old_amp, 1e-8)) ** 2
    persistence = jnp.minimum(jnp.minimum(q, old_q), pooled_q) * agreement * balance
    return quality, phase, persistence


def neighbor_synchrony(quality, phase, positions, valid, radius):
    """Mean pair agreement for each focal cell; shape [environment, cell]."""
    delta = positions[:, :, None, :] - positions[:, None, :, :]
    neighbors = jnp.sum(delta * delta, axis=-1) <= radius ** 2
    neighbors &= ~jnp.eye(quality.shape[-1], dtype=bool)[None]
    neighbors &= valid[:, :, None] & valid[:, None, :]
    dot = jnp.sum(phase[:, :, None, :] * phase[:, None, :, :], axis=-1)
    agreement = jnp.clip((1 + dot) / 2, 0., 1.) ** 2
    weight = jnp.sqrt(jnp.maximum(quality[:, :, None] * quality[:, None, :], 0.))
    count = jnp.sum(neighbors, axis=-1)
    return jnp.sum(jnp.where(neighbors, weight * agreement, 0.), axis=-1) / jnp.maximum(count, 1)


def rolling_individual(values, positions, alive, life_id, done_env, keys, p, radius):
    length = values.shape[0]
    periods, starts, offsets, known = targets(length, keys)
    width = 72 if ENTRAINED else 24
    padded = [jnp.pad(a, ((width-1, 0), (0, 0), (0, 0))) for a in (values, alive, life_id)]
    dones = jnp.pad(done_env, ((width-1, 0), (0, 0)))

    def at_end(_, end):
        x, a, ids = [jax.lax.dynamic_slice_in_dim(v, end, width, axis=0) for v in padded]
        boundaries = jax.lax.dynamic_slice_in_dim(dones, end, width, axis=0)
        time = (end - jnp.arange(width-1, -1, -1))[:, None]
        period = periods[end]; start = starts[end]
        cycle = jnp.ceil(period).astype(jnp.int32)
        recent = (time >= end+1-cycle) & (time >= start) & (time >= 0)
        previous = (time >= end+1-2*cycle) & (time < end+1-cycle) & (time >= start) & (time >= 0)
        both = recent | previous

        def valid(mask):
            lives_valid = jnp.all(~mask[..., None] | (a & (ids == ids[-1:])), axis=0)
            no_boundary = ~jnp.any(mask[:-1] & boundaries[:-1], axis=0)
            return lives_valid & no_boundary[:, None]

        complete = jnp.sum(recent, axis=0) == cycle
        two_complete = complete & (jnp.sum(previous, axis=0) == cycle)
        fit_valid = jnp.where(two_complete[:, None], valid(both), valid(recent))
        quality_valid = (known[end] & complete)[:, None] & fit_valid
        persistence_valid = ((known[end] & two_complete & (end+1-2*cycle >= offsets[end]))[:, None]
                             & valid(both))
        theta = 2*jnp.pi*(time-start)/period
        q, phase, persist = cell_components(x, theta, recent, previous, p)
        q = jnp.where(quality_valid, q, 0.)
        synch = neighbor_synchrony(q, phase, positions[end], quality_valid, radius)
        return None, (q, synch, jnp.where(persistence_valid, persist, 0.), persistence_valid)

    q, synch, persist, eligible = jax.lax.scan(at_end, None, jnp.arange(length))[1]
    return dict(quality=q, synchrony=synch, persistence=persist, eligible=eligible)


def position_reader(experiment, type_name):
    from biomarl.envs.adapter.marl_env import BioMAREnv
    env = BioMAREnv(experiment)
    spec = env.agent_critic_feature_spec(type_name)
    offset = 0
    for block in spec.blocks:
        if block.source == 'PopulationState.pos':
            if block.transform != '2*clip(x,0,L)/L-1':
                raise ValueError('Individual oscillation rewards require non-wrapping position features')
            break
        offset += block.width
    else:
        raise ValueError('Individual oscillation rewards require compact critic positions')
    size = jnp.asarray(experiment.world.size[:experiment.world.dim], dtype=jnp.float32)
    radius = 2 * env.type_static[type_name].cell_radius + experiment.biophysics.adhesion_pad

    def read(cells):
        if cells.critic_extras is None:
            raise ValueError('Individual oscillation rewards require MAPPO compact_state buffers')
        return (cells.critic_extras[..., offset:offset+block.width].astype(jnp.float32) + 1) * size / 2
    return read, radius


def _builder(experiment, _name, term, term_index):
    p = term.params
    read = secretion_reader(experiment, p)
    read_positions, radius = position_reader(experiment, p.type_name)

    def episode_reward_fn(traj_by_t, traj_global, env_state):
        cells = traj_by_t[p.type_name]
        keys = jax.vmap(lambda k: jax.random.fold_in(k, 0))(env_state.exo_key)
        scores = rolling_individual(read(cells), read_positions(cells), cells.alive, cells.life_id,
                                    traj_global.done_env, keys, p, radius)
        reward = term.weight * scores[p.component]
        full_episode = env_state.step_idx[None, :, None] == cells.actions.shape[0]
        reward = jnp.where(full_episode, reward, 0.)
        previous = cells.reward_terms[..., term_index]
        updated = cells.replace(rewards=cells.rewards-previous+reward,
                                reward_terms=cells.reward_terms.at[..., term_index].set(reward))
        return {**traj_by_t, p.type_name: updated}, traj_global
    return episode_reward_fn


def _zero(term, signals, types):
    return [(signals['agent_names'][name], jnp.zeros_like(signals['alive'][name], dtype=jnp.float32))
            for name in (term.types or types)]


def _validate(experiment, name, term, p):
    validate_progress(experiment, name, term, p)
    if experiment.world.dim != 2 or experiment.world.boundary == 'wrap':
        raise ValueError('Individual oscillation rewards currently require non-wrapping 2D geometry')
    if term.types != [p.type_name]:
        raise ValueError('Individual oscillation term must target exactly its configured type')


def definitions():
    return (RewardDefinition(kind=PROVIDER+'.individual_progress_v1', provider=PROVIDER,
        supported_scopes=frozenset({'individual'}), individual_handler=_zero,
        episode_builder=_builder, validator=_validate, parameter_type=ProgressParams,
        minimum_horizon=lambda exp, term: 192 if ENTRAINED else 24, semantic_version='1'),)
