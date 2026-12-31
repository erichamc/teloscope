# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Causal, amplitude-saturating relay correlation for both reward streams."""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from biomarl.rewards import RewardDefinition
from .rewards import TrackingParams, _validate_tracking
from .secretion import secretion_reader
from .signals import PROVIDER, cue_at


@dataclass(frozen=True)
class CorrelationParams(TrackingParams):
    max_lag: int = 24
    latency_scale: float = 24.0
    discount: float = 0.99


def prefix_scores(clipped, cue, p):
    """Best causal scores/lags, both [time,env,cell], from clipped efflux.

    For each nonnegative lag use mean(on)-mean(off), equivalent to centered
    cross-covariance divided by binary-cue variance. All observed output is
    included; the input before reset is zero. No circular wrap or future data.
    Coverage is the fraction of cue-on samples observed so far whose shifted
    target is already observable. Thus late/truncated pulses cannot disappear
    from the denominator at larger lags. Both on/off evidence are required.
    Loop over lags to avoid materializing [lag,time,env,cell] arrays.
    """
    if clipped.shape[0] != p.horizon or cue.shape != clipped.shape[:2]:
        raise ValueError(f'Correlation requires a complete {p.horizon}-step rollout')
    times = jnp.arange(p.horizon)
    count = (times + 1)[:, None]
    source_on = jnp.cumsum(cue, axis=0)
    total = jnp.cumsum(clipped, axis=0)

    def candidate(lag, carry):
        best, best_lag = carry
        shifted = cue[jnp.maximum(times-lag, 0)] * (times >= lag)[:, None]
        on = jnp.cumsum(shifted, axis=0)
        off = count-on
        on_sum = jnp.cumsum(clipped*shifted[..., None], axis=0)
        correlation = (on_sum/jnp.maximum(on[..., None], 1)
                       - (total-on_sum)/jnp.maximum(off[..., None], 1))
        coverage = on/jnp.maximum(source_on, 1)
        score = jnp.maximum(correlation, 0) * coverage[..., None] * jnp.exp(-lag/p.latency_scale)
        score = jnp.where(((on > 0) & (off > 0))[..., None], score, 0)
        improves = score > best  # Ties prefer the smaller delay.
        return jnp.maximum(best, score), jnp.where(improves, lag, best_lag)

    return jax.lax.fori_loop(0, p.max_lag+1, candidate,
        (jnp.zeros_like(clipped), jnp.zeros(clipped.shape, dtype=jnp.int32)))


def shaped_increments(scores, discount):
    """Discounted return equals discount**(T-1) * final score exactly.

    Equivalent to terminal-score reward plus causal potential shaping with
    potential zero at reset/termination. Keep decreases and terminal correction;
    repeated positive payment for an already-achieved score would change the
    objective. These increments are not themselves fidelity measurements.
    """
    previous = jnp.concatenate((jnp.zeros_like(scores[:1]), scores[:-1]), axis=0)
    return scores-previous/discount


def correlation_rewards(values, output_mask, keys, p, *, global_scope=False):
    clipped = jnp.clip(values/p.target_rate, 0., 1.)
    if global_scope:
        # Clip each cell before averaging, so a few strong secretors cannot
        # compensate for silent output cells. Select one common lag afterwards.
        clipped = (jnp.sum(jnp.where(output_mask, clipped, 0), axis=-1)
                   / jnp.maximum(output_mask.sum(axis=-1), 1))[..., None]
    cue = jax.vmap(lambda k: cue_at(jnp.arange(p.horizon), k,
        p.horizon, p.pulse_count, p.tail_steps))(keys).T
    scores, lags = prefix_scores(clipped, cue, p)
    rewards = shaped_increments(scores, p.discount)
    if global_scope:
        return rewards[..., 0], scores[..., 0], lags[..., 0]
    return rewards, scores, lags


def _builder(experiment, _name, term, term_index):
    from biomarl.envs.adapter.marl_env import BioMAREnv
    p = term.params
    read = secretion_reader(experiment, p)
    env = BioMAREnv(experiment)
    offset = 0
    for block in env.agent_critic_feature_spec(p.type_name).blocks:
        if block.source == 'PopulationState.pos':
            if block.transform != '2*clip(x,0,L)/L-1':
                raise ValueError('Relay requires normalized clamp positions')
            position_index = offset
            break
        offset += block.width
    else:
        raise ValueError('Relay requires compact critic positions')
    global_scope = term.scope == 'global'

    def hook(traj_by_t, traj_global, env_state):
        cells = traj_by_t[p.type_name]
        keys = jax.vmap(lambda k: jax.random.fold_in(k, 0))(env_state.exo_key)
        output = (cells.critic_extras[..., position_index] >= .8) & cells.alive
        rewards, _, _ = correlation_rewards(read(cells), output, keys, p,
                                            global_scope=global_scope)
        valid = ((env_state.step_idx == p.horizon)
                 & ~jnp.any(traj_global.done_env[:-1], axis=0)
                 & jnp.all(cells.alive & (cells.life_id == cells.life_id[:1]), axis=(0, 2))
                 & jnp.all(output.sum(axis=-1) == 10, axis=0))
        if global_scope:
            rewards = jnp.where(valid[None, :], term.weight*rewards, 0.)
            previous = traj_global.reward_terms[..., term_index]
            return traj_by_t, traj_global.replace(
                rewards=traj_global.rewards-previous+rewards,
                reward_terms=traj_global.reward_terms.at[..., term_index].set(rewards))
        rewards = jnp.where(valid[None, :, None], term.weight*rewards, 0.)
        previous = cells.reward_terms[..., term_index]
        updated = cells.replace(rewards=cells.rewards-previous+rewards,
            reward_terms=cells.reward_terms.at[..., term_index].set(rewards))
        return {**traj_by_t, p.type_name: updated}, traj_global

    return hook


def _validate(experiment, name, term, p):
    _validate_tracking(experiment, name, term, p)
    if not isinstance(p.max_lag, int) or not 0 <= p.max_lag < p.horizon:
        raise ValueError('Correlation max_lag must be an integer in [0,horizon)')
    if not math.isfinite(p.latency_scale) or p.latency_scale <= 0:
        raise ValueError('Correlation latency_scale must be positive and finite')
    if not math.isfinite(p.discount) or not 0 < p.discount <= 1:
        raise ValueError('Correlation discount must be in (0,1] and match training gamma')


def _zero(*_args, **_kwargs):
    return jnp.asarray(0., jnp.float32)


def _zero_individual(*_args, **_kwargs):
    return []


def definition():
    return RewardDefinition(kind=PROVIDER+'.correlation_v1', provider=PROVIDER,
        supported_scopes=frozenset({'individual', 'global'}),
        individual_handler=_zero_individual, global_handler=_zero,
        episode_builder=_builder, validator=_validate, parameter_type=CorrelationParams,
        minimum_horizon=lambda exp, term: term.params.horizon, semantic_version='1')
