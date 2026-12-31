# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Global full-sequence fidelity, with one common fitted lag for fast relay."""
from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp
from biomarl.rewards import RewardDefinition, RewardProvider
from .signals import PROVIDER, HORIZON, PULSE_COUNT, PULSE_WIDTH, TAIL_STEPS, cue_at, validate, validate_timing
from .secretion import secretion_reader

MODE = 'fast'

@dataclass(frozen=True)
class RelayParams:
    mode: str = MODE
    type_name: str = 'A'
    field_name: str = 'secA'
    target_rate: float = .5
    delay_steps: int = 0
    max_lag: int = 54
    latency_scale: float = 108.


def sequence_rewards(values, output_mask, keys, p):
    """[time,env,cell] rates; returns additive [time,env] rewards and [env] lags.

    One common lag is selected over the full sequence and all output cells.
    On/off-balanced normalized MSE is scaled relative to the best constant
    output: perfect fidelity=1, constant half-amplitude=0, silent/full=-1.
    No clipping hides amplitude overshoot or incomplete participation.
    """
    if values.shape[0] != HORIZON:
        raise ValueError('Relay requires a complete 192-step rollout starting at reset')
    times = jnp.arange(HORIZON)
    lags = jnp.arange(p.max_lag+1) if p.mode == 'fast' else jnp.asarray([p.delay_steps])
    counts = jnp.maximum(output_mask.sum(axis=-1), 1)
    def at_lag(lag):
        target = jax.vmap(lambda k: cue_at(times-lag, k))(keys).T
        weights = jnp.where(target > 0, HORIZON/(2*72.), HORIZON/(2*120.))
        err = (values/p.target_rate-target[...,None])**2
        mse = jnp.sum(jnp.where(output_mask, err, 0.), axis=-1)/counts
        penalty = lag/p.latency_scale if p.mode == 'fast' else 0.
        return 1.-4.*weights*mse-penalty
    candidates = jax.vmap(at_lag)(lags)  # [lag,time,env]
    best = jnp.argmax(jnp.mean(candidates, axis=1), axis=0)
    selected = jnp.take_along_axis(candidates, best[None,None,:], axis=0)[0]
    valid = jnp.all(output_mask.sum(axis=-1) == 10, axis=0)
    return jnp.where(valid[None,:], selected, 0.), lags[best]


@dataclass(frozen=True)
class TrackingParams:
    type_name: str = 'A'
    field_name: str = 'secA'
    target_rate: float = .5
    horizon: int = HORIZON
    pulse_count: int = PULSE_COUNT
    tail_steps: int = TAIL_STEPS


def tracking_rewards(values, output_mask, keys, p):
    """Causal negative balanced MSE against the current cue, without lag fitting.

    Scores are computed in a rollout batch, but every time sample depends only
    on that sample's output and the predetermined input cue. Perfect tracking
    scores zero. On and off phases each contribute half the episode's loss.
    """
    if values.shape[0] != p.horizon:
        raise ValueError(f'Relay requires a complete {p.horizon}-step rollout starting at reset')
    target = jax.vmap(lambda k: cue_at(jnp.arange(p.horizon), k, p.horizon, p.pulse_count, p.tail_steps))(keys).T
    on_steps = p.pulse_count*PULSE_WIDTH
    weights = jnp.where(target > 0, p.horizon/(2*on_steps), p.horizon/(2*(p.horizon-on_steps)))
    counts = output_mask.sum(axis=-1)
    err = (values/p.target_rate-target[...,None])**2
    mse = jnp.sum(jnp.where(output_mask, err, 0.), axis=-1)/jnp.maximum(counts, 1)
    reward = jnp.where(counts == 10, -weights*mse, 0.)
    return reward, jnp.zeros(keys.shape[0], dtype=jnp.int32)


def _builder(experiment, _name, term, term_index, score_fn=sequence_rewards):
    from biomarl.envs.adapter.marl_env import BioMAREnv
    p = term.params
    horizon = getattr(p, 'horizon', HORIZON)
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
    def episode_reward_fn(traj_by_t, traj_global, env_state):
        cells = traj_by_t[p.type_name]
        keys = jax.vmap(lambda k: jax.random.fold_in(k, 0))(env_state.exo_key)
        output = (cells.critic_extras[...,position_index] >= .8) & cells.alive
        reward, _ = score_fn(read(cells), output, keys, p)
        valid = ((env_state.step_idx == horizon)
                 & ~jnp.any(traj_global.done_env[:-1], axis=0)
                 & jnp.all(cells.alive & (cells.life_id == cells.life_id[:1]), axis=(0,2)))
        reward = jnp.where(valid[None,:], term.weight*reward, 0.)
        previous = traj_global.reward_terms[...,term_index]
        return traj_by_t, traj_global.replace(rewards=traj_global.rewards-previous+reward,
            reward_terms=traj_global.reward_terms.at[...,term_index].set(reward))
    return episode_reward_fn


def _zero(_term, _signals, _types):
    return jnp.asarray(0., jnp.float32)


def _validate(experiment, name, term, p, *, horizon=HORIZON, pulse_count=PULSE_COUNT, tail_steps=TAIL_STEPS):
    prefix = 'rewards.terms.'+name
    if p.mode != MODE or p.delay_steps != (0 if MODE == 'fast' else 36) or p.max_lag != 54:
        raise ValueError(prefix+' requires the declared task timing')
    if not all(math.isfinite(x) and x > 0 for x in (p.target_rate,p.latency_scale)):
        raise ValueError(prefix+' requires finite positive scales')
    if set(experiment.types) != {'A'} or p.type_name != 'A' or p.field_name != 'secA':
        raise ValueError(prefix+' requires A and secA')
    a = experiment.types['A']
    if not a.min_initial == a.max_initial == a.max_agents == 104:
        raise ValueError(prefix+' requires the full 104-cell sheet')
    if a.actions.velocity or a.physics.vmax or a.actions.proliferation.enabled or a.actions.death.enabled or a.actions.differentiate or a.perturbations.proliferation_prob or a.perturbations.death_prob:
        raise ValueError(prefix+' requires no active motion or population changes')
    if 'field:fieldX:mean' not in a.observables.features or 'fieldX' in a.biochem.secreted:
        raise ValueError(prefix+' requires observation-only fieldX')
    if experiment.exogenous.providers != [PROVIDER] or len(experiment.exogenous.functions) != 1:
        raise ValueError(prefix+' requires matched cue provider')
    fn = experiment.exogenous.functions[0]
    if fn.name != PROVIDER+'.border_pulses_v1':
        raise ValueError(prefix+' requires matched border cue')
    validate(experiment, fn, ['fieldX'], 1, prefix)
    if fn.params.get('horizon', HORIZON) != horizon or fn.params.get('pulse_count', PULSE_COUNT) != pulse_count or fn.params.get('tail_steps', TAIL_STEPS) != tail_steps:
        raise ValueError(prefix+' requires reward and cue timing to match')


def _tracking_builder(experiment, name, term, term_index):
    return _builder(experiment, name, term, term_index, score_fn=tracking_rewards)


def _validate_tracking(experiment, name, term, p):
    validate_timing(p.horizon, p.pulse_count, p.tail_steps)
    _validate(experiment, name, term, RelayParams(
        type_name=p.type_name, field_name=p.field_name, target_rate=p.target_rate),
        horizon=p.horizon, pulse_count=p.pulse_count, tail_steps=p.tail_steps)


def reward_provider():
    from .correlation import definition
    return RewardProvider(name=PROVIDER, api_version=1, version='0.1.0',
        config_base='pkg://teloscope_signal_relay.conf', definitions=(RewardDefinition(
            kind=PROVIDER+'.relay_v1', provider=PROVIDER,
            supported_scopes=frozenset({'global'}), global_handler=_zero,
            episode_builder=_builder, validator=_validate, parameter_type=RelayParams,
            minimum_horizon=lambda exp,term: HORIZON, semantic_version='1'),
        RewardDefinition(
            kind=PROVIDER+'.tracking_v1', provider=PROVIDER,
            supported_scopes=frozenset({'global'}), global_handler=_zero,
            episode_builder=_tracking_builder, validator=_validate_tracking,
            parameter_type=TrackingParams,
            minimum_horizon=lambda exp,term: term.params.horizon, semantic_version='1'), definition()))
