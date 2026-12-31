# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Phase-free, all-cell secretion oscillation from existing MAPPO buffers."""
from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp
from biomarl.rewards import RewardDefinition, RewardProvider
from biomarl.envs.core.biochem_update import update_secreted_internal

PROVIDER = 'teloscope.synchronized-oscillation'
KIND = PROVIDER + '.oscillation_v1'

@dataclass(frozen=True)
class OscillationParams:
    type_name: str = 'A'
    field_name: str = 'secA'
    period_hours: float = 12.
    window_cycles: int = 3
    amplitude_scale: float = .1
    participation_floor: float = .01


def period_steps(experiment, params):
    if experiment.time.step_unit != 'hour':
        raise ValueError('Synchronized oscillation requires time in hours')
    return params.period_hours / experiment.time.step_duration


def window_components(values, params, samples_per_period):
    """values [window, env, cell], physical secretion amount/hour.

    The integer-cycle Fourier projection removes the DC level. Quality is
    sinusoidal power fraction times a nonvanishing-amplitude gate. Harmonic
    mean quality includes every cell; unweighted phase coherence disallows
    cancellation, traveling waves, and dominance by a few strong secretors.
    """
    x = values.astype(jnp.float32) - jnp.mean(values, axis=0, keepdims=True)
    theta = 2 * jnp.pi * jnp.arange(x.shape[0]) / samples_per_period
    re = 2 * jnp.mean(x * jnp.cos(theta)[:, None, None], axis=0)
    im = 2 * jnp.mean(x * jnp.sin(theta)[:, None, None], axis=0)
    amplitude2 = re**2 + im**2
    variance = jnp.mean(x*x, axis=0)
    purity = jnp.clip(amplitude2 / jnp.maximum(2*variance, 1e-10), 0., 1.)
    amplitude_gate = amplitude2 / (amplitude2 + params.amplitude_scale**2)
    quality = purity * amplitude_gate
    floor = params.participation_floor
    participation = jnp.clip(1 / jnp.mean(1/(quality + floor), axis=-1) - floor, 0., 1.)
    magnitude = jnp.sqrt(jnp.maximum(amplitude2, 1e-10))
    coherence = jnp.clip(jnp.mean(re/magnitude, axis=-1)**2 + jnp.mean(im/magnitude, axis=-1)**2, 0., 1.)
    return {'score': participation*coherence, 'participation': participation,
            'coherence': coherence, 'mean_purity': jnp.mean(purity, axis=-1),
            'mean_amplitude': jnp.mean(jnp.sqrt(jnp.maximum(amplitude2, 0)), axis=-1)}


def rolling_rewards(values, alive, life_id, done_env, params, samples_per_period):
    window = round(samples_per_period * params.window_cycles)
    if values.shape[0] < window:
        raise ValueError(f'Synchronized oscillation requires at least {window} rollout steps')
    def at_end(_, start):
        x = jax.lax.dynamic_slice_in_dim(values, start, window, axis=0)
        a = jax.lax.dynamic_slice_in_dim(alive, start, window, axis=0)
        ids = jax.lax.dynamic_slice_in_dim(life_id, start, window, axis=0)
        # done_env[t] is after transition t: a terminal at the window endpoint
        # is valid, but a terminal strictly inside the window crosses episodes.
        boundaries = jax.lax.dynamic_slice_in_dim(done_env, start, window-1, axis=0)
        valid = jnp.all(a, axis=(0, 2)) & jnp.all(ids == ids[:1], axis=(0, 2)) & ~jnp.any(boundaries, axis=0)
        score = window_components(x, params, samples_per_period)['score']
        return None, jnp.where(valid, score, 0.)
    _, tail = jax.lax.scan(at_end, None, jnp.arange(values.shape[0]-window+1))
    return jnp.concatenate([jnp.zeros((window-1, values.shape[1])), tail], axis=0)


def secretion_reader(experiment, params):
    """Resolve existing compact-critic/action layouts, without adding buffers.

    This base task supports unmutated, unconstrained single-step biochemistry.
    The actual framework biochemical integrator is reused, not reimplemented.
    """
    from biomarl.envs.adapter.marl_env import BioMAREnv
    env = BioMAREnv(experiment)
    ts = env.type_static[params.type_name]
    cfg = experiment.types[params.type_name]
    if env._field_substeps_configured or ts.has_action_scale_mutation or ts.mut_sec_idx.shape[0]:
        raise ValueError('Synchronized oscillation secretion reconstruction requires no substeps or biochemical/action mutations')
    if any(getattr(experiment.biophysics.machinery, name).enabled for name in ('production', 'secretion', 'endocytosis')):
        raise ValueError('Synchronized oscillation requires disabled machinery caps')
    if ts.machinery_stress_secreted_idx >= 0 or ts.machinery_stress_release_rate > 0:
        raise ValueError('Synchronized oscillation requires no stress secretion')
    spec = env.agent_critic_feature_spec(params.type_name)
    offset = 0
    for block in spec.blocks:
        if block.source == 'AgentBiochem.sec':
            if block.transform != 'identity': raise ValueError('Expected identity secreted concentration feature')
            sec_index = offset + tuple(cfg.biochem.secreted).index(params.field_name)
            break
        offset += block.width
    else: raise ValueError('Compact critic has no intracellular secreted state')
    action_offsets = {}; offset = 0
    for head, width in ts.action_dims.items():
        action_offsets[head] = offset; offset += width
    readers = []
    for head, attr, cap in [('sec_prod','secreted_prod',ts.production_cap), ('sec_decay','secreted_decay',ts.decay_cap), ('sec_release','secreted_release',ts.secreted_release_cap)]:
        channels = tuple(getattr(cfg.actions, attr+'_channels'))
        index = action_offsets[head] + channels.index(params.field_name)
        static = getattr(cfg.static_actions, attr).get(params.field_name)
        readers.append((index, static, cap))
    dt = float(ts.step_duration)
    def read(cells):
        if cells.critic_extras is None:
            raise ValueError('Synchronized oscillation requires MAPPO compact_state critic_extras in its existing buffers')
        initial = cells.critic_extras[..., sec_index].astype(jnp.float32)
        rates = [jnp.clip(cells.actions[..., i] if static is None else jnp.full_like(initial, static), 0., cap)
                 for i, static, cap in readers]
        _, amount = update_secreted_internal(initial, *rates, dt)
        return jnp.where(cells.alive, amount/dt, 0.)
    return read


def _builder(experiment, _name, term, term_index):
    p = term.params
    read = secretion_reader(experiment, p)
    period = period_steps(experiment, p)
    def episode_reward_fn(traj_by_t, traj_global, _env_state):
        cells = traj_by_t[p.type_name]
        reward = term.weight * rolling_rewards(read(cells), cells.alive, cells.life_id,
                                               traj_global.done_env, p, period)
        previous = traj_global.reward_terms[..., term_index]
        return traj_by_t, traj_global.replace(
            rewards=traj_global.rewards - previous + reward,
            reward_terms=traj_global.reward_terms.at[..., term_index].set(reward))
    return episode_reward_fn


def _zero(_term, _signals, _types): return jnp.asarray(0., jnp.float32)


def _validate(experiment, name, term, p):
    prefix = f'rewards.terms.{name}'
    if set(experiment.types) != {p.type_name}: raise ValueError(prefix+' requires one cell type')
    cfg = experiment.types[p.type_name]
    if p.field_name not in experiment.world.fields: raise ValueError(prefix+' requires an existing field')
    for attr in ('secreted_prod_channels','secreted_decay_channels','secreted_release_channels'):
        if p.field_name not in getattr(cfg.actions, attr): raise ValueError(prefix+' requires production/decay/release authority')
    if cfg.actions.proliferation.enabled or cfg.actions.death.enabled or cfg.actions.differentiate or cfg.perturbations.proliferation_prob or cfg.perturbations.death_prob:
        raise ValueError(prefix+' requires a fixed population')
    if not cfg.min_initial == cfg.max_initial == cfg.max_agents or cfg.max_agents < 2:
        raise ValueError(prefix+' requires all fixed slots populated')
    if not all(math.isfinite(v) and v > 0 for v in (p.period_hours,p.amplitude_scale,p.participation_floor)):
        raise ValueError(prefix+' requires finite positive period and scales')
    if isinstance(p.window_cycles,bool) or not isinstance(p.window_cycles,int) or p.window_cycles < 2:
        raise ValueError(prefix+' requires at least two complete cycles')
    period = period_steps(experiment,p)
    if period < 4 or abs(period-round(period)) > 1e-6:
        raise ValueError(prefix+' period must be an integer number of at least four time steps')


def _legacy_reward_provider():
    return RewardProvider(name=PROVIDER, api_version=1, version='0.1.0',
        config_base='pkg://teloscope_synchronized_oscillation.conf',
        definitions=(RewardDefinition(kind=KIND, provider=PROVIDER,
            supported_scopes=frozenset({'global'}), global_handler=_zero,
            episode_builder=_builder, validator=_validate, parameter_type=OscillationParams,
            minimum_horizon=lambda exp, term: round(period_steps(exp,term.params)*term.params.window_cycles),
            semantic_version='1'),))


def reward_provider():
    from dataclasses import replace
    from .progress_rewards import definitions
    from .individual_rewards import definitions as individual_definitions
    legacy=_legacy_reward_provider()
    return replace(legacy,definitions=legacy.definitions+definitions()+individual_definitions())
