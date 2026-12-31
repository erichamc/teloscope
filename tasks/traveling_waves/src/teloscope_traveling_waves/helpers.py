# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Secretion and temporal-fit helpers inherited from the verified 105 parent."""
import jax
import jax.numpy as jnp
from biomarl.envs.core.biochem_update import update_secreted_internal
ENTRAINED=False

def cycle_fit(values,theta,mask,p):
    """Centered least squares; [time,env,cell], fractional periods supported."""
    w=mask.astype(jnp.float32)
    n=jnp.maximum(jnp.sum(w,axis=0),1.)
    def mean(x):return jnp.sum(x*w[...,None],axis=0)/n[:,None]
    sin=jnp.sin(theta)[...,None];cos=jnp.cos(theta)[...,None]
    sin=sin-mean(sin);cos=cos-mean(cos);x=values-mean(values)
    # Fit a linear baseline as a nuisance term. Residualize BOTH the signal
    # and sinusoidal bases, so a monotonic ramp has no oscillatory coefficient
    # while a true sine retains its exact amplitude/phase even over one cycle.
    linear=theta[...,None]-mean(theta[...,None])
    variance_linear=jnp.maximum(mean(linear*linear),1e-8)
    sin=sin-mean(sin*linear)/variance_linear*linear
    cos=cos-mean(cos*linear)/variance_linear*linear
    x=x-mean(x*linear)/variance_linear*linear
    ss=mean(sin*sin);cc=mean(cos*cos);sc=mean(sin*cos)
    xs=mean(x*sin);xc=mean(x*cos)
    det=jnp.maximum(ss*cc-sc*sc,1e-8)
    a=(xs*cc-xc*sc)/det;b=(xc*ss-xs*sc)/det
    amp2=a*a+b*b;amplitude=jnp.sqrt(jnp.maximum(amp2,0.))
    denom=jnp.sqrt(jnp.maximum(amp2,1e-10))
    unit=jnp.stack((a/denom,b/denom),axis=-1)
    fitted=a[None]*sin+b[None]*cos
    purity=jnp.clip(mean(fitted*fitted)/jnp.maximum(mean(x*x),1e-10),0.,1.)
    alignment=jnp.maximum(unit[...,0],0.)**2 if ENTRAINED else jnp.ones_like(a)
    q=purity*alignment*amp2/(amp2+p.amplitude_scale**2)
    return q,unit,amplitude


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


