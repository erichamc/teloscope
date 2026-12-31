# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Additive per-cell progress and repeated-cycle persistence from actual efflux."""
from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp
from biomarl.rewards import RewardDefinition
from .rewards import secretion_reader, PROVIDER

ENTRAINED = False

@dataclass(frozen=True)
class ProgressParams:
    component: str = 'quality'
    type_name: str = 'A'
    field_name: str = 'secA'
    amplitude_scale: float = .1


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


def score_components(values,theta,recent,previous,p):
    q,u,amplitude=cycle_fit(values,theta,recent,p)
    old_q,old_u,old_amplitude=cycle_fit(values,theta,previous,p)
    pooled_q,pooled_u,_=cycle_fit(values,theta,recent|previous,p)
    # Once two complete cycles are available, use their pooled frequency fit
    # for discovery too: per-cycle detrending alone can alias harmonics.
    two_complete=(jnp.sum(previous,axis=0)>=jnp.sum(recent,axis=0))[:,None]
    progress_q=jnp.where(two_complete,pooled_q,q)
    progress_u=jnp.where(two_complete[...,None],pooled_u,u)
    quality=jnp.mean(progress_q,axis=-1)
    # Independent additive synchrony bonus. Silent cells have zero phasor weight.
    mean_vector=jnp.mean(jnp.sqrt(jnp.maximum(progress_q,0.))[...,None]*progress_u,axis=-2)
    synchrony=jnp.clip(jnp.sum(mean_vector*mean_vector,axis=-1),0.,1.)
    phase_agreement=jnp.clip((1+jnp.sum(u*old_u,axis=-1))/2,0.,1.)**2
    balance=(2*jnp.minimum(amplitude,old_amplitude)/jnp.maximum(amplitude+old_amplitude,1e-8))**2
    persistence=jnp.mean(jnp.minimum(jnp.minimum(q,old_q),pooled_q)*phase_agreement*balance,axis=-1)
    return quality,synchrony,persistence


def targets(length,keys):
    times=jnp.arange(length,dtype=jnp.float32)
    if ENTRAINED:
        from .signals import target_at,pulse_schedule
        def one(key):
            phase,period,start,active,known=target_at(times,key)
            onset,duration,_,_=pulse_schedule(key)
            index=jnp.maximum(jnp.sum(times[:,None]>=onset,axis=-1)-1,0)
            return period,start,onset[index]+duration[index],known
        return tuple(a.T for a in jax.vmap(one)(keys))
    shape=(length,keys.shape[0])
    return (jnp.full(shape,12.),jnp.zeros(shape),jnp.zeros(shape),jnp.ones(shape,bool))


def rolling_components(values,alive,life_id,done_env,keys,p):
    length,envs,_=values.shape
    periods,starts,offsets,known=targets(length,keys)
    width=72 if ENTRAINED else 24
    padded=[jnp.pad(a,((width-1,0),(0,0),(0,0))) for a in (values,alive,life_id)]
    dones=jnp.pad(done_env,((width-1,0),(0,0)))
    def at_end(_,end):
        x,a,ids=[jax.lax.dynamic_slice_in_dim(v,end,width,axis=0) for v in padded]
        boundaries=jax.lax.dynamic_slice_in_dim(dones,end,width,axis=0)
        time=(end-jnp.arange(width-1,-1,-1))[:,None]
        period=periods[end];start=starts[end];cycle=jnp.ceil(period).astype(jnp.int32)
        recent=(time>=end+1-cycle)&(time>=start)&(time>=0)
        previous=(time>=end+1-2*cycle)&(time<end+1-cycle)&(time>=start)&(time>=0)
        both=recent|previous
        def valid(mask):
            return (jnp.all(~mask[...,None]|(a&(ids==ids[-1:])),axis=(0,2))
                    & ~jnp.any(mask[:-1]&boundaries[:-1],axis=0))
        quality_valid=known[end]&(jnp.sum(recent,axis=0)==cycle)&valid(recent)
        # Every sample in BOTH complete windows must be cue-free. The latest
        # onset also bounds them, so no old target can leak across a new pulse.
        persistence_valid=(quality_valid&(jnp.sum(previous,axis=0)==cycle)&valid(both)
                           & (end+1-2*cycle>=offsets[end]))
        theta=2*jnp.pi*(time-start)/period
        q,s,persist=score_components(x,theta,recent,previous,p)
        return None,(jnp.where(quality_valid,q,0.),jnp.where(quality_valid,s,0.),
                     jnp.where(persistence_valid,persist,0.),persistence_valid)
    q,s,persist,eligible=jax.lax.scan(at_end,None,jnp.arange(length))[1]
    return {'quality':q,'synchrony':s,'persistence':persist,'eligible':eligible}


def _builder(experiment,_name,term,term_index):
    p=term.params;read=secretion_reader(experiment,p)
    def episode_reward_fn(traj_by_t,traj_global,env_state):
        cells=traj_by_t[p.type_name]
        keys=jax.vmap(lambda k:jax.random.fold_in(k,0))(env_state.exo_key)
        scores=rolling_components(read(cells),cells.alive,cells.life_id,traj_global.done_env,keys,p)
        reward=term.weight*scores[p.component]
        reward=jnp.where(env_state.step_idx[None,:]==cells.actions.shape[0],reward,0.)
        previous=traj_global.reward_terms[...,term_index]
        return traj_by_t,traj_global.replace(rewards=traj_global.rewards-previous+reward,
            reward_terms=traj_global.reward_terms.at[...,term_index].set(reward))
    return episode_reward_fn


def _zero(_term,_signals,_types):return jnp.asarray(0.,jnp.float32)


def _validate(experiment,name,term,p):
    from types import SimpleNamespace
    from .rewards import _validate as legacy_validate
    if p.component not in {'quality','synchrony','persistence'}:
        raise ValueError('Unknown progress reward component: '+p.component)
    if p.type_name!='A' or p.field_name!='secA':raise ValueError('Progress reward requires A/secA')
    if not math.isfinite(p.amplitude_scale) or p.amplitude_scale<=0:
        raise ValueError('Progress reward requires finite positive amplitude scale')
    if term.weight_schedule is not None:
        raise ValueError('Episode progress rewards require static term weights')
    legacy_params=SimpleNamespace(type_name=p.type_name,field_name=p.field_name,
        amplitude_scale=p.amplitude_scale,participation_floor=.01,period_hours=12.,window_cycles=3)
    legacy_validate(experiment,name,term,legacy_params)
    if experiment.time.step_duration!=1. or experiment.time.step_unit!='hour':
        raise ValueError('Progress reward requires one-hour steps')


def definitions():
    return (RewardDefinition(kind=PROVIDER+'.progress_persistence_v2',provider=PROVIDER,
        supported_scopes=frozenset({'global'}),global_handler=_zero,episode_builder=_builder,
        validator=_validate,parameter_type=ProgressParams,
        minimum_horizon=lambda exp,term:192 if ENTRAINED else 24,semantic_version='2'),)
