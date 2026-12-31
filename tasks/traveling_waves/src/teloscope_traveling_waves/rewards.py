# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Directed traveling-wave reward from oscillatory secretion and spatial phase."""
from dataclasses import dataclass
import math
import jax
import jax.numpy as jnp
from biomarl.rewards import RewardDefinition, RewardProvider
from .helpers import cell_components, secretion_reader, position_reader

PROVIDER='teloscope.traveling-waves'

@dataclass(frozen=True)
class WaveParams:
    component: str = 'traveling_wave'
    type_name: str = 'A'
    field_name: str = 'secA'
    amplitude_scale: float = .1
    wavelengths: tuple = (4.,5.,6.,8.)
    directions: int = 64


def wavevectors(p):
    angle=2*jnp.pi*jnp.arange(p.directions,dtype=jnp.float32)/p.directions
    direction=jnp.stack((jnp.cos(angle),jnp.sin(angle)),axis=-1)
    return (2*jnp.pi/jnp.asarray(p.wavelengths,dtype=jnp.float32)[:,None,None]*direction[None]).reshape(-1,2)


def spatial_components(quality, phase, positions, valid, radius, p):
    """Inputs [env,cell,(xy)]; no clock or position is added to actor inputs.

    P(k)-P(-k) measures directed spatial power: a real standing-wave phase
    pattern has equal counter-propagating power, even with uneven amplitudes.
    k describes phase gradient; propagation direction is -k at positive omega.
    """
    k=wavevectors(p)
    spatial_phase=jnp.einsum('end,kd->ekn',positions,k)
    c=jnp.cos(spatial_phase);s=jnp.sin(spatial_phase)
    weight=jnp.sqrt(jnp.maximum(quality,0.))
    real=(weight*phase[...,0])[:,None,:];imag=(weight*phase[...,1])[:,None,:]
    forward=jnp.mean(real*c+imag*s,axis=-1)**2+jnp.mean(imag*c-real*s,axis=-1)**2
    backward=jnp.mean(real*c-imag*s,axis=-1)**2+jnp.mean(imag*c+real*s,axis=-1)**2
    directed=jnp.maximum(forward-backward,0.)
    best=jnp.argmax(directed,axis=-1)
    global_wave=jnp.take_along_axis(directed,best[:,None],axis=1)[:,0]
    total=jnp.take_along_axis(forward+backward,best[:,None],axis=1)[:,0]
    directionality=global_wave/jnp.maximum(total,1e-8)
    selected=k[best]
    angle=jnp.einsum('end,ed->en',positions,selected)
    c=jnp.cos(angle);s=jnp.sin(angle)
    corrected=jnp.stack((phase[...,0]*c+phase[...,1]*s,
                         phase[...,1]*c-phase[...,0]*s),axis=-1)
    delta=positions[:,:,None,:]-positions[:,None,:,:]
    neighbors=(jnp.sum(delta*delta,axis=-1)<=radius**2)
    neighbors &= ~jnp.eye(quality.shape[-1],dtype=bool)[None]
    neighbors &= valid[:,:,None]&valid[:,None,:]
    dot=jnp.einsum('eid,ejd->eij',corrected,corrected)
    pair=jnp.clip((1+dot)/2,0.,1.)**2 * weight[:,:,None]*weight[:,None,:]
    local=jnp.sum(jnp.where(neighbors,pair,0.),axis=-1)/jnp.maximum(jnp.sum(neighbors,axis=-1),1)
    local=local*directionality[:,None]
    return dict(global_wave=global_wave,individual_wave=local,k=selected,directionality=directionality)


def rolling_scores(values,positions,alive,life_id,done_env,p,radius):
    length=values.shape[0];width=24;cycle=12
    padded=[jnp.pad(x,((width-1,0),(0,0),(0,0))) for x in (values,alive,life_id)]
    padded_done=jnp.pad(done_env,((width-1,0),(0,0)))
    def at_end(_,end):
        x,a,ids=[jax.lax.dynamic_slice_in_dim(v,end,width,axis=0) for v in padded]
        boundaries=jax.lax.dynamic_slice_in_dim(padded_done,end,width,axis=0)
        time=(end-jnp.arange(width-1,-1,-1))[:,None]
        recent=(time>=end+1-cycle)&(time>=0)
        previous=(time>=end+1-2*cycle)&(time<end+1-cycle)&(time>=0)
        def valid(mask):
            return (jnp.all(~mask[...,None]|(a&(ids==ids[-1:])),axis=0)
                    & (~jnp.any(mask[:-1]&boundaries[:-1],axis=0))[:,None])
        q_valid=(end>=cycle-1)&jnp.where(end>=2*cycle-1,valid(recent|previous),valid(recent))
        p_valid=(end>=2*cycle-1)&valid(recent|previous)
        # Broadcast shared temporal masks to the environment axis for cycle_fit.
        shape=x.shape[:2]
        recent=jnp.broadcast_to(recent,shape);previous=jnp.broadcast_to(previous,shape)
        theta=jnp.broadcast_to(2*jnp.pi*time/cycle,shape)
        q,u,persist=cell_components(x,theta,recent,previous,p)
        q=jnp.where(q_valid,q,0.);persist=jnp.where(p_valid,persist,0.)
        wave=spatial_components(q,u,positions[end],q_valid,radius,p)
        return None,dict(individual_quality=q,individual_persistence=persist,
            individual_traveling_wave=wave['individual_wave'],global_quality=jnp.mean(q,axis=-1),
            global_persistence=jnp.mean(persist,axis=-1),global_traveling_wave=wave['global_wave'])
    return jax.lax.scan(at_end,None,jnp.arange(length))[1]


def _builder(experiment,_name,term,term_index):
    p=term.params;read=secretion_reader(experiment,p);read_positions,radius=position_reader(experiment,p.type_name)
    def hook(types,glob,state):
        cells=types[p.type_name]
        scores=rolling_scores(read(cells),read_positions(cells),cells.alive,cells.life_id,glob.done_env,p,radius)
        reward=term.weight*scores[term.scope+'_'+p.component]
        complete=state.step_idx[None,:]==cells.actions.shape[0]
        if term.scope=='global':
            reward=jnp.where(complete,reward,0.)
            return types,glob.replace(rewards=glob.rewards-glob.reward_terms[...,term_index]+reward,
                reward_terms=glob.reward_terms.at[...,term_index].set(reward))
        reward=jnp.where(complete[...,None],reward,0.)
        cells=cells.replace(rewards=cells.rewards-cells.reward_terms[...,term_index]+reward,
            reward_terms=cells.reward_terms.at[...,term_index].set(reward))
        return {**types,p.type_name:cells},glob
    return hook


def _global_zero(*_args):return jnp.asarray(0.,jnp.float32)
def _individual_zero(term,signals,types):
    return [(signals['agent_names'][t],jnp.zeros_like(signals['alive'][t],dtype=jnp.float32)) for t in (term.types or types)]


def _validate(exp,name,term,p):
    if p.component not in ('quality','traveling_wave','persistence'):
        raise ValueError('Unknown traveling-wave reward component')
    if p.type_name!='A' or p.field_name!='secA' or set(exp.types)!={'A'} or term.types!=['A']:
        raise ValueError('TravelingWaves requires the single A population and secA')
    cfg=exp.types['A']
    if not cfg.min_initial==cfg.max_initial==cfg.max_agents==104:
        raise ValueError('TravelingWaves requires 104 fixed populated slots')
    if cfg.actions.proliferation.enabled or cfg.actions.death.enabled or cfg.actions.differentiate or cfg.perturbations.proliferation_prob or cfg.perturbations.death_prob:
        raise ValueError('TravelingWaves requires fixed cell identities')
    if exp.world.dim!=2 or exp.world.boundary=='wrap' or exp.time.step_duration!=1. or exp.time.step_unit!='hour':
        raise ValueError('TravelingWaves requires non-wrapping 2D hourly samples')
    if not math.isfinite(p.amplitude_scale) or p.amplitude_scale<=0:
        raise ValueError('Amplitude scale must be positive and finite')
    if not p.wavelengths or any(not math.isfinite(x) or x<4 or x>8 for x in p.wavelengths):
        raise ValueError('Wavelengths must be between 4 and 8 world units')
    if isinstance(p.directions,bool) or not isinstance(p.directions,int) or p.directions<8 or p.directions%2:
        raise ValueError('Direction count must be even and at least eight')
    if term.weight_schedule is not None:raise ValueError('Episode weights must be static')
    for attr in ('secreted_prod_channels','secreted_decay_channels','secreted_release_channels'):
        if 'secA' not in getattr(cfg.actions,attr):raise ValueError('secA secretion authority required')


def reward_provider():
    definition=RewardDefinition(kind=PROVIDER+'.directed_wave_v1',provider=PROVIDER,
        supported_scopes=frozenset({'individual','global'}),individual_handler=_individual_zero,
        global_handler=_global_zero,episode_builder=_builder,validator=_validate,
        parameter_type=WaveParams,minimum_horizon=24,semantic_version='1')
    return RewardProvider(name=PROVIDER,version='0.1.0',api_version=1,
        config_base='pkg://teloscope_traveling_waves.conf',definitions=(definition,))
