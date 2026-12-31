# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf
from biomarl.config.experiments import load_experiment
from biomarl.config.runner_validation import compose_and_validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.episode import build_episode_reward_fn
from teloscope_traveling_waves.rewards import WaveParams,spatial_components,rolling_scores
from teloscope_traveling_waves.helpers import cell_components
ROOT=Path(__file__).resolve().parents[1];P=WaveParams()

@pytest.fixture(scope='module')
def runtime():
    loaded=load_experiment(ROOT/'configs/traveling_waves_basic_environment.yaml')
    run=compose_and_validate_runner_config(config_dir=ROOT/'configs',config_name='traveling_waves_runner')
    env=BioMAREnv(loaded.config,reward_registry=loaded.reward_registry)
    return loaded,run,env

@pytest.fixture(scope='module')
def positions(runtime):
    _,_,env=runtime
    return env.reset(jax.random.PRNGKey(0))[1].pops['A'].pos[None]

@pytest.mark.parametrize('wavelength,angle',[(4.,0.),(5.,jnp.pi/4),(6.,jnp.pi/2),(8.,jnp.pi)])
def test_traveling_waves_and_invariances(positions,wavelength,angle):
    q=jnp.full((1,104),.25/.26);valid=jnp.ones_like(q,bool)
    k=2*jnp.pi/wavelength*jnp.array([jnp.cos(angle),jnp.sin(angle)])
    phi=positions@k
    u=jnp.stack((jnp.cos(phi),jnp.sin(phi)),axis=-1)
    f=jax.jit(lambda u,pos:spatial_components(q,u,pos,valid,1.,P))
    r=f(u,positions)
    assert float(r['global_wave'][0])>.85
    assert float(jnp.mean(r['individual_wave']))>.75
    np.testing.assert_allclose(r['k'][0],k,atol=1e-5)
    rotated=jnp.stack((jnp.cos(phi+.7),jnp.sin(phi+.7)),axis=-1)
    np.testing.assert_allclose(f(rotated,positions)['global_wave'],r['global_wave'],atol=2e-6)
    np.testing.assert_allclose(f(u,positions+jnp.array([1.3,-2.1]))['global_wave'],r['global_wave'],atol=2e-6)
    perm=jax.random.permutation(jax.random.PRNGKey(4),104)
    np.testing.assert_allclose(f(u[:,perm],positions[:,perm])['individual_wave'],r['individual_wave'][:,perm],atol=2e-6)
    reverse=f(u*jnp.array([1.,-1.]),positions)
    np.testing.assert_allclose(reverse['global_wave'],r['global_wave'],atol=2e-6)


def test_standing_sync_silent_random_are_not_traveling(positions):
    time=jnp.arange(24,dtype=jnp.float32);theta=(2*jnp.pi*time/12)[:,None]
    spatial=positions[0,:,0]*2*jnp.pi/5
    def values(phi):return .5+.5*jnp.sin(theta+phi[None,:])
    @jax.jit
    def score(x):
        q,u,p=cell_components(x[:,None,:],theta,(time>=12)[:,None],(time<12)[:,None],P)
        w=spatial_components(q,u,positions,jnp.ones((1,104),bool),1.,P)
        return w,q,p
    traveling,_,_=score(values(spatial))
    standing,_,_=score(.5+.5*jnp.sin(theta)*jnp.cos(spatial)[None,:])
    sync,_,_=score(values(jnp.zeros(104)))
    static,q,p=score(jnp.broadcast_to(.5+.5*jnp.sin(spatial),(24,104)))
    for w in (standing,sync,static):
        assert float(w['global_wave'][0])<2e-6
        assert float(jnp.max(w['individual_wave']))<2e-5
    assert float(jnp.max(q))<1e-6 and float(jnp.max(p))<1e-6
    random,_,_=score(values(jax.random.uniform(jax.random.PRNGKey(7),(104,))*2*jnp.pi))
    assert float(random['global_wave'][0])<.15
    assert float(traveling['global_wave'][0])>5*float(random['global_wave'][0])
    # Removing half the active oscillators cannot preserve full wave credit.
    half,_,_=score(values(spatial).at[:,52:].set(.5))
    assert float(half['global_wave'][0])<.4*float(traveling['global_wave'][0])


def test_rolling_masks_and_temporal_persistence(positions):
    t=jnp.arange(192,dtype=jnp.float32);phi=positions[0,:,0]*2*jnp.pi/5
    x=(.5+.5*jnp.sin(2*jnp.pi*t[:,None]/12+phi[None,:]))[:,None,:]
    alive=jnp.ones(x.shape,bool);life=jnp.ones(x.shape,jnp.int32);done=jnp.zeros((192,1),bool).at[-1].set(True)
    pos=jnp.broadcast_to(positions,(192,1,104,2))
    f=jax.jit(lambda x,a,l,d:rolling_scores(x,pos,a,l,d,P,1.))
    r=f(x,alive,life,done)
    assert float(r['global_traveling_wave'][-1,0])>.9
    np.testing.assert_allclose(r['individual_persistence'][23:],.25/.26,atol=2e-5)
    assert np.all(np.asarray(r['global_traveling_wave'][:11])==0)
    assert np.all(np.asarray(r['global_persistence'][:23])==0)
    changed=f(x,alive,life.at[100:,0,0].set(2),done)
    assert float(changed['individual_quality'][100,0,0])==0
    assert float(changed['individual_quality'][100,0,1])>.9
    reset=f(x,alive,life,done.at[99].set(True))
    assert float(reset['global_persistence'][100,0])==0
    faded=f(x.at[96:].set(.5),alive,life,done)
    assert float(faded['global_persistence'][-1,0])<1e-7


def test_config_equivalence_and_authority(runtime):
    loaded,run,env=runtime
    packaged=ROOT/'src/teloscope_traveling_waves/conf/experiment/teloscope/traveling_waves.yaml'
    assert yaml.safe_load(packaged.read_text())==yaml.safe_load((ROOT/'configs/traveling_waves_basic_environment.yaml').read_text())
    assert run.training.wG==.5 and run.training.horizon==192 and run.run.steps==1024
    assert env.type_static['A'].N==104 and sum(env.type_static['A'].action_dims.values())==20
    assert loaded.config.types['A'].actions.field_endocytosis_channels==['secA','secB','secC','secD']
    assert not loaded.config.biophysics.constraints
    assert loaded.config.exogenous.functions==[]
    for scope in ('global','individual'):
        assert sum(t.weight for t in loaded.config.rewards.terms.values() if t.scope==scope)==pytest.approx(1)


def test_full_horizon_real_training(runtime):
    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.train.mappo import build_runner,generic_policy_params_for_training,configure_generic_policy_for_mappo
    loaded,run,env=runtime
    policy=OmegaConf.to_container(run.cfg['policy'],resolve=True)
    base=build_policy_ctor(kind=policy['kind'],params=generic_policy_params_for_training(run.training,policy['params']))
    def ctor(e,name):return configure_generic_policy_for_mappo(base(e,name),run.training)
    actual=build_episode_reward_fn(loaded.config,reward_registry=loaded.reward_registry);observed=[]
    def hook(types,glob,state):
        types,glob=actual(types,glob,state)
        jax.debug.callback(lambda *x:observed.append(tuple(map(np.asarray,x))),types['A'].rewards,types['A'].reward_terms,glob.rewards,glob.reward_terms)
        return types,glob
    cfg=replace(run.training,num_envs=1,minibatch_size=192*104,epochs=1,policy_ctor=ctor,episode_reward_fn=hook,donate_env_state=False,donate_trainstate=False)
    runner=build_runner(env,loaded.config,steps=1,config=cfg,rng_key=jax.random.PRNGKey(108))
    updated,metrics,_=runner.run_steps(runner.initial_state,1);jax.block_until_ready(updated)
    assert observed
    ir,it,gr,gt=observed[0]
    np.testing.assert_allclose(ir,it.sum(-1),atol=1e-6);np.testing.assert_allclose(gr,gt.sum(-1),atol=1e-6)
    assert np.all(it.max(axis=(0,1,2))>0) and np.all(gt.max(axis=(0,1))>0)
    for v in jax.tree_util.tree_leaves((metrics,updated[0]['A'].params)):assert np.isfinite(np.asarray(v)).all()
    assert any(not np.array_equal(np.asarray(a),np.asarray(b)) for a,b in zip(jax.tree_util.tree_leaves(runner.initial_state[0]['A'].params),jax.tree_util.tree_leaves(updated[0]['A'].params)))
