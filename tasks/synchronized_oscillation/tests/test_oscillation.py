# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from flax import struct
from biomarl.config.experiments import load_experiment
from biomarl.config.runner_validation import compose_and_validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import available_reward_providers
from biomarl.rewards.episode import build_episode_reward_fn
from biomarl.workspace import load_task_manifest, plan_execution_bundle
from teloscope_synchronized_oscillation.rewards import (
    PROVIDER, OscillationParams, secretion_reader, window_components, rolling_rewards)
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'configs/synchronized_oscillation_basic_environment.yaml'
P=OscillationParams()

def wave(period=12, phase=0., amplitude=.5, n=104, t=36):
    return jnp.broadcast_to(.5+amplitude*jnp.sin(2*jnp.pi*jnp.arange(t)[:,None,None]/period+phase),(t,1,n))

def score(x):return float(jax.jit(lambda x:window_components(x,P,12)['score'])(x)[0])

def test_oracle_arbitrary_phase_and_cell_permutation():
    expected=.25/(.25+.01)
    for phase in (0.,.27,1.5,3.8):assert score(wave(phase=phase)) == pytest.approx(expected,abs=2e-6)
    phases=jnp.linspace(0,.5,104)
    assert score(wave(phase=phases)) == pytest.approx(score(wave(phase=phases[::-1])),abs=1e-6)

@pytest.mark.parametrize('period',[6,9,18,24,36])
def test_wrong_frequency(period):assert score(wave(period=period)) < .15

@pytest.mark.parametrize('value',[0.,.5,10.])
def test_static_zero(value):assert score(jnp.full((36,1,104),value)) < 1e-8

def test_participation_coherence_and_nonvanishing_amplitude():
    oracle=score(wave())
    assert score(wave(phase=jnp.pi*(jnp.arange(104)%2))) < 1e-8
    assert score(wave(phase=2*jnp.pi*jnp.arange(104)/104)) < 1e-8
    half=wave().at[...,52:].set(0.)
    one=wave().at[...,1:].set(0.)
    assert score(one) < score(half) < .01 < oracle
    assert score(wave().at[...,0].set(0.)) < oracle*.6
    assert score(wave(amplitude=1e-5)) < 1e-7
    assert score(jax.random.uniform(jax.random.PRNGKey(105),(36,1,104))) < .01
    pulse=jnp.zeros((36,1,104)).at[12].set(1.)
    assert score(pulse) < .02


def test_window_alignment_episode_and_life_gates():
    x=wave(t=90);alive=jnp.ones(x.shape,bool);ids=jnp.ones(x.shape,jnp.int32);done=jnp.zeros((90,1),bool)
    f=jax.jit(lambda a,i,d:rolling_rewards(x,a,i,d,P,12))
    r=np.asarray(f(alive,ids,done))[:,0]
    np.testing.assert_array_equal(r[:35],0.);np.testing.assert_allclose(r[35:],.25/.26,atol=2e-6)
    r=np.asarray(f(alive,ids,done.at[40].set(True)))[:,0]
    assert r[40]>0 and np.all(r[41:76]==0) and r[76]>0
    r=np.asarray(f(alive,ids.at[45:,:,0].set(2),done))[:,0]
    assert np.all(r[45:80]==0) and r[80]>0
    r=np.asarray(f(alive.at[45,:,0].set(False),ids,done))[:,0]
    assert np.all(r[45:81]==0) and r[81]>0

@pytest.fixture(scope='module')
def runtime():
    loaded=load_experiment(SOURCE)
    env=BioMAREnv(loaded.config,reward_registry=loaded.reward_registry)
    return loaded,env,jax.jit(env.reset),jax.jit(env.step_core)


def test_discovery_manifest_runner_and_action_authority(runtime):
    loaded,env,reset,step=runtime
    assert PROVIDER in available_reward_providers()
    packaged=ROOT/'src/teloscope_synchronized_oscillation/conf/experiment/teloscope/synchronized_oscillation.yaml'
    assert asdict(loaded.config)==asdict(load_experiment(packaged).config)
    assert load_task_manifest(ROOT/'task.yaml').task_id=='teloscope.synchronized_oscillation'
    inventory={x['path'] for x in plan_execution_bundle(task_root=ROOT)['inventory']}
    assert {'task_spec.md','configs/synchronized_oscillation_runner.yaml','analysis/analyze_synchronized_oscillation_environment.py'} <= inventory
    run=compose_and_validate_runner_config(config_dir=ROOT/'configs',config_name='synchronized_oscillation_runner')
    assert asdict(run.experiment)==asdict(loaded.config)
    assert run.training.horizon==192 and run.training.num_envs==64
    assert run.training.global_credit_mode=='agent_life_gae' and run.training.wG==1.
    cfg=loaded.config.types['A'];ts=env.type_static['A']
    assert cfg.physics.cell_radius==.5 and not cfg.physics.stationary and cfg.physics.vmax==0
    assert sum(ts.action_dims.values())==16
    assert ts.action_dims['vel']==ts.action_dims['p_birth']==ts.action_dims['p_die']==0
    assert not loaded.config.biophysics.constraints
    _,s=reset(jax.random.PRNGKey(105));pos=np.asarray(s.pops['A'].pos)
    np.testing.assert_array_equal(np.unique(pos[:100,0]),np.arange(10)+.5)
    np.testing.assert_array_equal(np.unique(pos[:100,1]),np.arange(10)+.5)
    assert set(map(tuple,pos[100:]))=={(3.,3.),(3.,7.),(7.,3.),(7.,7.)}
    z={'A':jnp.zeros((104,16))}
    @jax.jit
    def trace(s):return jax.lax.scan(lambda s,_:(step(s,z),None),s,None,length=256)[0]
    final=trace(s)
    assert not np.array_equal(final.pops['A'].pos,s.pops['A'].pos)
    counts=np.histogram2d(*np.asarray(final.pops['A'].pos).T,bins=5,range=[[0,10],[0,10]])[0]
    assert counts.min()>=3 and counts.max()<=5
    assert int(final.pops['A'].alive_count)==104
    assert np.isfinite(np.asarray(final.fields)).all()
    assert float(env._compute_global_reward(final))==0.


def test_existing_buffers_reproduce_actual_efflux(runtime):
    loaded,env,reset,step=runtime
    reader=secretion_reader(loaded.config,P)
    pack=jax.jit(env.agent_critic_feature_packer('A',storage_dtype=jnp.float32))
    _,s=reset(jax.random.PRNGKey(21))
    for i in range(12):
        a=jax.random.uniform(jax.random.PRNGKey(i),(104,16),minval=-.1,maxval=1.3)
        cells=SimpleNamespace(critic_extras=pack(s)[None,None],actions=a[None,None],alive=s.pops['A'].alive[None,None])
        calculated=np.asarray(reader(cells))[0,0]
        nxt=step(s,{'A':a})
        np.testing.assert_allclose(calculated,np.asarray(nxt.field_efflux['A'])[:,0],rtol=.001,atol=2e-5)
        s=nxt

@pytest.mark.parametrize('field,value',[('period_hours',0),('period_hours',12.5),('amplitude_scale',0),('window_cycles',1)])
def test_invalid_reward_parameters(tmp_path,field,value):
    cfg=yaml.safe_load(SOURCE.read_text());cfg['rewards']['terms']['synchronized_secretion']['params'][field]=value
    path=tmp_path/'bad.yaml';path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):load_experiment(path)


def test_one_bounded_mappo_update_with_real_episode_hook(runtime):
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.train.mappo import build_runner
    loaded,env,_,_=runtime
    run=compose_and_validate_runner_config(config_dir=ROOT/'configs',config_name='synchronized_oscillation_runner')
    def ctor(environment,name):
        ts=environment.type_static[name]
        return GenericPolicy(dims=dict(ts.action_dims),tf_dim=ts.tf_dim,rec_dim=ts.R,move_dim=0,spatial_dim=ts.D,
                             vmax=0.,tf_update_alpha=0.,rate_cap=1.,policy_hidden=(32,32),value_hidden=(128,128))
    real_hook=build_episode_reward_fn(loaded.config,reward_registry=loaded.reward_registry)
    assert real_hook is not None
    observed=[]
    def capture(types,glob,state):
        updated_types,updated_global=real_hook(types,glob,state)
        jax.debug.callback(lambda r:observed.append(np.asarray(r)),updated_global.rewards)
        return updated_types,updated_global
    cfg=replace(run.training,horizon=48,num_envs=2,minibatch_size=4992,epochs=1,policy_ctor=ctor,
                episode_reward_fn=capture,donate_env_state=False,donate_trainstate=False)
    runner=build_runner(env,loaded.config,steps=1,config=cfg,rng_key=jax.random.PRNGKey(105))
    updated,metrics,_=runner.run_steps(runner.initial_state,1)
    jax.block_until_ready(updated)
    for leaf in jax.tree_util.tree_leaves(metrics):assert np.isfinite(np.asarray(leaf)).all()
    assert observed and np.max(observed[0][35:])>0
    np.testing.assert_array_equal(observed[0][:35],0.)
    assert any(not np.array_equal(np.asarray(x),np.asarray(y)) for x,y in zip(
        jax.tree_util.tree_leaves(runner.initial_state[0]['A'].params),jax.tree_util.tree_leaves(updated[0]['A'].params)))
    for leaf in jax.tree_util.tree_leaves(updated[0]['A'].params):assert np.isfinite(np.asarray(leaf)).all()
