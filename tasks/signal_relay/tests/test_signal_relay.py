# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Installed task, randomized cues, global objective, and actual runtime checks."""
from dataclasses import asdict,replace
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from biomarl.config.experiments import load_experiment
from biomarl.config.runner_validation import compose_and_validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.episode import build_episode_reward_fn
from biomarl.workspace import validate_dev_task_capsule,plan_execution_bundle
from teloscope_signal_relay.signals import pulse_schedule,cue_at,PROVIDER
from teloscope_signal_relay.rewards import RelayParams,sequence_rewards,TrackingParams,tracking_rewards
from teloscope_signal_relay.secretion import secretion_reader
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'configs/signal_relay_basic_environment.yaml'
P=RelayParams()

@pytest.fixture(scope='module')
def runtime():
    loaded=load_experiment(SOURCE)
    run=compose_and_validate_runner_config(config_dir=ROOT/'configs',config_name='signal_relay_runner')
    env=BioMAREnv(loaded.config,reward_registry=loaded.reward_registry)
    return loaded,run,env


def test_schedule():
    keys=jax.random.split(jax.random.PRNGKey(5),1000)
    f=jax.jit(jax.vmap(pulse_schedule));starts=np.asarray(f(keys))
    np.testing.assert_array_equal(starts,f(keys))
    assert starts.shape==(1000,6) and np.all(starts>=0)
    assert np.all(np.diff(starts,axis=1)>=13) and np.all(starts[:,-1]+12<=138)
    assert len(np.unique(starts,axis=0))>990
    cues=jax.jit(jax.vmap(lambda k:cue_at(jnp.arange(192),k)))(keys)
    np.testing.assert_array_equal(np.asarray(cues).sum(axis=1),72)


def test_provider_hydra_manifest(runtime):
    from hydra import compose,initialize_config_module
    from omegaconf import OmegaConf
    loaded,run,env=runtime
    assert validate_dev_task_capsule(ROOT)['status']=='valid'
    package=ROOT/'src/teloscope_signal_relay/conf/experiment/teloscope/signal_relay.yaml'
    assert asdict(loaded.config)==asdict(load_experiment(package).config)==asdict(run.experiment)
    with initialize_config_module(version_base=None,config_module='biomarl.conf'):
        cfg=compose(config_name='runner',overrides=['experiment=teloscope/signal_relay'])
    assert OmegaConf.to_container(cfg.experiment,resolve=True)==yaml.safe_load(SOURCE.read_text())
    inventory={x['path'] for x in plan_execution_bundle(task_root=ROOT)['inventory']}
    assert 'src/teloscope_signal_relay/signals.py' in inventory
    assert run.training.horizon==192 and run.training.wG==1
    assert run.training.gamma==run.training.global_return_gamma==.99
    assert loaded.config.rewards.providers==[PROVIDER]
    assert all(term.scope=='global' for term in loaded.config.rewards.terms.values())
    assert not loaded.config.biophysics.constraints
    assert sum(env.type_static['A'].action_dims.values())==16


def test_objective_speed_fidelity_and_cells():
    keys=jax.random.split(jax.random.PRNGKey(41),4);mask=jnp.ones((192,4,10),bool)
    wave=lambda lag:jnp.broadcast_to(jax.vmap(lambda k:cue_at(jnp.arange(192)-lag,k))(keys).T[...,None]*P.target_rate,mask.shape)
    f=jax.jit(lambda x:sequence_rewards(x,mask,keys,P))
    exact=f(wave(P.delay_steps))
    np.testing.assert_allclose(np.asarray(exact[0]).mean(axis=0),1.,atol=1e-6)
    np.testing.assert_array_equal(exact[1],P.delay_steps)
    for val,score in [(0.,-1.),(.25,0.),(.5,-1.)]:
        np.testing.assert_allclose(np.asarray(f(jnp.full(mask.shape,val))[0]).mean(axis=0),score,atol=3e-6)
    assert float(f(wave(P.delay_steps).at[...,0].set(0.))[0].mean())<.9
    assert float(f(wave(P.delay_steps)*2)[0].mean())<.1
    assert float(f(1.-wave(P.delay_steps))[0].mean())<0
    if P.mode=='fast':
        for lag in [6,12,24,36,54]:
            reward,chosen=f(wave(lag))
            np.testing.assert_array_equal(chosen,lag)
            np.testing.assert_allclose(reward.mean(axis=0),1-lag/108.,atol=1e-6)
    else:
        assert float(f(wave(0))[0].mean())<.5
    with pytest.raises(ValueError,match='192'):
        sequence_rewards(wave(0)[:100],mask[:100],keys,P)


def test_full_rollout_border_and_actual_secretion(runtime):
    loaded,_,env=runtime;reset=jax.jit(env.reset);step=jax.jit(env.step_core)
    _,initial=reset(jax.random.PRNGKey(21));key=jax.random.fold_in(initial.exo_key,0)
    obs_index=loaded.config.types['A'].observables.features.index('field:fieldX:mean')
    pack=jax.jit(env.agent_critic_feature_packer('A',storage_dtype=jnp.float32))
    reader=secretion_reader(loaded.config,P)
    zero={'A':jnp.zeros((104,16))}
    @jax.jit
    def trace(s):
        def advance(s,_):
            return step(s,zero),(s.pops['A'].pos,env._observe_pack(s)['A'][:,obs_index])
        return jax.lax.scan(advance,s,None,length=192)
    final,(pos,observed)=trace(initial)
    left=np.asarray(pos[...,0])<1.;right=np.asarray(pos[...,0])>=9.
    np.testing.assert_array_equal(left.sum(axis=1),10);np.testing.assert_array_equal(right.sum(axis=1),10)
    np.testing.assert_allclose(observed,np.asarray(cue_at(jnp.arange(192),key))[:,None]*left,atol=1e-6)
    assert np.isfinite(np.asarray(final.fields)).all()
    state=initial
    for i in range(4):
        a=jax.random.uniform(jax.random.PRNGKey(i),(104,16))
        cells=SimpleNamespace(critic_extras=pack(state)[None,None],actions=a[None,None],alive=state.pops['A'].alive[None,None])
        nxt=step(state,{'A':a})
        np.testing.assert_allclose(np.asarray(reader(cells))[0,0],np.asarray(nxt.field_efflux['A'])[:,0],rtol=.001,atol=2e-5)
        state=nxt


@pytest.mark.parametrize('reward_kind,horizon,pulse_count,tail_steps', [('relay_v1',192,6,54), ('tracking_v1',192,6,54), ('tracking_v1',96,2,54), ('tracking_v1',96,2,0)])
def test_one_actual_optimizer_update_and_global_only_hook(runtime, tmp_path, reward_kind, horizon, pulse_count, tail_steps):
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.train.mappo import build_runner
    loaded,run,env=runtime
    if reward_kind == 'tracking_v1':
        cfg_data = yaml.safe_load(SOURCE.read_text())
        term = cfg_data['rewards']['terms']['relay_fidelity']
        term['kind'] = PROVIDER+'.tracking_v1'
        term['params'] = {'target_rate': .5, 'horizon': horizon, 'pulse_count': pulse_count, 'tail_steps': tail_steps}
        cfg_data['exogenous']['functions'][0]['params'] = {'horizon': horizon, 'pulse_count': pulse_count, 'tail_steps': tail_steps}
        path = tmp_path/'tracking.yaml'
        path.write_text(yaml.safe_dump(cfg_data))
        loaded = load_experiment(path)
        env = BioMAREnv(loaded.config,reward_registry=loaded.reward_registry)
    def ctor(e,name):
        ts=e.type_static[name]
        return GenericPolicy(dims=dict(ts.action_dims),tf_dim=ts.tf_dim,rec_dim=ts.R,move_dim=0,spatial_dim=ts.D,vmax=0.,tf_update_alpha=0.,rate_cap=1.,policy_hidden=(32,32),value_hidden=(128,128))
    hook=build_episode_reward_fn(loaded.config,reward_registry=loaded.reward_registry)
    observed=[]
    def capture(types,glob,state):
        original=types['A'].rewards
        types,new=hook(types,glob,state)
        twice_types,twice=hook(types,new,state)
        bad_state=state.replace(step_idx=state.step_idx+1)
        _,bad=hook(types,glob,bad_state)
        _,crossed=hook(types,glob.replace(done_env=glob.done_env.at[horizon//2].set(True)),state)
        jax.debug.callback(lambda r,d,b,c,delta:observed.append(tuple(np.asarray(v) for v in (r,d,b,c,delta))),new.rewards,twice.rewards-new.rewards,bad.rewards,crossed.rewards,types['A'].rewards-original)
        return types,new
    cfg=replace(run.training,horizon=horizon,num_envs=1,minibatch_size=horizon*104,epochs=1,policy_ctor=ctor,episode_reward_fn=capture,donate_env_state=False,donate_trainstate=False)
    runner=build_runner(env,loaded.config,steps=1,config=cfg,rng_key=jax.random.PRNGKey(110))
    updated,metrics,_=runner.run_steps(runner.initial_state,1);jax.block_until_ready(updated)
    assert observed and np.isfinite(observed[0][0]).all() and np.max(np.abs(observed[0][0]))>0
    for values in observed[0][1:]:np.testing.assert_allclose(values,0,atol=1e-6)
    for leaf in jax.tree_util.tree_leaves(metrics):assert np.isfinite(np.asarray(leaf)).all()
    assert any(not np.array_equal(np.asarray(x),np.asarray(y)) for x,y in zip(jax.tree_util.tree_leaves(runner.initial_state[0]['A'].params),jax.tree_util.tree_leaves(updated[0]['A'].params)))


def test_tracking_fidelity_and_participation():
    keys=jax.random.split(jax.random.PRNGKey(41),4)
    mask=jnp.ones((192,4,10),bool)
    target=jax.vmap(lambda k:cue_at(jnp.arange(192),k))(keys).T[...,None]
    wave=jnp.broadcast_to(.5*target,mask.shape)
    f=jax.jit(lambda v:tracking_rewards(v,mask,keys,TrackingParams())[0])
    np.testing.assert_allclose(f(wave),0.,atol=1e-6)
    for value,expected in [(0.,-.5),(.25,-.25),(.5,-.5)]:
        np.testing.assert_allclose(f(jnp.full(mask.shape,value)).mean(axis=0),expected,atol=1e-6)
    assert float(f(wave.at[...,0].set(0.)).mean())<0
    assert float(f(wave*2).mean())<0
    delayed=jnp.broadcast_to(.5*jax.vmap(lambda k:cue_at(jnp.arange(192)-6,k))(keys).T[...,None],mask.shape)
    assert float(f(delayed).mean())<0


def test_tracking_prefix_is_independent_of_future_output():
    keys=jax.random.PRNGKey(1)[None,:]
    mask=jnp.ones((192,1,10),bool)
    t=jnp.arange(192)
    def output(lag):
        trace=jnp.where(t<96,.25,.5*cue_at(t-lag,keys[0]))
        return jnp.broadcast_to(trace[:,None,None],mask.shape)
    a=tracking_rewards(output(0),mask,keys,TrackingParams())[0]
    b=tracking_rewards(output(24),mask,keys,TrackingParams())[0]
    np.testing.assert_array_equal(a[:96],b[:96])
    assert not np.array_equal(a[96:],b[96:])


@pytest.mark.parametrize('tail_steps', [54,0])
def test_two_random_pulses_and_balanced_tracking(tail_steps):
    keys=jax.random.split(jax.random.PRNGKey(12),1000)
    starts=np.asarray(jax.jit(jax.vmap(lambda k:pulse_schedule(k,96,2,tail_steps)))(keys))
    assert starts.shape==(1000,2)
    assert np.all(starts>=0) and np.all(np.diff(starts,axis=1)>=13)
    assert np.all(starts[:,-1]+12<=96-tail_steps)
    if tail_steps==0:
        assert starts[:,0].min()==0 and starts[:,0].max()==71
        assert starts[:,1].max()==84
        assert len(np.unique(starts,axis=0))>750
    assert len(np.unique(starts,axis=0))>150
    np.testing.assert_array_equal(starts,jax.vmap(lambda k:pulse_schedule(k,96,2,tail_steps))(keys))
    target=jax.vmap(lambda k:cue_at(jnp.arange(96),k,96,2,tail_steps))(keys).T
    np.testing.assert_array_equal(target.sum(axis=0),24)
    p=TrackingParams(horizon=96,pulse_count=2,tail_steps=tail_steps)
    mask=jnp.ones((96,1000,10),bool)
    wave=jnp.broadcast_to(.5*target[...,None],mask.shape)
    score=jax.jit(lambda values:tracking_rewards(values,mask,keys,p)[0])
    np.testing.assert_allclose(score(wave),0,atol=1e-6)
    for value,expected in [(0.,-.5),(.25,-.25),(.5,-.5)]:
        np.testing.assert_allclose(score(jnp.full(mask.shape,value)).mean(axis=0),expected,atol=1e-6)
    altered=wave.at[48:].set(.5)
    np.testing.assert_array_equal(score(wave)[:48],score(altered)[:48])
    assert float(score(altered)[48:].mean())<0


def test_mismatched_timing_is_rejected(tmp_path):
    data=yaml.safe_load(SOURCE.read_text())
    term=data['rewards']['terms']['relay_fidelity']
    term['kind']=PROVIDER+'.tracking_v1'
    term['params']={'target_rate':.5,'horizon':96,'pulse_count':2}
    path=tmp_path/'mismatch.yaml'
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError,match='timing to match'):
        load_experiment(path)
    data['exogenous']['functions'][0]['params']={'horizon':96,'pulse_count':6}
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError,match='room for separated pulses'):
        load_experiment(path)


def test_tail_mismatch_is_rejected(tmp_path):
    data=yaml.safe_load(SOURCE.read_text())
    term=data['rewards']['terms']['relay_fidelity']
    term['kind']=PROVIDER+'.tracking_v1'
    term['params']={'target_rate':.5,'horizon':96,'pulse_count':2,'tail_steps':0}
    data['exogenous']['functions'][0]['params']={'horizon':96,'pulse_count':2}
    path=tmp_path/'tail-mismatch.yaml'
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError,match='timing to match'):
        load_experiment(path)
