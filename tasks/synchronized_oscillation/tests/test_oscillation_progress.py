# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from teloscope_synchronized_oscillation.progress_rewards import ProgressParams,ENTRAINED,cycle_fit,score_components,rolling_components,targets
from biomarl.config.experiments import load_experiment
from biomarl.config.runner_validation import compose_and_validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.episode import build_episode_reward_fn
P=ProgressParams();ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('period',[4.,7.37,12.,35.8,36.])
def test_oracle_partial_participation_phase_and_frequency(period):
 n=int(np.ceil(period));t=jnp.arange(2*n,dtype=jnp.float32);theta=(2*jnp.pi*t/period)[:,None]
 recent=(t>=n)[:,None];previous=(t<n)[:,None]
 def wave(phase=0.,rate=1.):return jnp.broadcast_to(.5+.5*jnp.sin(theta[...,None]*rate+phase),(2*n,1,104))
 f=jax.jit(lambda x:score_components(x,theta,recent,previous,P))
 q,s,p=map(lambda a:float(a[0]),f(wave()))
 assert q==pytest.approx(.25/.26,abs=1e-5)
 assert s==pytest.approx(q,abs=1e-5) and p==pytest.approx(q,abs=1e-5)
 half=wave().at[...,52:].set(.5);one=wave().at[...,1:].set(.5)
 assert float(f(half)[0][0])==pytest.approx(q*.5,abs=1e-5)
 assert float(f(one)[0][0])==pytest.approx(q/104,abs=1e-5)
 assert float(f(half)[2][0])==pytest.approx(p*.5,abs=1e-5)
 assert float(f(half)[1][0])==pytest.approx(s*.25,abs=1e-5)
 assert float(f(wave().at[:n].set(.5))[2][0])<1e-8
 assert float(f(wave().at[n:].set(.5))[2][0])<1e-8
 assert float(f(jnp.ones_like(wave()))[0][0])<1e-8
 assert float(f(wave().at[:n].set(wave(phase=jnp.pi)[:n]))[2][0])<1e-7
 assert float(f(wave(phase=jnp.pi))[0][0]) < 1e-7 if ENTRAINED else float(f(wave(phase=jnp.pi))[0][0])>.9
 assert float(f(wave(rate=2))[2][0])<.05


def test_transients_cannot_pass_cycle_persistence():
 t=jnp.arange(72,dtype=jnp.float32);theta=(2*jnp.pi*t/36)[:,None]
 recent=(t>=36)[:,None];previous=(t<36)[:,None]
 f=jax.jit(lambda v:score_components(v[:,None,None],theta,recent,previous,P)[2][0])
 for values in [jnp.exp(-((t-9)/5)**2),jnp.exp(-t/8),jnp.maximum(1-t/35,0.),1-t/71,t/71]:
  assert float(f(values))<.01


def test_rolling_oracle_boundaries_and_no_cue_on_leakage():
 keys=jax.random.split(jax.random.PRNGKey(31),128);time=jnp.arange(192)[:,None]
 periods,starts,offsets,known=targets(192,keys)
 phase=2*jnp.pi*(time-starts)/periods
 x=(.5+.5*jnp.sin(phase))[...,None];a=jnp.ones(x.shape,bool);ids=jnp.ones(x.shape,jnp.int32);done=jnp.zeros((192,128),bool).at[-1].set(True)
 f=jax.jit(lambda v,alive,life,d:rolling_components(v,alive,life,d,keys,P))
 r=f(x,a,ids,done);eligible=np.asarray(r['eligible'])
 exact=np.asarray(known & (time+1-2*jnp.ceil(periods)>=offsets))
 np.testing.assert_array_equal(eligible,exact)
 assert eligible.sum()>100
 np.testing.assert_allclose(np.asarray(r['persistence'])[eligible],.25/.26,atol=2e-5)
 assert np.all(np.asarray(r['persistence'])[~eligible]==0)
 if ENTRAINED:
  active=(time>=starts)&(time<offsets)&known
  # Both silence and a nonzero constant after cues must earn zero persistence.
  for baseline in (0.,.5):
   stopped=jnp.where(active[...,None],x,baseline)
   rr=f(stopped,a,ids,done)
   assert np.max(np.asarray(rr['persistence']))<1e-7
  # Arbitrarily replacing EVERY cue-on sample cannot change any persistence reward.
  modified=jnp.where(active[...,None],jax.random.uniform(jax.random.PRNGKey(19),x.shape)*100,x)
  np.testing.assert_allclose(f(modified,a,ids,done)['persistence'],r['persistence'],atol=1e-7)
 boundary=f(x,a,ids,done.at[99].set(True))
 assert np.all(np.asarray(boundary['persistence'])[100]==0)
 dead=f(x,a.at[100].set(False),ids,done)
 assert np.all(np.asarray(dead['quality'])[100]==0)
 changed=f(x,a,ids.at[100:].set(2),done)
 assert np.all(np.asarray(changed['persistence'])[100]==0)
 print('persistence eligible fraction',eligible.mean())


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
 tmp=tmp_path_factory.mktemp('runtime_105')
 run=yaml.safe_load((ROOT/'tests/discovery_runner.yaml').read_text())
 (tmp/'runner.yaml').write_text(yaml.safe_dump(run));(tmp/'experiment.yaml').write_text(yaml.safe_dump(run['experiment']))
 loaded=load_experiment(tmp/'experiment.yaml');validated=compose_and_validate_runner_config(config_dir=tmp,config_name='runner')
 return loaded,validated,BioMAREnv(loaded.config,reward_registry=loaded.reward_registry)


def test_real_discovery_config_and_weights(runtime):
 loaded,run,env=runtime
 # Legacy config remains executable alongside opt-in v2.
 old=load_experiment(ROOT/'configs/synchronized_oscillation_basic_environment.yaml')
 assert set(old.config.rewards.terms)!=set(loaded.config.rewards.terms)
 assert set(loaded.config.rewards.terms)=={'quality','synchrony','persistence','individual_quality','individual_synchrony','individual_persistence'}
 assert sum(t.weight for t in loaded.config.rewards.terms.values())==pytest.approx(2.)
 assert run.training.horizon==192 and run.training.num_envs==64 and run.run.steps==1024
 assert run.training.gamma==run.training.global_return_gamma==.99 and run.training.lam==.98
 assert run.training.minibatch_size==8192
 assert run.training.wG==.5 and run.training.use_two_stream_rewards
 assert env.type_static['A'].N==104
 assert sum(env.type_static['A'].action_dims.values())==16


def test_full_horizon_real_mappo_update(runtime):
 from biomarl.agents.policies.biopolicy import GenericPolicy
 from biomarl.train.mappo import build_runner
 loaded,run,env=runtime
 def ctor(e,name):
  ts=e.type_static[name]
  return GenericPolicy(dims=dict(ts.action_dims),tf_dim=ts.tf_dim,rec_dim=ts.R,move_dim=0,spatial_dim=ts.D,
       vmax=0.,tf_update_alpha=0.,rate_cap=1.,policy_hidden=(32,32),value_hidden=(128,128))
 actual=build_episode_reward_fn(loaded.config,reward_registry=loaded.reward_registry)
 observed=[]
 def hook(types,glob,state):
  types,glob=actual(types,glob,state)
  jax.debug.callback(lambda r,t,ir,it:observed.append(tuple(map(np.asarray,(r,t,ir,it)))),glob.rewards,glob.reward_terms,types['A'].rewards,types['A'].reward_terms)
  return types,glob
 cfg=replace(run.training,num_envs=1,minibatch_size=19968,epochs=1,policy_ctor=ctor,episode_reward_fn=hook,
     donate_env_state=False,donate_trainstate=False)
 runner=build_runner(env,loaded.config,steps=1,config=cfg,rng_key=jax.random.PRNGKey(105))
 updated,metrics,_=runner.run_steps(runner.initial_state,1);jax.block_until_ready(updated)
 assert observed
 r,t,ir,it=observed[0];np.testing.assert_allclose(r,t.sum(axis=-1),atol=1e-6)
 assert np.isfinite(r).all() and np.max(r)>0
 assert t.shape[-1]==3 and it.shape[-1]==3
 np.testing.assert_allclose(ir,it.sum(axis=-1),atol=1e-6)
 assert np.isfinite(ir).all() and np.max(ir)>0
 assert np.all(np.max(it,axis=(0,1,2))>0)
 for leaf in jax.tree_util.tree_leaves(metrics):assert np.isfinite(np.asarray(leaf)).all()
 for leaf in jax.tree_util.tree_leaves(updated[0]['A'].params):assert np.isfinite(np.asarray(leaf)).all()
 assert any(not np.array_equal(np.asarray(x),np.asarray(y)) for x,y in zip(
  jax.tree_util.tree_leaves(runner.initial_state[0]['A'].params),jax.tree_util.tree_leaves(updated[0]['A'].params)))


@pytest.mark.parametrize('period',[4.,7.37,12.,36.])
def test_monotonic_trends_have_no_oscillatory_quality(period):
 n=int(np.ceil(period));t=jnp.arange(n,dtype=jnp.float32);theta=(2*jnp.pi*t/period)[:,None]
 f=jax.jit(lambda x:cycle_fit(x[:,None,None],theta,jnp.ones((n,1),bool),P)[0][0,0])
 assert float(f(t/n))<1e-7
 assert float(f(1-t/n))<1e-7
 # A changing baseline should not distort a genuine oscillation's amplitude.
 assert float(f(.5+.5*jnp.sin(theta[:,0])+t/n))==pytest.approx(.25/.26,abs=2e-5)


def test_neighbor_synchrony_counts_only_valid_other_contacts():
 from teloscope_synchronized_oscillation.individual_rewards import neighbor_synchrony
 quality=jnp.array([[1.,1.,1.,0.]])
 phase=jnp.array([[[1.,0.],[1.,0.],[-1.,0.],[1.,0.]]])
 # Cells 0/1 are paired; the opposite-phase third cell is isolated.
 positions=jnp.array([[[0.,0.],[1.,0.],[4.,0.],[10.,0.]]])
 valid=jnp.ones((1,4),bool)
 f=jax.jit(lambda q,u,pos,v:neighbor_synchrony(q,u,pos,v,1.))
 np.testing.assert_allclose(f(quality,phase,positions,valid),[[1.,1.,0.,0.]])
 np.testing.assert_allclose(f(quality,phase.at[0,1].set(jnp.array([-1.,0.])),positions,valid),0.)
 np.testing.assert_allclose(f(quality.at[0,1].set(0),phase,positions,valid),0.)
 np.testing.assert_allclose(f(quality,phase,positions,valid.at[0,1].set(False)),0.)
 # A nearby silent cell cannot collect reward from a strong neighbor.
 pos=positions.at[0,3].set(jnp.array([0.,.5]))
 assert float(f(quality,phase,pos,valid)[0,3])==0
 # Moving the only neighbor just beyond contact removes both scores.
 np.testing.assert_allclose(f(quality,phase,positions.at[0,1,0].set(1.01),valid),0.)


def test_individual_credit_retains_cell_scores_and_cue_free_gates():
 from teloscope_synchronized_oscillation.individual_rewards import rolling_individual
 keys=jax.random.split(jax.random.PRNGKey(31),8);time=jnp.arange(192)[:,None]
 periods,starts,offsets,known=targets(192,keys)
 phase=2*jnp.pi*(time-starts)/periods
 x=jnp.broadcast_to((.5+.5*jnp.sin(phase))[...,None],(192,8,3)).at[...,2].set(.5)
 alive=jnp.ones(x.shape,bool);ids=jnp.ones(x.shape,jnp.int32);done=jnp.zeros((192,8),bool).at[-1].set(True)
 positions=jnp.broadcast_to(jnp.array([[0.,0.],[.5,0.],[3.,0.]]),(192,8,3,2))
 f=jax.jit(lambda v,a,i,d:rolling_individual(v,positions,a,i,d,keys,P,1.))
 r=f(x,alive,ids,done);global_r=rolling_components(x,alive,ids,done,keys,P)
 for component in ('quality','persistence'):
  np.testing.assert_allclose(jnp.mean(r[component],axis=-1),global_r[component],atol=1e-5)
  np.testing.assert_allclose(r[component][...,2],0,atol=1e-7)
 np.testing.assert_allclose(r['synchrony'][...,0],r['quality'][...,0],atol=2e-6)
 np.testing.assert_allclose(r['synchrony'][...,2],0)
 eligible=np.asarray(r['eligible'])
 assert eligible.sum()>0
 np.testing.assert_allclose(np.asarray(r['persistence'][...,:2])[eligible[...,:2]],.25/.26,atol=2e-5)
 if ENTRAINED:
  active=(time>=starts)&(time<offsets)&known
  modified=jnp.where(active[...,None],jax.random.uniform(jax.random.PRNGKey(8),x.shape)*100,x)
  np.testing.assert_allclose(f(modified,alive,ids,done)['persistence'],r['persistence'],atol=1e-7)
 # One broken cell's history must not erase other cells' individual credit.
 changed=f(x,alive,ids.at[100:,:,2].set(2),done)
 np.testing.assert_allclose(changed['quality'][...,:2],r['quality'][...,:2],atol=1e-7)


def test_position_reconstruction_matches_recorded_geometry(runtime):
 from teloscope_synchronized_oscillation.individual_rewards import position_reader
 loaded,run,env=runtime
 read,radius=position_reader(loaded.config,'A')
 _,state=env.reset(jax.random.PRNGKey(1))
 # Pack the same compact features stored in MAPPO's pre-action trajectory.
 from biomarl.envs.adapter.critic_features import build_agent_critic_feature_packer
 spec=env.agent_critic_feature_spec('A')
 pack=build_agent_critic_feature_packer(env,spec,jnp.float32)
 np.testing.assert_allclose(read(SimpleNamespace(critic_extras=pack(state))),state.pops['A'].pos,atol=1e-6)
 assert radius==1.
