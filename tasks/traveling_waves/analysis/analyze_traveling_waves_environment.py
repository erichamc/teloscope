# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Mechanical environment scales and synthetic reward counterexamples."""
from pathlib import Path
import json,math
import jax
import jax.numpy as jnp
import numpy as np
from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from teloscope_traveling_waves.rewards import WaveParams,spatial_components
from teloscope_traveling_waves.helpers import cell_components

ROOT=Path(__file__).resolve().parents[1]

def analyze():
    loaded=load_experiment(ROOT/'configs/traveling_waves_basic_environment.yaml')
    env=BioMAREnv(loaded.config,reward_registry=loaded.reward_registry)
    _,state=env.reset(jax.random.PRNGKey(0));pos=state.pops['A'].pos
    t=jnp.arange(24,dtype=jnp.float32);theta=(2*jnp.pi*t/12)[:,None]
    recent=(t>=12)[:,None];previous=(t<12)[:,None];p=WaveParams()
    k=jnp.array([2*jnp.pi/5,0.]);space=pos@k
    random_phase=jax.random.uniform(jax.random.PRNGKey(7),(104,))*2*jnp.pi
    cases={
      'traveling_x':.5+.5*jnp.sin(theta+space[None,:]),
      'traveling_reverse':.5+.5*jnp.sin(theta-space[None,:]),
      'global_synchrony':jnp.broadcast_to(.5+.5*jnp.sin(theta),(24,104)),
      'standing_wave':.5+.5*jnp.sin(theta)*jnp.cos(space)[None,:],
      'static_bands':jnp.broadcast_to(.5+.5*jnp.cos(space)[None,:],(24,104)),
      'random_phases':.5+.5*jnp.sin(theta+random_phase[None,:]),
      'white_noise':jax.random.uniform(jax.random.PRNGKey(11),(24,104)),
    }
    @jax.jit
    def score(v):
      q,u,persist=cell_components(v[:,None,:],theta,recent,previous,p)
      wave=spatial_components(q,u,pos[None],jnp.ones((1,104),bool),1.,p)
      return jnp.array([q.mean(),wave['global_wave'][0],persist.mean(),wave['individual_wave'].mean()])
    scores={name:dict(zip(['quality','global_wave','persistence','individual_wave'],map(float,score(v)))) for name,v in cases.items()}
    distance=np.linalg.norm(np.asarray(pos)[:,None]-np.asarray(pos)[None,:],axis=-1)
    neighbors=(distance<=1)&~np.eye(104,dtype=bool)
    ts=env.type_static['A'];cfg=loaded.config
    report={'population':104,'world_size':list(cfg.world.size),'grid':list(cfg.world.grid),
      'density':1.04,'cell_radius':ts.cell_radius,'physical_contact_range':1.,
      'mean_neighbors':float(neighbors.sum(-1).mean()),'isolated_cells':int((neighbors.sum(-1)==0).sum()),
      'pair_overlaps':int(np.triu(distance<1,k=1).sum()),'learned_velocity_cap':ts.vmax,
      'field_scales':{f:{'diffusion':c.diffusion,'decay':c.decay,'decay_time_hours':1/c.decay,'sqrt_D_over_decay':math.sqrt(c.diffusion/c.decay)} for f,c in cfg.world.fields.items()},
      'production_constraints':[],'perturbations':'none','action_dimensions':dict(ts.action_dims),
      'rate_caps':{name:getattr(ts,name) for name in ('production_cap','decay_cap','secreted_release_cap','endocytosis_cap')},
      'period_hours':12,'wavelengths':[4,5,6,8],'phase_speed_range':[4/12,8/12],
      'synthetic_scores':scores,'interpretation':'Synthetic oracle checks, not trained performance.'}
    out=ROOT/'analysis/outputs';out.mkdir(exist_ok=True)
    (out/'environment_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return report
if __name__=='__main__':analyze()
