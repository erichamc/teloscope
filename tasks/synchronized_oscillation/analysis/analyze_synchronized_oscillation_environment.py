# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reproducible mechanics/temporal-reward checks for Synchronized oscillation (no training)."""
from pathlib import Path
import json
import jax
import jax.numpy as jnp
import numpy as np
from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from teloscope_synchronized_oscillation.rewards import OscillationParams, window_components
ROOT=Path(__file__).resolve().parents[1]

def main():
    loaded=load_experiment(ROOT/'configs/synchronized_oscillation_basic_environment.yaml')
    env=BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    _, state=jax.jit(env.reset)(jax.random.PRNGKey(105))
    initial=state
    n=env.type_static['A'].N
    controls={'A': jnp.zeros((n,sum(env.type_static['A'].action_dims.values())))}
    @jax.jit
    def settle(s):
        s=env.step_core(s,controls)
        return jax.lax.scan(lambda carry,_:(env.step_core(carry,controls),None),s,None,length=191)[0]
    final=settle(state)
    def geometry(s):
        pos=np.asarray(s.pops['A'].pos); d=np.linalg.norm(pos[:,None]-pos[None,:],axis=-1);np.fill_diagonal(d,np.inf)
        nearest=d.min(axis=1)
        bins=np.histogram2d(*pos.T,bins=5,range=[[0,10],[0,10]])[0]
        return dict(count=int(s.pops['A'].alive_count),nearest_min=float(nearest.min()),nearest_max=float(nearest.max()),
                    bin_counts=bins.astype(int).tolist(),bounds=[pos.min(axis=0).tolist(),pos.max(axis=0).tolist()])
    # Perturb the reset geometry reproducibly inward to check passive recovery,
    # without putting an unvalidated reset perturbation into the training task.
    compressed=state.replace(pops={'A':state.pops['A'].replace(pos=5+.9*(state.pops['A'].pos-5))},cache=None)
    relaxed=settle(compressed)
    p=OscillationParams();t=np.arange(36)[:,None,None];base=np.ones((1,1,n))
    wave=lambda period,phase=0:.5+.5*np.sin(2*np.pi*t/period+phase)*base
    waves={'oracle':wave(12),'phase_shift':wave(12,1.3),'period6':wave(6),'period18':wave(18),'period24':wave(24),
           'static':base*np.ones((36,1,1))*.5,'zero':np.zeros((36,1,n)),
           'opposite_phases':wave(12,np.pi*(np.arange(n)%2)),
           'half_silent':wave(12)*np.concatenate([np.ones(n//2),np.zeros(n//2)]),
           'noise':np.random.default_rng(105).uniform(size=(36,1,n))}
    out={'reset':geometry(initial),'final_192h':geometry(final),'compressed_relaxed_192h':geometry(relaxed),
         'max_reset_displacement':float(np.max(np.abs(np.asarray(final.pops['A'].pos-initial.pops['A'].pos)))),
         'nominal_disk_area_fraction':n*np.pi*.5**2/100,'grid_spacing':10/64,
         'field_half_lives_hours':{k:float(np.log(2)/v.decay) for k,v in loaded.config.world.fields.items()},
         'diffusion_lengths':{k:float(np.sqrt(v.diffusion/v.decay)) for k,v in loaded.config.world.fields.items()},
         'reward_controls':{k:{name:float(np.asarray(value)[0]) for name,value in window_components(jnp.asarray(v),p,12).items()} for k,v in waves.items()}}
    (ROOT/'analysis/outputs/environment.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
