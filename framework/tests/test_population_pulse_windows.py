# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from biomarl.config.schemas import (AgentTypeCfg, BiochemChannelsCfg, ExperimentCfg, PhysicsCfg, TransientPopulationPulseCfg, TypePerturbationsCfg, WorldCfg)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.validate import validate_experiment


def config(windows, repeat=False):
    return ExperimentCfg(world=WorldCfg(dim=0, size=[1.0], grid=[1]), types={'C': AgentTypeCfg(
        name='C', max_agents=20, init_count=0, physics=PhysicsCfg(stationary=True),
        biochem=BiochemChannelsCfg(tf_dim=2),
        perturbations=TypePerturbationsCfg(transient_population_pulse=TransientPopulationPulseCfg(
            enabled=True, delta={'min':1,'max':3}, interval_steps={'min':48,'max':72},
            repeat=repeat, step_windows=windows)))})


def test_two_windows_batched_jit_counts_timing_and_stop():
    cfg=config([{'min':48,'max':72},{'min':144,'max':168}]);validate_experiment(cfg)
    env=BioMAREnv(cfg)
    actions={'C':jnp.zeros((20,sum(env.type_static['C'].action_dims.values())))}
    def rollout(key):
        _,s=env.reset(key)
        def step(s,_):
            fired=s.step_idx == s.pulse_next_step['C']
            n=s.pops['C'].alive_count
            out=env.step_core(s,actions)
            return out,(fired,out.pops['C'].alive_count-n)
        return jax.lax.scan(step,s,None,length=300)
    states,(fires,births)=jax.jit(jax.vmap(rollout))(jax.random.split(jax.random.PRNGKey(0),8))
    for f,b in zip(np.asarray(fires),np.asarray(births)):
        times=np.flatnonzero(f);assert len(times)==2
        assert 48<=times[0]<=72 and 144<=times[1]<=168
        assert np.all((b[times]>=1)&(b[times]<=3))
        assert np.count_nonzero(b)==2
    np.testing.assert_array_equal(states.pulse_next_step['C'],np.full(8,2147483647))


@pytest.mark.parametrize('windows,repeat', [([{'min':2,'max':3}],True),([{'min':3,'max':2}],False),([{'min':2,'max':4},{'min':4,'max':8}],False),([{'min':0,'max':2}],False)])
def test_reject_ambiguous_or_invalid_windows(windows,repeat):
    with pytest.raises(ValueError):validate_experiment(config(windows,repeat))
