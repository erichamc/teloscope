# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace as NS
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from teloscope_positional_domains.rewards import (
 ThreeZoneConcentrationParams, _concentration_components, _concentration_episode_builder,
 TASK_KIND_THREE_ZONE_CONCENTRATION, reward_provider,
)

def test_physical_field_match_is_independent_of_efflux():
 term=NS(params=ThreeZoneConcentrationParams(),weight=1.)
 target=jnp.eye(3)
 signals=dict(field_names=('secC','secD','secA','secB'),alive={'Tissue':jnp.ones(3)},pos={'Tissue':jnp.array([[5,2.5],[5,4],[5,5.5]])})
 # Field names are static metadata; jit the numeric field argument only.
 def score(c):
  signals['field_values']={'Tissue':jnp.stack([c[:,2],jnp.ones(3)*99,c[:,0],c[:,1]],axis=1)}
  return float(_concentration_components(term,signals)['score'])
 assert score(target)>0.999
 signals['field_efflux']={'Tissue':jnp.ones((3,4))*1000}
 assert score(target)>0.999
 assert score(jnp.zeros((3,3)))<0.04
 assert score(jnp.roll(target,1,axis=1))<0.002
 assert score(target*3)<0.002
 assert score(jnp.ones((3,3)))<0.002
 signals['alive']={'Tissue':jnp.zeros(3)}
 assert score(target)==0
 assert 'field_values' in next(x for x in reward_provider().definitions if x.kind==TASK_KIND_THREE_ZONE_CONCENTRATION).signal_requirements

@struct.dataclass
class Cells:
 obs:jnp.ndarray
 actions:jnp.ndarray
 alive:jnp.ndarray
 rewards:jnp.ndarray
 reward_terms:jnp.ndarray
@struct.dataclass
class Global:
 rewards:jnp.ndarray
 reward_terms:jnp.ndarray
 done_env:jnp.ndarray

def test_concentration_persistence_ignores_actions_and_resets_at_episode_boundary():
 params=ThreeZoneConcentrationParams()
 term=NS(params=params,kind=TASK_KIND_THREE_ZONE_CONCENTRATION,scope='global')
 exp=NS(types={'Tissue':NS(observables=NS(features=['field:secA:mean','field:secB:mean','field:secC:mean']))},rewards=NS(terms={'local':NS(params=params,kind=term.kind,scope='individual')}))
 hook=_concentration_episode_builder(exp,'global',term,0)
 obs=jnp.array([[[[1.,0,0]]],[[[1.,0,0]]],[[[0.,1,0]]],[[[1.,0,0]]]])
 cells=Cells(obs,jnp.arange(4.)[:,None,None,None],jnp.ones((4,1,1),bool),jnp.ones((4,1,1)),jnp.ones((4,1,1,1)))
 g=Global(jnp.ones((4,1)),jnp.ones((4,1,1)),jnp.array([[False],[False],[True],[True]]))
 c,out=jax.jit(hook)({'Tissue':cells},g,None)
 np.testing.assert_allclose(out.rewards[:,0],[1,1,np.exp(-4/3),1],rtol=1e-6)
 np.testing.assert_allclose(c['Tissue'].rewards[:,0,0],out.rewards[:,0],rtol=1e-6)
 np.testing.assert_allclose(out.reward_terms[...,0],out.rewards)
