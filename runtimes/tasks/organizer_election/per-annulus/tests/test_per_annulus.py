# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from teloscope_organizer_election.rewards import (
    _per_annulus_persistent_reward, _per_annulus_episode_builder)


def score(ids, alive, done=None, weight=1.):
    ids=jnp.asarray(ids,dtype=jnp.int32)[:,None,:]
    alive=jnp.asarray(alive,dtype=jnp.bool_)[:,None,:]
    pos=jnp.broadcast_to(jnp.array([[2.5,5],[7.5,5],[2.8,5],[7.8,5]]),(*ids.shape,2))
    done=jnp.zeros(ids.shape[:2],bool) if done is None else jnp.array(done,dtype=bool)[:,None]
    return jax.jit(lambda p,i,a,d:_per_annulus_persistent_reward(p,i,a,d,
        centers=((2.5,5),(7.5,5)),radius=2.,world_size=(10.,10.),weight=weight))(pos,ids,alive,done)[:,0]


def test_independent_counts_and_reference_switches():
    # Left alone, both, right switches, right persists, left excess,
    # left returns with same identity, left returns with a new identity.
    ids=[[10,20,30,40],[10,20,30,40],[10,21,30,40],[10,21,30,40],
         [10,21,30,40],[10,21,30,40],[11,21,30,40],[11,21,30,40]]
    masks=[[1,0,0,0],[1,1,0,0],[1,1,0,0],[1,1,0,0],
           [1,1,1,0],[1,1,0,0],[1,1,0,0],[1,1,0,0]]
    np.testing.assert_array_equal(score(ids,masks),[.5,1,.5,1,.5,1,.5,1])


def test_both_wrong_and_right_only():
    np.testing.assert_array_equal(score([[1,2,3,4]]*3,
        [[0,0,0,0],[1,1,1,1],[0,1,0,0]]),[0,0,.5])


def test_terminal_reward_then_independent_reference_reset_and_weight():
    np.testing.assert_array_equal(score([[1,2,0,0],[3,4,0,0],[5,4,0,0]],
        [[1,1,0,0]]*3,done=[1,0,0],weight=2.),[2,2,1])


def test_periodic_membership_and_same_slot_new_life():
    pos=jnp.array([[[[9.9,5.],[5.,5.]]]]*3)
    ids=jnp.array([[[10,20]],[[11,20]],[[11,20]]])
    result=_per_annulus_persistent_reward(pos,ids,jnp.ones(ids.shape,bool),
        jnp.zeros((3,1),bool),centers=((.1,5.),(5.,5.)),radius=.5,world_size=(10.,10.),weight=1.)
    np.testing.assert_array_equal(result[:,0],[1,.5,1])


@struct.dataclass
class Global:
    rewards: object
    reward_terms: object
    done_env: object


def test_episode_hook_aligns_post_transition_identity_and_preserves_shaping():
    # Initial state is all A; both appear after transition 1. Right switches
    # on transition 2, which must earn half credit, including at terminal T.
    organizer=SimpleNamespace(life_id=jnp.array([[[0,0]],[[10,20]]]),
        life_id_last=jnp.array([[10,21]]),alive=jnp.array([[[False,False]],[[True,True]]]),
        alive_last=jnp.array([[True,True]]),
        post_pos=jnp.array([[[[2.5,5.],[7.5,5.]]]]*2))
    glob=Global(jnp.array([[1.3],[1.2]]),jnp.array([[[1.,.3]],[[1.,.2]]]),jnp.array([[False],[True]]))
    builder=_per_annulus_episode_builder(SimpleNamespace(world=SimpleNamespace(size=(10.,10.))),
        'per_annulus',{'weight':1.,'params':{'organizer_type':'B','centers':((2.5,5),(7.5,5)),'island_radius':2.}},0)
    _,out=builder({'B':organizer},glob,None)
    np.testing.assert_array_equal(out.reward_terms[:,0,0],[1.,.5])
    np.testing.assert_allclose(out.rewards[:,0],[1.3,.7])
    np.testing.assert_array_equal(out.reward_terms[:,0,1],glob.reward_terms[:,0,1])
