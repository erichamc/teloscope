# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax
import numpy as np
import pytest
from flax.core import unfreeze, freeze
from biomarl.train.mappo import MAPPOConfig, build_runner, train
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.network import save_params
from .test_mappo_training import _build_minimal_env_with_terms, _small_generic_policy, _assert_tree_allclose

@pytest.mark.parametrize('corruption', [None, 'missing_head', 'wrong_shape'])
def test_compact_critic_warm_start_validates_and_trains(tmp_path, corruption):
    env, exp = _build_minimal_env_with_terms()
    cfg = MAPPOConfig(horizon=2, minibatch_size=2, epochs=1, num_envs=1,
        policy_ctor=_small_generic_policy, donate_env_state=False, donate_trainstate=False,
        global_credit_mode='agent_life_gae', agent_global_critic_input_profile='compact_state',
        individual_critic_input_profile='compact_state', entropy_coef=0.0)
    source = build_runner(env, exp, steps=1, config=cfg, rng_key=jax.random.PRNGKey(17))
    params = source.initial_state[0]['A'].params
    altered = unfreeze(params)
    assert 'global_value_fn' in altered
    if corruption == 'missing_head':
        del altered['global_value_fn']
    elif corruption == 'wrong_shape':
        from flax.traverse_util import flatten_dict, unflatten_dict
        flat = flatten_dict(altered)
        key = next(k for k,v in flat.items() if k[0]=='global_value_fn' and np.ndim(v)==2)
        flat[key] = flat[key][:-1]
        altered = unflatten_dict(flat)
    save_params({'A':freeze(altered)}, tmp_path/'params')
    exp.types['A'].init_params_path = str(tmp_path/'params')
    target_env = BioMAREnv(exp)
    if corruption:
        with pytest.raises(ValueError, match='structurally incompatible|shape mismatch'):
            build_runner(target_env, exp, steps=1, config=cfg, rng_key=jax.random.PRNGKey(19))
        return
    target = build_runner(target_env, exp, steps=1, config=cfg, rng_key=jax.random.PRNGKey(19))
    _assert_tree_allclose(target.initial_state[0]['A'].params, params)
    result = train(target_env, exp, steps=1, config=cfg, rng_key=jax.random.PRNGKey(19))
    leaves = jax.tree_util.tree_leaves(result['params_by_type']['A'])
    assert all(np.isfinite(np.asarray(v)).all() for v in leaves)
    assert any(not np.array_equal(a,b) for a,b in zip(jax.tree_util.tree_leaves(params), leaves))
