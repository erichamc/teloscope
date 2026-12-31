# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import jax
import jax.numpy as jnp
import pytest
from flax.errors import ScopeParamShapeError

from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.analysis.adapters import GenericPolicyAdapter
from biomarl.envs.core.perturbations import PolicyMutationState


def _action_dim(dims):
    from biomarl.agents.policies.packer import RATE_ORDER

    total = 0
    for name in RATE_ORDER:
        total += dims.get(name, 0)
    total += dims.get("p_birth", 0)
    total += dims.get("p_differentiate", 0)
    total += dims.get("p_die", 0)
    total += dims.get("vel", 0)
    return total


def _policy_mutation(active, seed, scale):
    return PolicyMutationState(active=active, seed=seed, scale=scale)


def test_generic_policy_adapter_cid():
    dims = {
        "surf_prod": 2,
        "surf_decay": 1,
        "sec_prod": 1,
        "sec_decay": 1,
        "sec_release": 1,
        "rec_prod": 1,
        "rec_decay": 1,
        "field_endocytosis": 1,
        "p_birth": 1,
        "p_die": 1,
        "vel": 3,
    }
    tf_dim = 4
    rec_dim = 2
    batch = 5
    pop_dim = 3

    policy = GenericPolicy(
        dims=dims,
        tf_dim=tf_dim,
        rec_dim=rec_dim,
        move_dim=dims["vel"],
        spatial_dim=1,
        policy_hidden=(32, 32),
        value_hidden=(16, 16),
    )

    key = jax.random.PRNGKey(0)
    k_init, k_sample, k_obs, k_tf, k_rec, k_pop = jax.random.split(key, 6)

    obs = jax.random.normal(k_obs, (batch, 7), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (batch, tf_dim), dtype=jnp.float32)
    rec = jax.random.normal(k_rec, (batch, rec_dim), dtype=jnp.float32)
    pop = jax.random.normal(k_pop, (pop_dim,), dtype=jnp.float32)

    variables = policy.init(k_init, obs, tf, rec, population_vec=pop, rng=k_sample)
    params = variables["params"]

    adapter = GenericPolicyAdapter(policy)

    cid = adapter.intermediates(params, obs, tf, rec, population_vec=pop)
    assert cid["obs"].shape == obs.shape
    assert cid["tf_pre"].shape == tf.shape
    latent_expected, rec_act_expected = policy.apply(
        {"params": params}, obs, tf, rec, method=GenericPolicy._actor_latent
    )
    assert cid["tf_post"].shape[0] == batch
    np.testing.assert_allclose(
        np.asarray(cid["tf_post"]),
        np.asarray(latent_expected),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(cid["rec_act"]),
        np.asarray(rec_act_expected),
        rtol=1e-6,
        atol=1e-6,
    )
    assert cid["rec_conc"].shape == rec.shape

    action_dim = _action_dim(dims)
    assert cid["packed_action"].shape == (batch, action_dim)
    assert cid["logp"].shape == (batch, 1)
    assert cid["entropy"].shape == (batch, 1)

    def _value_forward(module, obs_vec, tf_vec, rec_vec, population_vec):
        del rec_vec
        v_in = module._value_input(obs_vec, tf_vec, population_vec)
        return v_in, module.value_fn(v_in)

    value_input, expected_value = policy.apply(
        {"params": params}, obs, tf, rec, population_vec=pop, method=_value_forward
    )
    np.testing.assert_allclose(np.asarray(cid["value"]), np.asarray(expected_value), rtol=1e-6, atol=1e-6)

    result = adapter.apply(params, obs, tf, rec, population_vec=pop)
    assert "heads" in result and "cid" in result
    assert result["value_latent"].shape == cid["value_latent"].shape
    np.testing.assert_allclose(
        np.asarray(result["value"]),
        np.asarray(expected_value),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(result["value_latent"]),
        np.asarray(value_input),
        rtol=1e-6,
        atol=1e-6,
    )

    sample = adapter.sample_actions(params, obs, tf, rec, population_vec=pop, rng=k_sample)
    assert sample["packed_action"].shape == (batch, action_dim)
    assert sample["logp"].shape == (batch, 1)
    assert sample["entropy"].shape == (batch, 1)
    assert set(sample["components"].keys())

    cid_sample = sample["cid"]
    np.testing.assert_allclose(
        np.asarray(cid_sample["packed_action"]),
        np.asarray(sample["packed_action"]),
        rtol=1e-6,
        atol=1e-6,
    )


def test_generic_policy_adapter_honors_receptor_gate():
    dims = {"rec_prod": 1, "rec_decay": 1}
    tf_dim = 3
    rec_dim = 2
    batch = 4

    policy = GenericPolicy(
        dims=dims,
        tf_dim=tf_dim,
        rec_dim=rec_dim,
        move_dim=dims.get("vel", 0),
        spatial_dim=1,
        receptor_gate=True,
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
    )

    key = jax.random.PRNGKey(42)
    k_init, k_sample, k_obs, k_tf, k_rec = jax.random.split(key, 5)

    obs = jax.random.normal(k_obs, (batch, 5), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (batch, tf_dim), dtype=jnp.float32)
    rec = jax.random.normal(k_rec, (batch, rec_dim), dtype=jnp.float32)

    variables = policy.init(k_init, obs, tf, rec, population_vec=None, rng=k_sample)
    params = variables["params"]

    adapter = GenericPolicyAdapter(policy)

    cid = adapter.intermediates(params, obs, tf, rec)
    latent_expected, rec_act_expected = policy.apply(
        {"params": params}, obs, tf, rec, method=GenericPolicy._actor_latent
    )
    np.testing.assert_allclose(
        np.asarray(cid["tf_post"]),
        np.asarray(latent_expected),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(cid["rec_act"]),
        np.asarray(rec_act_expected),
        rtol=1e-6,
        atol=1e-6,
    )


def test_generic_policy_adapter_threads_policy_mutation_state():
    dims = {"surf_prod": 1, "p_birth": 1}
    policy = GenericPolicy(
        dims=dims,
        tf_dim=2,
        rec_dim=1,
        move_dim=0,
        spatial_dim=1,
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
    )

    key = jax.random.PRNGKey(123)
    k_init, k_sample, k_obs, k_tf, k_rec = jax.random.split(key, 5)
    obs = jax.random.normal(k_obs, (3, 4), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (3, 2), dtype=jnp.float32)
    rec = jax.random.normal(k_rec, (3, 1), dtype=jnp.float32)
    pop = jnp.array([0.3], dtype=jnp.float32)
    policy_active = jnp.array([True, True, False])
    policy_seed = jnp.array([11, 17, 23], dtype=jnp.int32)
    policy_scale = jnp.array([0.4, 0.2, 0.9], dtype=jnp.float32)

    variables = policy.init(
        k_init,
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
        rng=k_sample,
    )
    params = variables["params"]
    adapter = GenericPolicyAdapter(policy)

    cid = adapter.intermediates(
        params,
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
    )
    latent_expected, _ = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
        method=GenericPolicy._actor_latent,
    )
    np.testing.assert_allclose(np.asarray(cid["tf_post"]), np.asarray(latent_expected), rtol=1e-6, atol=1e-6)

    sample = adapter.sample_actions(
        params,
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
        rng=k_sample,
    )
    assert sample["packed_action"].shape[0] == obs.shape[0]
    assert sample["value"].shape == (obs.shape[0],)


def test_generic_policy_adapter_sample_actions_fails_when_value_input_shape_mismatches():
    dims = {"surf_prod": 1, "p_birth": 1}
    policy = GenericPolicy(
        dims=dims,
        tf_dim=2,
        rec_dim=1,
        move_dim=0,
        spatial_dim=1,
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
    )

    key = jax.random.PRNGKey(321)
    k_init, k_sample, k_obs, k_tf, k_rec = jax.random.split(key, 5)
    obs = jax.random.normal(k_obs, (3, 4), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (3, 2), dtype=jnp.float32)
    rec = jax.random.normal(k_rec, (3, 1), dtype=jnp.float32)
    pop = jnp.array([0.1], dtype=jnp.float32)

    variables = policy.init(
        k_init,
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=k_sample,
    )
    params = variables["params"]
    adapter = GenericPolicyAdapter(policy)
    mutation = _policy_mutation(
        active=jnp.array([True, True, True]),
        seed=jnp.array([5, 7, 11], dtype=jnp.int32),
        scale=jnp.array([0.3, 0.4, 0.5], dtype=jnp.float32),
    )
    with pytest.raises(ScopeParamShapeError):
        adapter.sample_actions(
            params,
            obs,
            tf,
            rec,
            population_vec=pop,
            policy_mutation=mutation,
            rng=k_sample,
        )


def test_generic_policy_adapter_probes_agent_global_head_only_explicitly():
    policy = GenericPolicy(
        dims={"surf_prod": 1},
        tf_dim=1,
        rec_dim=0,
        move_dim=0,
        policy_hidden=(8,),
        value_hidden=(6,),
        global_value_hidden=(5,),
    )
    obs = jnp.array([[0.0, 0.5], [1.0, -0.5]], dtype=jnp.float32)
    tf = jnp.array([[0.0], [0.25]], dtype=jnp.float32)
    rec = jnp.zeros((2, 0), dtype=jnp.float32)
    pop = jnp.array([0.2], dtype=jnp.float32)
    key = jax.random.PRNGKey(902)
    params = policy.init(
        key,
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=key,
        method=GenericPolicy.mappo_sample,
    )["params"]
    adapter = GenericPolicyAdapter(policy)

    ordinary = adapter.apply(params, obs, tf, rec, population_vec=pop)
    global_value = adapter.global_value(params, obs, tf, population_vec=pop)

    assert ordinary["value"].shape == (2,)
    assert "global_value" not in ordinary
    assert global_value.shape == (2,)


def test_generic_policy_adapter_probes_compact_global_head_with_dead_mask():
    policy = GenericPolicy(
        dims={"surf_prod": 1},
        tf_dim=1,
        rec_dim=1,
        move_dim=0,
        policy_hidden=(8,),
        value_hidden=(6,),
        global_value_hidden=(5,),
    )
    obs = jnp.array([[0.0, 0.5], [1.0, -0.5]], dtype=jnp.float32)
    tf = jnp.array([[0.0], [0.25]], dtype=jnp.float32)
    rec = jnp.array([[0.1], [999.0]], dtype=jnp.float32)
    pop = jnp.array([0.2], dtype=jnp.float32)
    extras = jnp.array([[0.3, 0.4], [999.0, 999.0]], dtype=jnp.float32)
    time_to_go = jnp.zeros((2, 1), dtype=jnp.float32)
    critic_alive = jnp.array([True, False])
    key = jax.random.PRNGKey(903)
    params = policy.init(
        key,
        obs,
        tf,
        rec,
        population_vec=pop,
        critic_extras=extras,
        time_to_go=time_to_go,
        critic_alive=critic_alive,
        rng=key,
        method=GenericPolicy.mappo_sample,
    )["params"]
    adapter = GenericPolicyAdapter(policy)

    values = adapter.global_value(
        params,
        obs,
        tf,
        population_vec=pop,
        rec_conc=rec,
        critic_extras=extras,
        time_to_go=time_to_go,
        critic_alive=critic_alive,
    )
    assert values.shape == (2,)
    assert float(values[0]) != 0.0
    assert float(values[1]) == 0.0
    with pytest.raises(ValueError, match="requires rec_conc"):
        adapter.global_value(
            params,
            obs,
            tf,
            population_vec=pop,
            critic_extras=extras,
            time_to_go=time_to_go,
            critic_alive=critic_alive,
        )


def test_generic_policy_adapter_probes_compact_individual_head_actor_free():
    policy = GenericPolicy(
        dims={"surf_prod": 1},
        tf_dim=1,
        rec_dim=1,
        move_dim=0,
        policy_hidden=(8,),
        value_hidden=(6,),
    )
    obs = jnp.array([[0.0, 0.5], [1.0, -0.5]], dtype=jnp.float32)
    tf = jnp.array([[0.0], [0.25]], dtype=jnp.float32)
    rec = jnp.array([[0.1], [999.0]], dtype=jnp.float32)
    pop = jnp.array([0.2], dtype=jnp.float32)
    extras = jnp.array([[0.3, 0.4], [999.0, 999.0]], dtype=jnp.float32)
    time_to_go = jnp.zeros((2, 1), dtype=jnp.float32)
    critic_alive = jnp.array([True, False])
    key = jax.random.PRNGKey(904)
    params = policy.init(
        key,
        obs,
        tf,
        rec,
        population_vec=pop,
        critic_extras=extras,
        time_to_go=time_to_go,
        critic_alive=critic_alive,
        individual_critic_compact=True,
        rng=key,
        method=GenericPolicy.mappo_sample,
    )["params"]
    adapter = GenericPolicyAdapter(
        policy,
        individual_critic_input_profile="compact_state",
    )

    # Ordinary actor probes remain available without pretending that their
    # observation-only value placeholder is the compact critic prediction.
    actor_outputs = adapter.apply(params, obs, tf, rec, population_vec=pop)
    sampled = adapter.sample_actions(
        params,
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=key,
    )
    assert actor_outputs["heads"]["n1"]["mu"].shape == (2, 1)
    assert sampled["packed_action"].shape == (2, 1)
    np.testing.assert_array_equal(
        np.asarray(actor_outputs["value"]),
        np.zeros((2,), dtype=np.float32),
    )

    values = adapter.individual_value(
        params,
        obs,
        tf,
        population_vec=pop,
        rec_conc=rec,
        critic_extras=extras,
        time_to_go=time_to_go,
        critic_alive=critic_alive,
    )
    assert values.shape == (2,)
    assert float(values[0]) != 0.0
    assert float(values[1]) == 0.0
    with pytest.raises(ValueError, match="requires rec_conc"):
        adapter.individual_value(
            params,
            obs,
            tf,
            population_vec=pop,
            critic_extras=extras,
            time_to_go=time_to_go,
            critic_alive=critic_alive,
        )
