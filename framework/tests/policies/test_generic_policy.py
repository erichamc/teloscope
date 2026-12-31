# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from types import SimpleNamespace
from flax.core import unfreeze
from flax.errors import ScopeParamShapeError

from biomarl.agents.policies.biopolicy import (
    GenericPolicy,
    _LIFECYCLE_PROBABILITY_CAP,
    _logistic_normal_log_prob,
    _sample_logistic_normal,
)
from biomarl.agents.policies.blocks import (
    N2_Env_to_Rec,
    lifecycle_init_biases,
    lifecycle_init_probabilities,
    renewal_step_count,
)
from biomarl.agents.policies.packer import RATE_ORDER, unpack_actions
from biomarl.agents.policies.rollout import build_static_action_score_mask
from biomarl.envs.core.action_scoring import (
    LIFECYCLE_BIRTH_BIT,
    LIFECYCLE_DEATH_BIT,
    LIFECYCLE_DIFFERENTIATE_BIT,
)
from biomarl.envs.core.perturbations import PolicyMutationState


def _action_dim(dims):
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


def _masking_policy_fixture():
    dims = {
        "surf_prod": 2,
        "field_endocytosis": 1,
        "tf_dt": 2,
        "tf_sigma": 1,
        "p_birth": 1,
        "p_differentiate": 2,
        "p_die": 1,
        "vel": 2,
    }
    policy = GenericPolicy(
        dims=dims,
        tf_dim=2,
        rec_dim=1,
        move_dim=2,
        policy_hidden=(8,),
        value_hidden=(8,),
        rate_cap=2.0,
        endocytosis_cap=1.5,
        tf_update_alpha=0.25,
        vmax=1.0,
        differentiate_child_types=("A", "B"),
    )
    obs = jnp.asarray(
        [[0.25, -0.5, 1.0], [-0.75, 0.5, 0.1]],
        dtype=jnp.float32,
    )
    tf = jnp.asarray([[0.2, 0.8], [0.6, 0.4]], dtype=jnp.float32)
    rec = jnp.asarray([[0.3], [0.9]], dtype=jnp.float32)
    pop = jnp.asarray([0.4, 0.6], dtype=jnp.float32)
    init_key, sample_key = jax.random.split(jax.random.PRNGKey(104))
    variables = policy.init(init_key, obs, tf, rec, population_vec=pop, rng=sample_key)
    return policy, variables["params"], obs, tf, rec, pop, sample_key, dims


def test_logistic_normal_log_prob_is_finite_at_action_boundaries():
    cap = jnp.array([500.0], dtype=jnp.float32)
    mu = jnp.array([0.0], dtype=jnp.float32)
    log_std = jnp.array([-1.0], dtype=jnp.float32)

    for x in (
        jnp.array([0.0], dtype=jnp.float32),
        jnp.array([500.0], dtype=jnp.float32),
        jnp.array([500.0], dtype=jnp.float16),
    ):
        logp = _logistic_normal_log_prob(x, mu, log_std, cap)
        assert np.all(np.isfinite(np.asarray(logp)))

    grad_at_cap = jax.grad(
        lambda m: _logistic_normal_log_prob(
            jnp.array([500.0], dtype=jnp.float32),
            jnp.array([m], dtype=jnp.float32),
            log_std,
            cap,
        )
    )(0.0)
    assert np.isfinite(np.asarray(grad_at_cap))


def test_logistic_normal_sampler_keeps_physical_actions_inside_cap():
    cap = jnp.array([500.0], dtype=jnp.float32)
    mu = jnp.array([12.0], dtype=jnp.float32)
    log_std = jnp.array([1.5], dtype=jnp.float32)

    action, logp, entropy = _sample_logistic_normal(
        mu[None, :],
        log_std[None, :],
        jax.random.PRNGKey(0),
        cap,
    )

    action_np = np.asarray(action)
    assert action_np[0, 0] > 0.0
    assert action_np[0, 0] < 500.0
    assert np.all(np.isfinite(np.asarray(logp)))
    assert np.all(np.isfinite(np.asarray(entropy)))


@pytest.mark.parametrize("receptor_gate", [False, True])
def test_generic_policy_sampling_and_log_prob_consistency(receptor_gate):
    dims = {
        "surf_prod": 2,
        "surf_decay": 1,
        "sec_prod": 1,
        "field_endocytosis": 1,
        "p_birth": 1,
        "p_die": 1,
        "vel": 3,
    }
    tf_dim = 4
    rec_dim = 5
    pop_dim = 2
    num_agents = 6

    policy = GenericPolicy(
        dims=dims,
        tf_dim=tf_dim,
        rec_dim=rec_dim,
        move_dim=dims.get("vel", 0),
        policy_hidden=(32, 32),
        value_hidden=(16, 16),
        rate_cap=5.0,
        receptor_gate=receptor_gate,
    )

    key = jax.random.PRNGKey(0)
    key, k_obs, k_tf, k_rec, k_pop, k_init, k_call, k_aux = jax.random.split(key, 8)

    obs = jax.random.normal(k_obs, (num_agents, 7), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (num_agents, tf_dim), dtype=jnp.float32)
    rec = jax.random.uniform(k_rec, (num_agents, rec_dim), dtype=jnp.float32)
    pop = jax.random.normal(k_pop, (pop_dim,), dtype=jnp.float32)

    variables = policy.init(k_init, obs, tf, rec, population_vec=pop, rng=k_aux)
    params = variables["params"]

    actor_kernel = params["actor_net"]["layers_0"]["kernel"]
    expected_actor_in = (obs.shape[-1] if not receptor_gate else rec_dim)
    if tf_dim > 0:
        expected_actor_in += tf_dim
    assert actor_kernel.shape[0] == expected_actor_in

    actions, values, extras = policy.apply(
        {"params": params}, obs, tf, rec, population_vec=pop, rng=k_call
    )

    assert actions.shape == (num_agents, _action_dim(dims))
    assert values.shape == (num_agents,)
    assert "logp" in extras and "entropy" in extras
    assert "rec_act" in extras
    assert "tf_next" not in extras

    logp = extras["logp"]
    entropy = extras["entropy"]
    assert logp.shape == (num_agents,)
    assert entropy.shape == (num_agents,)
    assert np.all(np.isfinite(np.array(actions)))
    assert np.all(np.isfinite(np.array(values)))
    assert np.all(np.isfinite(np.array(logp)))
    assert np.all(np.isfinite(np.array(entropy)))

    logp_eval = policy.apply(
        {"params": params}, obs, tf, rec, population_vec=pop, actions=actions, method=GenericPolicy.log_prob
    )
    np.testing.assert_allclose(np.array(logp_eval), np.array(logp), rtol=1e-5, atol=1e-5)

    rec_act = extras["rec_act"]
    assert rec_act.shape == (num_agents, rec_dim)
    rec_arr = np.array(rec_act)
    assert np.all(rec_arr >= 0.0)
    assert np.all(rec_arr <= 1.0)
    assert np.any(rec_arr > 1e-6)

    v2, logp2, entropy2 = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        actions=actions,
        rng=k_call,
        method=GenericPolicy.value_entropy_and_log_prob,
    )
    np.testing.assert_allclose(np.array(v2), np.array(values), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.array(logp2), np.array(logp), rtol=1e-5, atol=1e-5)
    assert entropy2.shape == entropy.shape
    assert np.all(np.isfinite(np.array(entropy2)))
    assert np.all(np.isfinite(np.array(entropy2)))


def test_generic_policy_movement_head_is_bounded_by_vmax_and_log_prob_consistent():
    dims = {"vel": 2}
    policy = GenericPolicy(
        dims=dims,
        tf_dim=2,
        rec_dim=2,
        move_dim=dims["vel"],
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
        vmax=0.1,
    )

    key = jax.random.PRNGKey(31)
    k_init, k_call, k_obs, k_tf, k_rec = jax.random.split(key, 5)
    obs = jax.random.normal(k_obs, (64, 4), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (64, 2), dtype=jnp.float32)
    rec = jax.random.uniform(k_rec, (64, 2), dtype=jnp.float32)

    variables = policy.init(k_init, obs, tf, rec, population_vec=None, rng=k_call)
    actions, _, extras = policy.apply(variables, obs, tf, rec, population_vec=None, rng=k_call)
    comps = unpack_actions(actions, dims, move_dim=dims["vel"], move_key="vel")

    assert np.all(np.abs(np.asarray(comps["vel"])) <= policy.vmax + 1e-6)
    logp_eval = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population_vec=None,
        actions=actions,
        method=GenericPolicy.log_prob,
    )
    np.testing.assert_allclose(np.asarray(logp_eval), np.asarray(extras["logp"]), rtol=1e-5, atol=1e-5)


def test_generic_policy_lifecycle_head_init_separates_birth_and_death_probabilities():
    dims = {"p_birth": 1, "p_die": 1}
    birth_renewal_steps = renewal_step_count(refractory_time=7.5, step_duration=2.0)
    policy = GenericPolicy(
        dims=dims,
        tf_dim=2,
        rec_dim=1,
        move_dim=0,
        birth_renewal_steps=birth_renewal_steps,
        policy_hidden=(8,),
        value_hidden=(8,),
    )

    key = jax.random.PRNGKey(31)
    k_init, k_obs, k_tf, k_rec = jax.random.split(key, 4)
    obs = jax.random.normal(k_obs, (3, 4), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (3, 2), dtype=jnp.float32)
    rec = jax.random.uniform(k_rec, (3, 1), dtype=jnp.float32)

    variables = policy.init(k_init, obs, tf, rec, population_vec=None, rng=k_init)
    params = variables["params"]
    expected_bias = np.asarray(
        lifecycle_init_biases(
            has_birth=True,
            has_die=True,
            birth_renewal_steps=birth_renewal_steps,
        ),
        dtype=np.float32,
    )

    np.testing.assert_allclose(
        np.asarray(params["bd_logits"]["bias"]),
        expected_bias,
        rtol=1e-6,
        atol=1e-6,
    )
    assert "bd_logstd" not in params

    init_prob = _LIFECYCLE_PROBABILITY_CAP / (1.0 + np.exp(-expected_bias))
    np.testing.assert_allclose(
        init_prob,
        np.asarray(
            lifecycle_init_probabilities(
                has_birth=True,
                has_die=True,
                birth_renewal_steps=birth_renewal_steps,
            ),
            dtype=np.float32,
        ),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(float(init_prob[1]), float(init_prob[0]) / birth_renewal_steps, rtol=1e-6, atol=1e-6)
    assert float(init_prob[0]) > float(init_prob[1])


def test_generic_policy_policy_mutation_is_deterministic_and_changes_actor_latent():
    dims = {"surf_prod": 1, "p_birth": 1}
    policy = GenericPolicy(
        dims=dims,
        tf_dim=2,
        rec_dim=2,
        move_dim=0,
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
    )

    key = jax.random.PRNGKey(5)
    k_init, k_obs, k_tf, k_rec = jax.random.split(key, 4)
    obs = jax.random.normal(k_obs, (3, 4), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (3, 2), dtype=jnp.float32)
    rec = jax.random.uniform(k_rec, (3, 2), dtype=jnp.float32)
    policy_active = jnp.array([True, True, False])
    policy_seed = jnp.array([7, 11, 13], dtype=jnp.int32)
    policy_scale = jnp.array([0.3, 0.3, 0.3], dtype=jnp.float32)

    variables = policy.init(
        k_init,
        obs,
        tf,
        rec,
        population_vec=None,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
        rng=k_init,
    )
    params = variables["params"]

    latent_base, _ = policy.apply({"params": params}, obs, tf, rec, method=GenericPolicy._actor_latent)
    latent_mut_1, _ = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
        method=GenericPolicy._actor_latent,
    )
    latent_mut_2, _ = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
        method=GenericPolicy._actor_latent,
    )
    latent_other_seed, _ = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        policy_mutation=_policy_mutation(
            policy_active,
            jnp.array([17, 19, 23], dtype=jnp.int32),
            policy_scale,
        ),
        method=GenericPolicy._actor_latent,
    )

    np.testing.assert_allclose(np.asarray(latent_mut_1), np.asarray(latent_mut_2), rtol=1e-6, atol=1e-6)
    assert not np.allclose(np.asarray(latent_base[:2]), np.asarray(latent_mut_1[:2]))
    assert np.allclose(np.asarray(latent_base[2]), np.asarray(latent_mut_1[2]))
    assert not np.allclose(np.asarray(latent_mut_1[:2]), np.asarray(latent_other_seed[:2]))


def test_generic_policy_policy_mutation_zero_scale_leaves_outputs_unchanged_and_critic_uses_only_scale():
    dims = {"surf_prod": 1, "p_birth": 1}
    policy = GenericPolicy(
        dims=dims,
        tf_dim=2,
        rec_dim=1,
        move_dim=0,
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
    )

    key = jax.random.PRNGKey(9)
    k_init, k_obs, k_tf, k_rec, k_rng = jax.random.split(key, 5)
    obs = jax.random.normal(k_obs, (4, 3), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (4, 2), dtype=jnp.float32)
    rec = jax.random.uniform(k_rec, (4, 1), dtype=jnp.float32)
    pop = jnp.array([0.1, -0.2], dtype=jnp.float32)
    inactive = jnp.array([False, False, False, False])
    zero_scale = jnp.zeros((4,), dtype=jnp.float32)
    nonzero_scale = jnp.full((4,), 0.4, dtype=jnp.float32)
    seeds_a = jnp.array([1, 2, 3, 4], dtype=jnp.int32)
    seeds_b = jnp.array([5, 6, 7, 8], dtype=jnp.int32)

    variables = policy.init(
        k_init,
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=_policy_mutation(inactive, seeds_a, zero_scale),
        rng=k_rng,
    )
    params = variables["params"]

    actions_zero_inactive, values_zero_inactive, extras_zero_inactive = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=_policy_mutation(inactive, seeds_a, zero_scale),
        rng=k_rng,
    )
    actions_zero_active, values_zero_active, extras_zero_active = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=_policy_mutation(jnp.ones((4,), dtype=jnp.bool_), seeds_b, zero_scale),
        rng=k_rng,
    )
    actions_inactive_nonzero, values_inactive_nonzero, extras_inactive_nonzero = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=_policy_mutation(inactive, seeds_b, nonzero_scale),
        rng=k_rng,
    )
    np.testing.assert_allclose(np.asarray(actions_zero_inactive), np.asarray(actions_zero_active), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(values_zero_inactive), np.asarray(values_zero_active), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(extras_zero_inactive["logp"]),
        np.asarray(extras_zero_active["logp"]),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(np.asarray(actions_zero_inactive), np.asarray(actions_inactive_nonzero), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(np.asarray(values_zero_inactive), np.asarray(values_inactive_nonzero), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(extras_zero_inactive["logp"]),
        np.asarray(extras_inactive_nonzero["logp"]),
        rtol=1e-6,
        atol=1e-6,
    )

    value_input_a = policy.apply(
        {"params": params},
        obs,
        tf,
        pop,
        policy_mutation=_policy_mutation(
            jnp.ones((4,), dtype=jnp.bool_),
            jnp.zeros((4,), dtype=jnp.int32),
            nonzero_scale,
        ),
        method=GenericPolicy._value_input,
    )
    value_input_b = policy.apply(
        {"params": params},
        obs,
        tf,
        pop,
        policy_mutation=_policy_mutation(
            jnp.ones((4,), dtype=jnp.bool_),
            jnp.zeros((4,), dtype=jnp.int32),
            nonzero_scale,
        ),
        method=GenericPolicy._value_input,
    )
    value_input_c = policy.apply(
        {"params": params},
        obs,
        tf,
        pop,
        policy_mutation=_policy_mutation(
            jnp.ones((4,), dtype=jnp.bool_),
            jnp.zeros((4,), dtype=jnp.int32),
            jnp.full((4,), 0.1, dtype=jnp.float32),
        ),
        method=GenericPolicy._value_input,
    )
    np.testing.assert_allclose(np.asarray(value_input_a), np.asarray(value_input_b), rtol=1e-6, atol=1e-6)
    assert not np.allclose(np.asarray(value_input_a), np.asarray(value_input_c))


def test_generic_policy_requires_current_value_shape_for_policy_mutation():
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

    key = jax.random.PRNGKey(29)
    k_init, k_obs, k_tf, k_rec, k_rng = jax.random.split(key, 5)
    obs = jax.random.normal(k_obs, (3, 4), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (3, 2), dtype=jnp.float32)
    rec = jax.random.normal(k_rec, (3, 1), dtype=jnp.float32)
    pop = jnp.array([0.1], dtype=jnp.float32)
    mutation = _policy_mutation(
        active=jnp.array([True, True, True]),
        seed=jnp.array([5, 7, 11], dtype=jnp.int32),
        scale=jnp.array([0.3, 0.4, 0.5], dtype=jnp.float32),
    )

    variables = policy.init(
        k_init,
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=k_rng,
    )
    params = variables["params"]

    current_value_input = policy.apply(
        {"params": params},
        obs,
        tf,
        pop,
        policy_mutation=mutation,
        method=GenericPolicy._value_input,
    )
    legacy_value_input = policy.apply(
        {"params": params},
        obs,
        tf,
        pop,
        method=GenericPolicy._value_input,
    )

    assert current_value_input.shape[-1] == legacy_value_input.shape[-1] + 1
    with pytest.raises(ScopeParamShapeError):
        policy.apply(
            {"params": params},
            obs,
            tf,
            rec,
            population_vec=pop,
            policy_mutation=mutation,
            rng=k_rng,
        )


@pytest.mark.parametrize(
    "settings,rate_bias,logstd",
    [({}, -6.5, 1.5), ({"rate_mu_bias_init": 0.0, "rate_logstd_init": -1.0}, 0.0, -1.0)],
)
def test_generic_policy_rate_head_initialization(settings, rate_bias, logstd):
    dims = {"surf_prod": 1, "sec_prod": 1, "field_endocytosis": 1}
    policy = GenericPolicy(
        dims=dims,
        tf_dim=2,
        rec_dim=1,
        move_dim=0,
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
        rate_cap=10.0,
        **settings,
    )

    key = jax.random.PRNGKey(17)
    k_init, k_call = jax.random.split(key)
    obs = jnp.zeros((1, 3), dtype=jnp.float32)
    tf = jnp.zeros((1, 2), dtype=jnp.float32)
    rec = jnp.zeros((1, 1), dtype=jnp.float32)

    variables = policy.init(k_init, obs, tf, rec, population_vec=None, rng=k_call)
    params = variables["params"]

    np.testing.assert_allclose(
        np.asarray(params["rates_mu"]["bias"]),
        np.asarray([rate_bias, rate_bias], dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(params["rates_logstd"]),
        np.asarray([logstd, logstd], dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(params["endo_mu"]["bias"]),
        np.asarray([-6.5], dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(params["endo_logstd"]),
        np.asarray([logstd], dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )

    latent, _ = policy.apply({"params": params}, obs, tf, rec, method=GenericPolicy._actor_latent)
    mu_rates, _, mu_endo, _, _, _, _, _ = policy.apply(
        {"params": params},
        latent,
        method=GenericPolicy._actor_heads,
    )
    initial_rates = 10.0 / (1.0 + np.exp(-np.asarray(mu_rates, dtype=np.float32)))
    initial_rate = 10.0 / (1.0 + np.exp(-np.asarray(mu_endo, dtype=np.float32)))
    np.testing.assert_allclose(initial_rates, 10 / (1 + np.exp(-rate_bias)), rtol=0.02)
    assert float(initial_rate.mean()) < 0.02


def test_generic_policy_sampling_and_log_prob_consistency_with_policy_mutation():
    dims = {"surf_prod": 1, "field_endocytosis": 1, "p_birth": 1}
    policy = GenericPolicy(
        dims=dims,
        tf_dim=2,
        rec_dim=2,
        move_dim=0,
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
        rate_cap=3.0,
    )

    key = jax.random.PRNGKey(17)
    k_init, k_obs, k_tf, k_rec, k_rng = jax.random.split(key, 5)
    obs = jax.random.normal(k_obs, (5, 4), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (5, 2), dtype=jnp.float32)
    rec = jax.random.uniform(k_rec, (5, 2), dtype=jnp.float32)
    pop = jnp.array([0.0, 1.0], dtype=jnp.float32)
    policy_active = jnp.array([True, True, True, False, True])
    policy_seed = jnp.array([3, 5, 7, 11, 13], dtype=jnp.int32)
    policy_scale = jnp.array([0.2, 0.4, 0.6, 0.8, 1.0], dtype=jnp.float32)

    variables = policy.init(
        k_init,
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
        rng=k_rng,
    )
    params = variables["params"]

    actions, values, extras = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
        rng=k_rng,
    )

    logp_eval = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        actions=actions,
        population_vec=pop,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
        method=GenericPolicy.log_prob,
    )
    v2, logp2, entropy2 = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        actions=actions,
        policy_mutation=_policy_mutation(policy_active, policy_seed, policy_scale),
        rng=k_rng,
        method=GenericPolicy.value_entropy_and_log_prob,
    )

    np.testing.assert_allclose(np.asarray(logp_eval), np.asarray(extras["logp"]), rtol=1e-5, atol=1e-5)


def test_generic_policy_tf_heads_are_bounded_and_log_prob_consistent():
    dims = {"tf_dt": 2, "tf_sigma": 1}
    alpha = 0.2
    policy = GenericPolicy(
        dims=dims,
        tf_dim=2,
        rec_dim=1,
        move_dim=0,
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
        tf_update_alpha=alpha,
    )

    key = jax.random.PRNGKey(23)
    k_init, k_obs, k_tf, k_rec, k_rng = jax.random.split(key, 5)
    obs = jax.random.normal(k_obs, (4, 3), dtype=jnp.float32)
    tf = jax.random.uniform(k_tf, (4, 2), minval=0.0, maxval=1.0, dtype=jnp.float32)
    rec = jax.random.uniform(k_rec, (4, 1), dtype=jnp.float32)

    variables = policy.init(k_init, obs, tf, rec, population_vec=None, rng=k_rng)
    params = variables["params"]
    actions, _, extras = policy.apply({"params": params}, obs, tf, rec, population_vec=None, rng=k_rng)
    comps = unpack_actions(actions, dims, move_dim=0, move_key="vel")

    tf_dt = np.asarray(comps["tf_dt"])
    tf_sigma = np.asarray(comps["tf_sigma"])
    assert np.all(tf_dt <= alpha + 1e-6)
    assert np.all(tf_dt >= -alpha - 1e-6)
    assert np.all(tf_sigma >= -1e-6)
    assert np.all(tf_sigma <= alpha + 1e-6)

    logp_eval = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=None,
        actions=actions,
        method=GenericPolicy.log_prob,
    )
    np.testing.assert_allclose(np.asarray(logp_eval), np.asarray(extras["logp"]), rtol=1e-4, atol=1e-4)


def test_generic_policy_tf_sigma_saturation_preserves_log_prob_consistency():
    policy = GenericPolicy(
        dims={"tf_sigma": 1},
        tf_dim=1,
        rec_dim=1,
        move_dim=0,
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
        tf_update_alpha=0.2,
    )

    key = jax.random.PRNGKey(29)
    k_init, k_obs, k_tf, k_rec, k_rng = jax.random.split(key, 5)
    obs = jax.random.normal(k_obs, (32, 3), dtype=jnp.float32)
    tf = jax.random.uniform(k_tf, (32, 1), minval=0.0, maxval=1.0, dtype=jnp.float32)
    rec = jax.random.uniform(k_rec, (32, 1), dtype=jnp.float32)

    variables = policy.init(k_init, obs, tf, rec, population_vec=None, rng=k_rng)
    params = unfreeze(variables["params"])
    params["tf_sigma_mu"]["bias"] = jnp.array([15.0], dtype=jnp.float32)
    params["tf_sigma_logstd"] = jnp.array([-3.0], dtype=jnp.float32)

    variables = {"params": params}
    actions, _, extras = policy.apply(variables, obs, tf, rec, population_vec=None, rng=k_rng)
    logp_eval = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population_vec=None,
        actions=actions,
        method=GenericPolicy.log_prob,
    )

    sigma = np.asarray(actions)
    assert np.all(sigma > 0.199)
    assert np.all(sigma <= 0.2 + 1e-6)
    np.testing.assert_allclose(np.asarray(logp_eval), np.asarray(extras["logp"]), rtol=1e-6, atol=1e-6)


def test_n2_receptor_sigmoid_mode_matches_legacy_transfer():
    key = jax.random.PRNGKey(123)
    rec_dim = 4
    obs_dim = 7
    batch = 6

    module = N2_Env_to_Rec(
        rec_dim=rec_dim,
        spatial_dim=1,
        hidden=(16, 16),
        activation_mode="sigmoid",
    )
    key, k_init, k_obs = jax.random.split(key, 3)
    obs = jax.random.uniform(k_obs, (batch, obs_dim), dtype=jnp.float32)
    rec_conc = jnp.ones((batch, rec_dim), dtype=jnp.float32)

    variables = module.init(k_init, obs, rec_conc)
    activations = module.apply(variables, obs, rec_conc)

    slope = jax.nn.softplus(jnp.asarray(module.hill_init_slope))
    expected = jax.nn.sigmoid(slope * (obs[:, :rec_dim] - 0.5))
    assert activations.shape == (batch, rec_dim)
    np.testing.assert_allclose(
        np.array(activations),
        np.array(expected),
        atol=5e-2,
        rtol=5e-2,
    )


def test_n2_receptor_sigmoid_mode_respects_concentration_gating():
    key = jax.random.PRNGKey(321)
    rec_dim = 3
    obs_dim = 5
    batch = 2

    module = N2_Env_to_Rec(
        rec_dim=rec_dim,
        spatial_dim=2,
        hidden=(8, 8),
        activation_mode="sigmoid",
    )
    key, k_init, k_obs, k_rec = jax.random.split(key, 4)
    obs = jax.random.uniform(k_obs, (batch, obs_dim), dtype=jnp.float32)
    rec_conc = jax.random.uniform(k_rec, (batch, rec_dim), dtype=jnp.float32)

    variables = module.init(k_init, obs, rec_conc)
    activations = module.apply(variables, obs, rec_conc)

    slope = jax.nn.softplus(jnp.asarray(module.hill_init_slope))
    base = jax.nn.sigmoid(slope * (obs[:, :rec_dim] - 0.5))
    expected = base * rec_conc
    assert activations.shape == (batch, rec_dim)
    np.testing.assert_allclose(
        np.array(activations),
        np.array(expected),
        atol=5e-2,
        rtol=5e-2,
    )


def test_generic_policy_local_differentiate_head_uses_reduced_width():
    dims = {"p_birth": 1, "p_differentiate": 2}
    tf_dim = 3
    rec_dim = 2
    batch = 4

    policy = GenericPolicy(
        dims=dims,
        tf_dim=tf_dim,
        rec_dim=rec_dim,
        move_dim=0,
        spatial_dim=1,
        policy_hidden=(16, 16),
        value_hidden=(8, 8),
        differentiate_child_types=("A", "C"),
    )

    key = jax.random.PRNGKey(7)
    k_init, k_call, k_obs, k_tf, k_rec = jax.random.split(key, 5)
    obs = jax.random.normal(k_obs, (batch, 5), dtype=jnp.float32)
    tf = jax.random.normal(k_tf, (batch, tf_dim), dtype=jnp.float32)
    rec = jax.random.uniform(k_rec, (batch, rec_dim), dtype=jnp.float32)

    variables = policy.init(k_init, obs, tf, rec, population_vec=None, rng=k_call)
    params = variables["params"]
    actions, _, extras = policy.apply({"params": params}, obs, tf, rec, population_vec=None, rng=k_call)

    assert actions.shape == (batch, _action_dim(dims))
    comps = unpack_actions(actions, dims, move_dim=0, move_key="vel")
    assert comps["p_differentiate"].shape == (batch, 2)
    np.testing.assert_allclose(
        np.asarray(comps["p_differentiate"]).sum(axis=1),
        np.ones(batch, dtype=np.float16),
        rtol=1e-4,
        atol=1e-4,
    )
    assert np.all(np.asarray(comps["p_differentiate"]) >= 0.0)

    logp_eval = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=None,
        actions=actions,
        method=GenericPolicy.log_prob,
    )
    np.testing.assert_allclose(np.asarray(logp_eval), np.asarray(extras["logp"]), rtol=1e-5, atol=1e-5)


def test_n2_receptor_hill_mode_matches_exact_hill_with_clamping():
    key = jax.random.PRNGKey(99)
    rec_dim = 3
    obs_dim = 4
    batch = 5

    module = N2_Env_to_Rec(
        rec_dim=rec_dim,
        spatial_dim=1,
        hidden=(8, 8),
        activation_mode="hill",
    )
    key, k_init = jax.random.split(key)
    # Include negative/near-zero values to exercise the safe clamp.
    obs = jnp.array(
        [
            [-1.0, 0.0, 0.25, 0.0],
            [0.5, 1.0, 2.0, 0.0],
            [0.01, 0.05, 0.1, 0.0],
            [3.0, 4.0, 5.0, 0.0],
            [0.2, 0.8, 1.5, 0.0],
        ],
        dtype=jnp.float32,
    )
    rec_conc = jnp.ones((batch, rec_dim), dtype=jnp.float32)

    variables = module.init(k_init, obs, rec_conc)
    activations = module.apply(variables, obs, rec_conc)

    slope = jax.nn.softplus(jnp.asarray(variables["params"]["hill_slope"]))
    log_k = jnp.asarray(variables["params"]["hill_log_K"])
    eps = jnp.asarray(1e-6, dtype=obs.dtype)
    obs_in = obs[:, :rec_dim]
    x_pos = jnp.maximum(obs_in, eps)
    k_pos = jnp.maximum(jnp.exp(log_k), eps)
    expected = (x_pos ** slope[None, :]) / (k_pos[None, :] ** slope[None, :] + x_pos ** slope[None, :])
    expected = jnp.where(obs_in <= 0.0, 0.0, expected)

    assert activations.shape == (batch, rec_dim)
    assert "hill_log_K" in variables["params"]
    assert "hill_midpoint" not in variables["params"]
    np.testing.assert_allclose(
        np.array(activations),
        np.array(expected),
        atol=5e-2,
        rtol=5e-2,
    )
    # Regression guard: exactly zero input should map to exactly zero activation.
    assert np.all(np.array(activations[0, :2]) == 0.0)


def test_n2_receptor_hill_mode_accepts_legacy_midpoint_params():
    key = jax.random.PRNGKey(123)
    module = N2_Env_to_Rec(
        rec_dim=2,
        spatial_dim=1,
        hidden=(4, 4),
        activation_mode="hill",
    )
    obs = jnp.array([[0.25, 1.0], [2.0, 4.0]], dtype=jnp.float32)
    rec_conc = jnp.ones((2, 2), dtype=jnp.float32)

    variables = module.init(key, obs, rec_conc)
    params = variables["params"]
    expected = module.apply(variables, obs, rec_conc)

    log_k = jnp.asarray(params["hill_log_K"])
    k_pos = jnp.exp(log_k)
    legacy_midpoint = jnp.log(jnp.expm1(k_pos))
    legacy_variables = {
        "params": {
            "hill_slope": params["hill_slope"],
            "hill_midpoint": legacy_midpoint,
        }
    }

    legacy_activations = module.apply(legacy_variables, obs, rec_conc)

    np.testing.assert_allclose(
        np.asarray(legacy_activations),
        np.asarray(expected),
        rtol=1e-5,
        atol=1e-5,
    )


def test_generic_policy_all_active_score_masks_reproduce_legacy_scalars():
    policy, params, obs, tf, rec, pop, key, dims = _masking_policy_fixture()
    action_dim = _action_dim(dims)
    all_active = jnp.ones((action_dim,), dtype=jnp.bool_)
    all_lifecycle = jnp.full(
        (obs.shape[0],),
        LIFECYCLE_BIRTH_BIT
        | LIFECYCLE_DIFFERENTIATE_BIT
        | LIFECYCLE_DEATH_BIT,
        dtype=jnp.uint8,
    )

    actions_legacy, values_legacy, extras_legacy = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=key,
    )
    actions_masked, values_masked, extras_masked = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=key,
        action_score_mask=all_active,
    )
    np.testing.assert_array_equal(np.asarray(actions_masked), np.asarray(actions_legacy))
    np.testing.assert_array_equal(np.asarray(values_masked), np.asarray(values_legacy))
    np.testing.assert_allclose(
        np.asarray(extras_masked["logp"]),
        np.asarray(extras_legacy["logp"]),
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(
        np.asarray(extras_masked["entropy"]),
        np.asarray(extras_legacy["entropy"]),
        rtol=2e-5,
        atol=2e-5,
    )

    logp_eval = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        actions_masked,
        population_vec=pop,
        action_score_mask=all_active,
        lifecycle_score_bits=all_lifecycle,
        method=GenericPolicy.log_prob,
    )
    np.testing.assert_allclose(
        np.asarray(logp_eval),
        np.asarray(extras_masked["logp"]),
        rtol=2e-5,
        atol=2e-5,
    )


def test_generic_policy_masks_continuous_movement_bernoulli_and_joint_dirichlet_scores():
    policy, params, obs, tf, rec, pop, key, dims = _masking_policy_fixture()
    action_dim = _action_dim(dims)
    no_static_scores = jnp.zeros((action_dim,), dtype=jnp.bool_)

    actions, _, extras = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=key,
        action_score_mask=no_static_scores,
    )
    np.testing.assert_array_equal(
        np.asarray(extras["non_lifecycle_logp"]),
        np.zeros((obs.shape[0],), dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(extras["non_lifecycle_entropy"]),
        np.zeros((obs.shape[0],), dtype=np.float32),
    )
    for score_name in (
        "birth_logp",
        "differentiate_logp",
        "death_logp",
        "birth_entropy",
        "differentiate_entropy",
        "death_entropy",
    ):
        np.testing.assert_array_equal(
            np.asarray(extras[score_name]),
            np.zeros((obs.shape[0],), dtype=np.float32),
        )

    spans = {}
    offset = 0
    for name in [*RATE_ORDER, "p_birth", "p_differentiate", "p_die", "vel"]:
        width = int(dims.get(name, 0))
        spans[name] = slice(offset, offset + width)
        offset += width
    partial_dirichlet = jnp.ones((action_dim,), dtype=jnp.bool_).at[
        spans["p_differentiate"].start
    ].set(False)
    _, _, partial_extras = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=key,
        action_score_mask=partial_dirichlet,
    )
    np.testing.assert_array_equal(
        np.asarray(partial_extras["differentiate_logp"]),
        np.zeros((obs.shape[0],), dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(partial_extras["differentiate_entropy"]),
        np.zeros((obs.shape[0],), dtype=np.float32),
    )

    fully_masked_logp = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        actions,
        population_vec=pop,
        action_score_mask=no_static_scores,
        lifecycle_score_bits=jnp.zeros((obs.shape[0],), dtype=jnp.uint8),
        method=GenericPolicy.log_prob,
    )
    np.testing.assert_array_equal(
        np.asarray(fully_masked_logp),
        np.zeros((obs.shape[0],), dtype=np.float32),
    )


def test_generic_policy_masked_head_parameter_change_leaves_ratio_one():
    policy, params, obs, tf, rec, pop, key, dims = _masking_policy_fixture()
    actions, _, _ = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=key,
    )
    action_dim = _action_dim(dims)
    mask = jnp.ones((action_dim,), dtype=jnp.bool_)
    birth_offset = sum(int(dims.get(name, 0)) for name in RATE_ORDER)
    mask = mask.at[birth_offset].set(False)
    lifecycle_bits = jnp.full(
        (obs.shape[0],),
        LIFECYCLE_BIRTH_BIT
        | LIFECYCLE_DIFFERENTIATE_BIT
        | LIFECYCLE_DEATH_BIT,
        dtype=jnp.uint8,
    )

    old_logp = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        actions,
        population_vec=pop,
        action_score_mask=mask,
        lifecycle_score_bits=lifecycle_bits,
        method=GenericPolicy.log_prob,
    )
    changed = unfreeze(params)
    changed["bd_logits"]["bias"] = changed["bd_logits"]["bias"].at[0].add(7.0)
    new_logp = policy.apply(
        {"params": changed},
        obs,
        tf,
        rec,
        actions,
        population_vec=pop,
        action_score_mask=mask,
        lifecycle_score_bits=lifecycle_bits,
        method=GenericPolicy.log_prob,
    )
    np.testing.assert_allclose(
        np.exp(np.asarray(new_logp - old_logp)),
        np.ones((obs.shape[0],), dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_generic_policy_fully_masked_actor_gradient_is_finite_and_zero():
    policy, params, obs, tf, rec, pop, key, dims = _masking_policy_fixture()
    actions, _, _ = policy.apply(
        {"params": params},
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=key,
    )
    score_mask = jnp.zeros((_action_dim(dims),), dtype=jnp.bool_)
    lifecycle_bits = jnp.zeros((obs.shape[0],), dtype=jnp.uint8)

    def masked_objective(actor_params):
        logp = policy.apply(
            {"params": actor_params},
            obs,
            tf,
            rec,
            actions,
            population_vec=pop,
            action_score_mask=score_mask,
            lifecycle_score_bits=lifecycle_bits,
            method=GenericPolicy.log_prob,
        )
        return jnp.sum(logp)

    grads = jax.grad(masked_objective)(params)
    for grad in jax.tree_util.tree_leaves(grads):
        assert np.all(np.isfinite(np.asarray(grad)))
        np.testing.assert_array_equal(np.asarray(grad), np.zeros_like(np.asarray(grad)))


def test_static_action_score_mask_projects_configured_channels_and_whole_heads():
    dims = {
        "surf_prod": 2,
        "sec_prod": 1,
        "rec_decay": 2,
        "p_birth": 1,
        "p_differentiate": 2,
        "p_die": 1,
        "vel": 2,
    }
    static = SimpleNamespace(
        action_dims=dims,
        static_surf_prod_mask=jnp.asarray([True, False, True]),
        surf_prod_idx=jnp.asarray([0, 1], dtype=jnp.int32),
        static_surf_decay_mask=jnp.zeros((0,), dtype=jnp.bool_),
        surf_decay_idx=jnp.zeros((0,), dtype=jnp.int32),
        static_sec_prod_mask=jnp.asarray([False]),
        sec_prod_idx=jnp.asarray([0], dtype=jnp.int32),
        static_sec_decay_mask=jnp.zeros((0,), dtype=jnp.bool_),
        sec_decay_idx=jnp.zeros((0,), dtype=jnp.int32),
        static_sec_release_mask=jnp.zeros((0,), dtype=jnp.bool_),
        sec_release_idx=jnp.zeros((0,), dtype=jnp.int32),
        static_rec_prod_mask=jnp.zeros((0,), dtype=jnp.bool_),
        rec_prod_idx=jnp.zeros((0,), dtype=jnp.int32),
        static_rec_decay_mask=jnp.asarray([False, True, False]),
        rec_decay_idx=jnp.asarray([1, 2], dtype=jnp.int32),
        static_field_endocytosis_mask=jnp.zeros((0,), dtype=jnp.bool_),
        static_differentiate_mask=True,
        random_move_scale=0.25,
    )

    mask = build_static_action_score_mask(static)
    np.testing.assert_array_equal(
        np.asarray(mask),
        np.asarray(
            [
                False,
                True,
                True,
                False,
                True,
                True,
                False,
                False,
                True,
                False,
                False,
            ],
            dtype=bool,
        ),
    )


def test_generic_policy_optional_global_head_preserves_legacy_tree_and_dual_api():
    dims = {"surf_prod": 1}
    legacy = GenericPolicy(
        dims=dims,
        tf_dim=1,
        rec_dim=0,
        move_dim=0,
        policy_hidden=(8,),
        value_hidden=(7,),
    )
    dual = legacy.clone(global_value_hidden=(5,))
    obs = jnp.array([[0.0, 0.0], [1.0, -1.0]], dtype=jnp.float32)
    tf = jnp.array([[0.0], [0.5]], dtype=jnp.float32)
    rec = jnp.zeros((2, 0), dtype=jnp.float32)
    pop = jnp.array([0.25, -0.25], dtype=jnp.float32)
    init_key, sample_key = jax.random.split(jax.random.PRNGKey(401))

    legacy_params = legacy.init(
        init_key,
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=sample_key,
    )["params"]
    dual_params = dual.init(
        init_key,
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=sample_key,
        method=GenericPolicy.mappo_sample,
    )["params"]

    assert "global_value_fn" not in legacy_params
    assert "global_value_fn" in dual_params
    assert set(legacy_params) == set(dual_params) - {"global_value_fn"}

    actions, individual_values, extras = dual.apply(
        {"params": dual_params},
        obs,
        tf,
        rec,
        population_vec=pop,
        rng=sample_key,
        method=GenericPolicy.mappo_sample,
    )
    (
        evaluated_individual,
        evaluated_global,
        logp,
        entropy,
    ) = dual.apply(
        {"params": dual_params},
        obs,
        tf,
        rec,
        pop,
        actions,
        rng=sample_key,
        method=GenericPolicy.mappo_value_entropy_and_log_prob,
    )
    critic_only_individual, critic_only_global = dual.apply(
        {"params": dual_params},
        obs,
        tf,
        rec,
        population_vec=pop,
        method=GenericPolicy.mappo_critic_values,
    )

    assert individual_values.shape == (2,)
    assert extras["global_value"].shape == (2,)
    assert evaluated_global.shape == (2,)
    assert logp.shape == entropy.shape == (2,)
    np.testing.assert_allclose(
        np.asarray(evaluated_individual), np.asarray(individual_values)
    )
    np.testing.assert_allclose(
        np.asarray(evaluated_global), np.asarray(extras["global_value"])
    )
    np.testing.assert_allclose(
        np.asarray(critic_only_individual), np.asarray(individual_values)
    )
    np.testing.assert_allclose(
        np.asarray(critic_only_global), np.asarray(extras["global_value"])
    )

    def critic_sum(params):
        individual, global_value = dual.apply(
            {"params": params},
            obs,
            tf,
            rec,
            population_vec=pop,
            method=GenericPolicy.mappo_critic_values,
        )
        return jnp.sum(individual) + jnp.sum(global_value)

    critic_grads = unfreeze(jax.grad(critic_sum)(dual_params))
    actor_grad_leaves = []
    critic_grad_leaves = []
    for root_name, subtree in critic_grads.items():
        leaves = jax.tree_util.tree_leaves(subtree)
        if root_name in {"value_fn", "global_value_fn"}:
            critic_grad_leaves.extend(leaves)
        else:
            actor_grad_leaves.extend(leaves)
    assert actor_grad_leaves
    assert all(np.all(np.asarray(leaf) == 0.0) for leaf in actor_grad_leaves)
    assert any(np.any(np.asarray(leaf) != 0.0) for leaf in critic_grad_leaves)
    assert not np.isclose(
        np.asarray(evaluated_global[0]), np.asarray(evaluated_global[1])
    )
