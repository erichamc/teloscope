# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Framework contracts for invariant sensing, equivariant steering and PPO replay."""

from dataclasses import asdict, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from biomarl.agents.policies import so2_velocity
from biomarl.agents.policies.constructor import build_policy_ctor
from biomarl.analysis.adapters import GenericPolicyAdapter
from biomarl.analysis.policy_probe import PolicyProbe
from biomarl.config.schemas import AgentTypeCfg, ExperimentCfg, ObservablesCfg, WorldCfg
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.envs.core import so2
from biomarl.experiment import preflight_variant
from biomarl.train.mappo import MAPPOConfig, build_runner


FEATURES = ["grad:F", "field:F:mean", "contactdir:L", "contact:L:sum", "grad:G"]
KEY = jax.random.PRNGKey(7)


def experiment(*, mobile=True, features=FEATURES, mode="so2", perturbations=None):
    cell = AgentTypeCfg(
        name="cell", max_agents=3, init_count=2,
        physics={"stationary": False, "vmax": 1., "cell_radius": 0.5},
        biochem={"surface": ["L"], "tf_dim": 1},
        observables=ObservablesCfg(list(features), mode),
        actions={"velocity": mobile, "surface_prod_channels": ["L"]},
        perturbations=perturbations or {},
    )
    return ExperimentCfg(
        types={"cell": cell},
        world=WorldCfg(size=[8., 8.], grid=[8, 8],
                       fields={"F": {"init": "random"}, "G": {"init": "random"}}),
        rewards={"terms": {"proliferation": {"weight": 1., "scope": "global", "target": {"cell": 2}}}},
    )


def test_observation_order_and_perturbed_sources():
    cfg = experiment(perturbations={
        "sensing_noise": {"feature_scales": {"contactdir:L": 0.4}},
        "mutations": {"apply_at_initialization": True, "observations": {
            "feature_scales": {"grad:G": 0.5}, "mode": "scale", "timing": "initialized",
            "per_agent_prob": 1., "per_step_prob": 1.,
        }},
    })
    env = BioMAREnv(cfg)
    _, state = env.reset(KEY)
    pop = state.pops["cell"]
    state = state.replace(cache=None, pops={"cell": pop.replace(
        pos=jnp.array([[3., 3.], [3.5, 3.5], [0., 0.]]),
        biochem=pop.biochem.replace(surf=jnp.ones_like(pop.biochem.surf)),
    )})
    layout = env.type_static["cell"].so2_layout
    assert layout.names == (
        "field:F:mean", "contact:L:sum", "norm:grad:F", "norm:contactdir:L", "norm:grad:G",
        "dot:grad:F|contactdir:L", "dot:grad:F|grad:G", "dot:contactdir:L|grad:G",
        "cross:grad:F|contactdir:L", "cross:grad:F|grad:G", "cross:contactdir:L|grad:G",
    )
    cart = BioMAREnv(experiment(features=layout.sources, mode="cartesian"))
    raw = cart._observe_pack(state)["cell"]
    obs, sources = env._observe_pack_with_sources(state, replay_types=("cell",))
    scalars, vectors = layout.split_sources(sources["cell"])
    scalars0, vectors0 = layout.split_sources(raw)
    np.testing.assert_array_equal(scalars, scalars0)
    np.testing.assert_allclose(vectors[:, 0], vectors0[:, 0], atol=1e-7)
    np.testing.assert_allclose(vectors[:, 2], vectors0[:, 2] * 0.5, atol=1e-7)
    original, noisy = vectors0[:2, 1], vectors[:2, 1]
    assert not np.allclose(noisy, original)
    np.testing.assert_allclose(noisy[:, 0] * original[:, 1], noisy[:, 1] * original[:, 0])
    assert np.all((noisy * original).sum(axis=-1) > 0)
    np.testing.assert_array_equal(layout.encode_sources(sources["cell"]), obs["cell"])
    np.testing.assert_array_equal(obs["cell"][~pop.alive], 0.)


@pytest.mark.parametrize("vectors,rank", [
    ([[0., 0.], [0., 0.], [0., 0.]], 0),
    ([[1., 1.], [0., 0.], [-2., -2.]], 1),
    ([[0., 1.], [0., 0.], [-2., 1.]], 2),
])
def test_rotation_reflection_and_velocity_density(vectors, rank):
    layout = so2.SO2Layout((), ("grad:F", "contactdir:L", "grad:G"))
    vectors = jnp.array([vectors])
    scalars = jnp.zeros((1, 0))
    weights = jnp.array([0.5, -0.2, 0.8])
    log_scales = jnp.array([-0.5, -0.3, -0.8])
    obs = so2.encode(scalars, vectors)
    reflected = so2.encode(scalars, vectors * jnp.array([1., -1.]))
    np.testing.assert_allclose(reflected[:, :-3], obs[:, :-3])
    np.testing.assert_allclose(reflected[:, -3:], -obs[:, -3:])
    angle = 0.71
    rot = jnp.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    outputs = []
    for cues in (vectors, vectors @ rot.T):
        encoded = so2.encode(scalars, cues)
        np.testing.assert_allclose(encoded, obs, atol=2e-6)
        law = so2_velocity.distribution(encoded, layout, weights, log_scales)
        assert int(law.rank[0]) == rank
        axis = so2.world_axis(cues)
        mean_xy = so2.world_velocity_yx(law.mean, axis)[:, ::-1]
        np.testing.assert_allclose(mean_xy, (weights[:, None] * cues).sum(axis=1), atol=2e-6)
        action, score, entropy = so2_velocity.sample(law, 1., KEY)
        np.testing.assert_allclose(score, so2_velocity.log_prob(action, law, 1.))
        assert np.isfinite(entropy).all() and np.linalg.norm(action) < 1.
        if rank == 0:
            np.testing.assert_array_equal(action, 0.)
            np.testing.assert_array_equal(score, 0.)
            np.testing.assert_array_equal(entropy, 0.)
        else:
            local_cues = np.asarray(so2.local_vectors(encoded, layout))[0, :, :rank]
            weighted_cues = np.exp(log_scales)[:, None] * local_cues
            reference = multivariate_normal(np.asarray(weights) @ local_cues, weighted_cues.T @ weighted_cues)
            remaining = 1. - np.linalg.norm(action)
            log_jacobian = (rank + 1) * np.log(remaining)
            raw = np.asarray(action)[0, :rank] / remaining
            np.testing.assert_allclose(score, reference.logpdf(raw) - log_jacobian, atol=3e-6)
            np.testing.assert_allclose(entropy, reference.entropy() + log_jacobian, atol=3e-6)
        if rank < 2:
            assert np.isneginf(so2_velocity.log_prob(jnp.array([[0., 0.1]]), law, 1.)).all()
        outputs.append((so2.world_velocity_yx(action, axis)[:, ::-1], score))
    np.testing.assert_allclose(outputs[1][0], outputs[0][0] @ rot.T, atol=1e-6)
    np.testing.assert_allclose(outputs[1][1], outputs[0][1], atol=1e-5)


def test_contact_gated_single_cue_moves_along_sensed_gradient():
    cfg = experiment(features=["grad:G"])
    cfg.types["cell"].actions.velocity_requires_contact = True
    env = BioMAREnv(cfg)
    _, state = env.reset(KEY)
    pop = state.pops["cell"]
    fields = state.fields.at[1].set(jnp.broadcast_to(jnp.arange(8)[:, None], (8, 8)))
    local = jnp.tile(jnp.array([[0., 0.25, 0.]]), (3, 1))  # production, parallel, transverse
    for separation, expected in ((0.75, 0.25), (1.5, 0.)):
        pos = jnp.array([[3., 3.], [3., 3. + separation], [0., 0.]])
        scene = state.replace(fields=fields, pops={"cell": pop.replace(pos=pos)}, cache=None)
        stepped = jax.jit(env.step_core)(scene, {"cell": local})
        np.testing.assert_allclose(stepped.active_vel["cell"][:2], [[expected, 0.]] * 2)


@pytest.mark.parametrize("features,dim", [
    (["grad:F:x"], 2), (["contactdir:L:y"], 2), (["grad:F", "grad:F"], 2),
    (["grad:F"], 1), (["self:vel:x"], 2),
])
def test_invalid_so2_declarations(features, dim):
    with pytest.raises(ValueError):
        ObservablesCfg(features, "so2").so2_layout(dim)


def test_scalar_only_and_invalid_steering_configs():
    cfg = experiment(mobile=False, features=["field:F:mean"])
    env = BioMAREnv(cfg)
    _, state = env.reset(KEY)
    assert env._observe_pack(state)["cell"].shape == (3, 1)
    cfg.types["cell"].actions.velocity = True
    with pytest.raises(ValueError, match="grad or contactdir"):
        BioMAREnv(cfg)
    cfg.types["cell"].observables.features = ["grad:F"]
    cfg.types["cell"].static_actions.random_move_scale = 1.
    with pytest.raises(ValueError, match="random_move_scale"):
        BioMAREnv(cfg)


@pytest.mark.parametrize("target", ["grad:F:x", "norm:grad:F", "field:F:mean"])
def test_noise_requires_a_declared_vector(target):
    with pytest.raises(ValueError, match="unknown features"):
        BioMAREnv(experiment(perturbations={"sensing_noise": {"feature_scales": {target: 1.}}}))


def test_policy_probe_packs_two_velocity_components_for_three_cues():
    env = BioMAREnv(experiment())
    _, state = env.reset(KEY)
    policy = build_policy_ctor(kind="generic", params={"policy_hidden": [8], "value_hidden": [8]})(env, "cell")
    obs = env._observe_pack(state)["cell"]
    tf, rec = state.pops["cell"].biochem.tf, state.pops["cell"].biochem.rec
    params = policy.init(KEY, obs, tf, rec, rng=KEY)["params"]
    ts = env.type_static["cell"]
    probe = PolicyProbe(env=env, adapters={"cell": GenericPolicyAdapter(policy)}, params_by_type={"cell": params},
                        dims_meta={"cell": (ts.action_dims, 2)}, policy_meta={})
    result = probe.evaluate(type_name="cell", obs_vec=obs, tf=tf, rec_conc=rec, batch_axis=True)
    assert result.heads["n4"]["mu"].shape == (3, 3)
    assert result.deterministic_packed_action.shape == (3, 3)  # surface production and local velocity
    vel = result.deterministic_components["vel"]
    assert vel.shape == (3, 2)
    assert np.all(np.linalg.norm(vel, axis=-1) <= policy.vmax)
    np.testing.assert_array_equal(vel, result.deterministic_packed_action[:, -2:])


def test_preflight_detects_same_width_reordering(tmp_path):
    cfg = experiment()
    parent = {"experiment": asdict(cfg), "policy": {"kind": "generic"}}
    cfg.types["cell"].observables.features.reverse()
    child = {**parent, "experiment": asdict(cfg)}
    report = preflight_variant(parent_config=parent, resolved_config=child, task_root=tmp_path)
    change = report["compatibility"]["types"]["cell"]
    assert change["parent"]["observation_dim"] == change["child"]["observation_dim"] == 11
    assert change["changed_fields"] == ["so2_features"]


def test_mappo_compact_replay_matches_dense_hook_and_diagnostics():
    cfg = experiment(perturbations={"sensing_noise": {"feature_scales": {"grad:F": 0.3}}})
    env = BioMAREnv(cfg)
    layout = env.type_static["cell"].so2_layout
    assert layout.saves_replay_bytes(jnp.float32)
    training = MAPPOConfig(
        horizon=3, num_envs=1, epochs=1, minibatch_size=9, policy_compute_dtype="bf16",
        policy_ctor=build_policy_ctor(kind="generic", params={"policy_hidden": [8], "value_hidden": [8]}),
    )

    def dense_hook(trajectories, global_trajectory, state):
        assert trajectories["cell"].obs.shape[-1] == len(layout.names)
        return trajectories, global_trajectory

    results = []
    for hook in (None, dense_hook):
        runner = build_runner(env, cfg, steps=1, config=replace(training, episode_reward_fn=hook), rng_key=KEY)
        diagnostic, _ = runner.collect_diagnostic_rollout(runner.initial_state)
        assert diagnostic["cell"].obs.shape == (3, 1, 3, 11)
        assert diagnostic["cell"].obs.dtype == jnp.float32
        state, metrics, _ = runner.run_steps(runner.initial_state, 1)
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(metrics))
        results.append(state[0]["cell"].params)
    for compact, dense in zip(jax.tree.leaves(results[0]), jax.tree.leaves(results[1])):
        np.testing.assert_allclose(compact, dense, atol=2e-6, rtol=2e-6)
