# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import jax
import jax.numpy as jnp
import json

from biomarl.agents.policies.constructor import build_policy_ctor
from biomarl.analysis.adapters import GenericPolicyAdapter
from biomarl.analysis.capture import Tracer
from biomarl.analysis.types import TraceSpec
from biomarl.envs.core.perturbations import PolicyMutationState
from biomarl.config.schemas import (
    AliveClampCfg,
    ActionsCfg,
    AgentTypeCfg,
    BiochemChannelsCfg,
    ContactCfg,
    ExperimentCfg,
    IntRangeCfg,
    LifecycleMutationCfg,
    ObservationMutationCfg,
    ObservablesCfg,
    PhysicsCfg,
    RewardsCfg,
    RewardsTermCfg,
    TransientPopulationPulseCfg,
    TypePerturbationsCfg,
    TypeMutationsCfg,
    WorldCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv

from .._config_utils import load_experiment_cfg


def _build_policy(env: BioMAREnv, type_name: str):
    return build_policy_ctor(
        kind="generic",
        params={
            "policy_hidden": (32, 32),
            "value_hidden": (32, 32),
            "rec_activation_hidden": (32, 32),
        },
    )(env, type_name)


def _init_policy_params(
    env: BioMAREnv,
    type_name: str,
    policy,
    key: jax.Array,
    obs: jnp.ndarray,
    tf: jnp.ndarray,
    rec: jnp.ndarray,
    pop_vec: jnp.ndarray,
):
    ts = env.type_static[type_name]
    k_init, k_call = jax.random.split(key)
    policy_mutation = None
    if bool(ts.has_policy_mutation):
        policy_mutation = PolicyMutationState(
            active=jnp.zeros((ts.N,), dtype=jnp.bool_),
            seed=jnp.zeros((ts.N,), dtype=jnp.int32),
            scale=jnp.zeros((ts.N,), dtype=obs.dtype),
        )
    variables = policy.init(
        k_init,
        obs,
        tf,
        rec,
        population_vec=pop_vec,
        policy_mutation=policy_mutation,
        rng=k_call,
    )
    return variables["params"]


def _build_env_with_reward_terms() -> BioMAREnv:
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=3, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=True,
            death=True,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(
            terms={
                "energy": RewardsTermCfg(weight=0.1, types=["A"], scope="individual"),
                "proliferation": RewardsTermCfg(weight=1.0, target={"A": 2.0}, scope="global"),
            }
        ),
    )
    return BioMAREnv(exp_cfg)


def test_tracer_rollout_collects_requested_tensors(tmp_path):
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    env = BioMAREnv(exp_cfg)

    type_name = env.types[0]
    policy = _build_policy(env, type_name)

    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)
    obs = env._observe_pack(state)[type_name]
    tf = state.pops[type_name].biochem.tf
    rec = state.pops[type_name].biochem.rec
    pop_vec = env.population_pack(state)

    params = _init_policy_params(env, type_name, policy, key, obs, tf, rec, pop_vec)

    adapter = GenericPolicyAdapter(policy)
    trace_spec = TraceSpec(
        tensors=[
            "obs",
            "tf_pre",
            "tf_post",
            "rec_conc",
            "rec_act",
            "n1_mu",
            "n1_ls",
            "n4_mu",
            "n4_ls",
            "n5_mu",
            "n5_ls",
            "value",
            "value_latent",
            "packed_action",
            "logp",
            "entropy",
            "reward",
            "done",
            "type_id",
            "agent_id",
            "life_id",
            "clone_id",
            "parent_id",
            "population_pack",
        ]
    )

    tracer = Tracer({type_name: adapter}, trace_spec)
    run_dir = tmp_path / "run"
    dataset = tracer.rollout(
        env,
        params={type_name: params},
        rng=jax.random.PRNGKey(42),
        episodes=1,
        max_steps=2,
        run_dir=run_dir,
    )

    assert dataset.episodes
    assert dataset.meta["time"]["step_duration"] == float(env.step_duration)
    assert dataset.meta["time"]["step_unit"] == str(env.step_unit)
    assert dataset.meta["biophysics"]["time"]["elapsed_time_unit"] == str(env.step_unit)
    episode = dataset.episodes[0]
    tensors = episode.tensors
    required_keys = {f"{type_name}/obs", f"{type_name}/tf_post", f"{type_name}/packed_action"}
    assert required_keys.issubset(tensors.keys())
    assert episode.meta["time"]["step_duration"] == float(env.step_duration)
    assert episode.meta["biophysics"]["time"]["elapsed_time_unit"] == str(env.step_unit)

    obs_arr = tensors[f"{type_name}/obs"]
    assert obs_arr.ndim == 3
    assert obs_arr.shape[0] == episode.meta["step_count"]
    assert np.all(np.isfinite(obs_arr))

    n1_mu = tensors[f"{type_name}/n1_mu"]
    assert n1_mu.shape[:2] == obs_arr.shape[:2]

    reward = tensors[f"{type_name}/reward"]
    done = tensors[f"{type_name}/done"]
    assert reward.shape[:2] == obs_arr.shape[:2]
    assert done.dtype == bool or done.dtype == np.bool_
    life_id = tensors[f"{type_name}/life_id"]
    clone_id = tensors[f"{type_name}/clone_id"]
    parent_id = tensors[f"{type_name}/parent_id"]
    assert life_id.shape[:2] == obs_arr.shape[:2]
    assert clone_id.shape[:2] == obs_arr.shape[:2]
    assert parent_id.shape[:2] == obs_arr.shape[:2]
    assert np.issubdtype(life_id.dtype, np.integer)
    assert np.issubdtype(clone_id.dtype, np.integer)
    assert np.issubdtype(parent_id.dtype, np.integer)


def test_tracer_rollout_supports_multi_episode_policy_mutation_capture(tmp_path):
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    env = BioMAREnv(exp_cfg)

    type_name = env.types[0]
    policy = _build_policy(env, type_name)

    key = jax.random.PRNGKey(7)
    _, state = env.reset(key)
    obs = env._observe_pack(state)[type_name]
    tf = state.pops[type_name].biochem.tf
    rec = state.pops[type_name].biochem.rec
    pop_vec = env.population_pack(state)
    params = _init_policy_params(env, type_name, policy, key, obs, tf, rec, pop_vec)

    tracer = Tracer(
        {type_name: GenericPolicyAdapter(policy)},
        TraceSpec(
            tensors=[
                "obs",
                "done",
                "policy_mutation_active",
                "policy_mutation_seed",
                "policy_mutation_scale",
            ]
        ),
    )
    run_dir = tmp_path / "multi_episode_policy_mutation"
    dataset = tracer.rollout(
        env,
        params={type_name: params},
        rng=jax.random.PRNGKey(99),
        episodes=2,
        max_steps=2,
        run_dir=run_dir,
    )

    assert len(dataset.episodes) == 2
    for episode in dataset.episodes:
        tensors = episode.tensors
        active = tensors[f"{type_name}/policy_mutation_active"]
        seed = tensors[f"{type_name}/policy_mutation_seed"]
        scale = tensors[f"{type_name}/policy_mutation_scale"]
        done = tensors[f"{type_name}/done"]

        assert active.shape[:2] == done.shape[:2]
        assert seed.shape[:2] == done.shape[:2]
        assert scale.shape[:2] == done.shape[:2]
        assert active.dtype == bool or active.dtype == np.bool_
        assert np.issubdtype(seed.dtype, np.integer)
        assert np.all(np.isfinite(scale))

    trace_files = sorted((run_dir / "traces").glob("episode_*.npz"))
    assert trace_files, "Expected NPZ files in traces directory"
    dataset_meta_path = run_dir / "traces" / "dataset_meta.json"
    assert dataset_meta_path.exists()
    dataset_meta = json.loads(dataset_meta_path.read_text())
    assert dataset_meta["time"]["step_duration"] == float(env.step_duration)
    assert dataset_meta["biophysics"]["time"]["elapsed_time_unit"] == str(env.step_unit)


def test_tracer_logs_reward_term_breakdown(tmp_path):
    env = _build_env_with_reward_terms()
    type_name = env.types[0]
    policy = _build_policy(env, type_name)

    key = jax.random.PRNGKey(5)
    _, state = env.reset(key)
    obs = env._observe_pack(state)[type_name]
    tf = state.pops[type_name].biochem.tf
    rec = state.pops[type_name].biochem.rec
    pop_vec = env.population_pack(state)

    params = _init_policy_params(env, type_name, policy, key, obs, tf, rec, pop_vec)

    tracer = Tracer({type_name: GenericPolicyAdapter(policy)}, TraceSpec(tensors=["reward", "done"]))
    dataset = tracer.rollout(
        env,
        params={type_name: params},
        rng=jax.random.PRNGKey(99),
        episodes=1,
        max_steps=3,
        run_dir=tmp_path / "run_reward_terms",
    )

    episode = dataset.episodes[0]
    assert f"{type_name}/reward_term/energy" in episode.tensors
    assert "global_reward" in episode.tensors
    assert "global_reward_term/proliferation" in episode.tensors

    reward_term = np.asarray(episode.tensors[f"{type_name}/reward_term/energy"])
    global_reward = np.asarray(episode.tensors["global_reward"])
    global_reward_term = np.asarray(episode.tensors["global_reward_term/proliferation"])
    horizon = int(episode.meta["max_steps"])

    assert reward_term.ndim == 2
    assert reward_term.shape[0] == horizon
    assert reward_term.shape[1] == env.type_static[type_name].N
    assert global_reward.ndim == 1
    assert global_reward.shape[0] == horizon
    assert global_reward_term.ndim == 1
    assert global_reward_term.shape == global_reward.shape
    assert np.all(np.isfinite(reward_term))
    assert np.all(np.isfinite(global_reward))
    assert np.all(np.isfinite(global_reward_term))


def test_tracer_handles_mutation_modes(tmp_path):
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    type_name = next(iter(exp_cfg.types))
    type_cfg = exp_cfg.types[type_name]
    # Remove stochastic death/proliferation so episode length is deterministic.
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    rec_mut = type_cfg.perturbations.mutations.receptors
    assert rec_mut is not None
    rec_mut.per_agent_prob = 1.0
    rec_mut.per_step_prob = 1.0
    rec_mut.mode = "knockout"

    env = BioMAREnv(exp_cfg)
    policy = _build_policy(env, type_name)

    key = jax.random.PRNGKey(7)
    _, state = env.reset(key)
    obs = env._observe_pack(state)[type_name]
    tf = state.pops[type_name].biochem.tf
    rec = state.pops[type_name].biochem.rec
    pop_vec = env.population_pack(state)

    params = _init_policy_params(env, type_name, policy, key, obs, tf, rec, pop_vec)

    adapter = GenericPolicyAdapter(policy)
    trace_spec = TraceSpec(
        tensors=[
            "rec_conc",
            "tf_post",
            "packed_action",
            "reward",
            "done",
        ]
    )

    tracer = Tracer({type_name: adapter}, trace_spec)
    run_dir = tmp_path / "run_knockout"
    dataset = tracer.rollout(
        env,
        params={type_name: params},
        rng=jax.random.PRNGKey(123),
        episodes=1,
        max_steps=2,
        run_dir=run_dir,
    )

    assert dataset.episodes
    episode = dataset.episodes[0]
    rec_conc = episode.tensors[f"{type_name}/rec_conc"]
    assert rec_conc.shape[0] >= 2
    # Initial receptors sampled above zero, so first step should retain positive entries.
    assert np.any(rec_conc[0] > 0.0)
    # Knockout mode pins mutated receptor channels to zero after the first step.
    assert np.allclose(rec_conc[1], 0.0, atol=1e-6)


def test_tracer_mutated_flag_includes_observation_mutations(tmp_path):
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    type_name = next(iter(exp_cfg.types))
    type_cfg = exp_cfg.types[type_name]
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.observables.features = ["population:count"]
    type_cfg.perturbations.mutations.observations = ObservationMutationCfg(
        feature_scales={"population:count": 0.6},
        per_agent_prob=1.0,
        per_step_prob=1.0,
        timing="during",
    )

    env = BioMAREnv(exp_cfg)
    policy = _build_policy(env, type_name)

    key = jax.random.PRNGKey(17)
    _, state = env.reset(key)
    obs = env._observe_pack(state)[type_name]
    tf = state.pops[type_name].biochem.tf
    rec = state.pops[type_name].biochem.rec
    pop_vec = env.population_pack(state)

    params = _init_policy_params(env, type_name, policy, key, obs, tf, rec, pop_vec)

    tracer = Tracer({type_name: GenericPolicyAdapter(policy)}, TraceSpec(tensors=["obs", "done"]))
    dataset = tracer.rollout(
        env,
        params={type_name: params},
        rng=jax.random.PRNGKey(123),
        episodes=1,
        max_steps=2,
        run_dir=tmp_path / "run_obs_mutated",
    )

    episode = dataset.episodes[0]
    mutated = episode.tensors[f"{type_name}/mutated"]
    assert mutated.shape[0] >= 2
    assert not np.any(mutated[0])
    assert np.any(mutated[1])


def test_tracer_mutated_flag_includes_scale_observation_mutations(tmp_path):
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    type_name = next(iter(exp_cfg.types))
    type_cfg = exp_cfg.types[type_name]
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.observables.features = ["population:count"]
    type_cfg.perturbations.mutations.observations = ObservationMutationCfg(
        mode="scale",
        feature_scales={"population:count": 0.0},
        per_agent_prob=1.0,
        per_step_prob=1.0,
        timing="during",
    )

    env = BioMAREnv(exp_cfg)
    policy = _build_policy(env, type_name)

    key = jax.random.PRNGKey(23)
    _, state = env.reset(key)
    obs = env._observe_pack(state)[type_name]
    tf = state.pops[type_name].biochem.tf
    rec = state.pops[type_name].biochem.rec
    pop_vec = env.population_pack(state)

    params = _init_policy_params(env, type_name, policy, key, obs, tf, rec, pop_vec)

    tracer = Tracer({type_name: GenericPolicyAdapter(policy)}, TraceSpec(tensors=["obs", "done"]))
    dataset = tracer.rollout(
        env,
        params={type_name: params},
        rng=jax.random.PRNGKey(456),
        episodes=1,
        max_steps=2,
        run_dir=tmp_path / "run_obs_mutated_scale",
    )

    episode = dataset.episodes[0]
    mutated = episode.tensors[f"{type_name}/mutated"]
    assert mutated.shape[0] >= 2
    assert not np.any(mutated[0])
    assert np.any(mutated[1])


def test_tracer_logs_lifecycle_mutation_state(tmp_path):
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    type_name = next(iter(exp_cfg.types))
    type_cfg = exp_cfg.types[type_name]
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    mutations = type_cfg.perturbations.mutations
    if mutations is None:
        mutations = TypeMutationsCfg()
        type_cfg.perturbations.mutations = mutations
    mutations.lifecycle = LifecycleMutationCfg(
        per_agent_prob=1.0,
        per_step_prob=1.0,
        timing="during",
        p_birth=1.0,
    )

    env = BioMAREnv(exp_cfg)
    policy = _build_policy(env, type_name)

    key = jax.random.PRNGKey(31)
    _, state = env.reset(key)
    obs = env._observe_pack(state)[type_name]
    tf = state.pops[type_name].biochem.tf
    rec = state.pops[type_name].biochem.rec
    pop_vec = env.population_pack(state)

    params = _init_policy_params(env, type_name, policy, key, obs, tf, rec, pop_vec)

    tracer = Tracer(
        {type_name: GenericPolicyAdapter(policy)},
        TraceSpec(
            tensors=[
                "alive",
                "lifecycle_mutation_active",
                "lifecycle_mutation_mask",
                "lifecycle_mutation_value",
            ]
        ),
    )
    dataset = tracer.rollout(
        env,
        params={type_name: params},
        rng=jax.random.PRNGKey(789),
        episodes=1,
        max_steps=2,
        run_dir=tmp_path / "run_lifecycle_mutated",
    )

    episode = dataset.episodes[0]
    alive = np.asarray(episode.tensors[f"{type_name}/alive"], dtype=bool)
    active = episode.tensors[f"{type_name}/lifecycle_mutation_active"]
    mask = episode.tensors[f"{type_name}/lifecycle_mutation_mask"]
    value = episode.tensors[f"{type_name}/lifecycle_mutation_value"]

    assert active.shape == alive.shape
    assert mask.shape == alive.shape + (2,)
    assert value.shape == alive.shape + (2,)
    assert active.dtype == bool or active.dtype == np.bool_
    assert mask.dtype == bool or mask.dtype == np.bool_
    assert not np.any(active[0])
    assert np.any(active[1])
    np.testing.assert_array_equal(active, np.any(mask, axis=-1))
    np.testing.assert_array_equal(mask[..., 0], active)
    np.testing.assert_allclose(value[..., 0][active], 1.0, atol=1e-6)


def test_tracer_reset_zero_flag_controls_termination(tmp_path):
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    type_name = next(iter(exp_cfg.types))
    type_cfg = exp_cfg.types[type_name]
    type_cfg.min_initial = 0
    type_cfg.max_initial = 0
    type_cfg.perturbations.spontaneous_births = None
    type_cfg.perturbations.transient_population_pulse = None

    env = BioMAREnv(exp_cfg)
    policy = _build_policy(env, type_name)

    key = jax.random.PRNGKey(11)
    _, state = env.reset(key)
    obs = env._observe_pack(state)[type_name]
    tf = state.pops[type_name].biochem.tf
    rec = state.pops[type_name].biochem.rec
    pop_vec = env.population_pack(state)

    params = _init_policy_params(env, type_name, policy, key, obs, tf, rec, pop_vec)

    adapter = GenericPolicyAdapter(policy)
    trace_spec = TraceSpec(tensors=["alive", "done"])
    tracer = Tracer({type_name: adapter}, trace_spec)
    max_steps = 4

    dataset_reset = tracer.rollout(
        env,
        params={type_name: params},
        rng=jax.random.PRNGKey(1234),
        episodes=1,
        max_steps=max_steps,
        run_dir=tmp_path / "reset_zero_true",
        reset_zero=True,
    )
    episode_reset = dataset_reset.episodes[0]
    assert episode_reset.meta["step_count"] == 1

    dataset_continue = tracer.rollout(
        env,
        params={type_name: params},
        rng=jax.random.PRNGKey(5678),
        episodes=1,
        max_steps=max_steps,
        run_dir=tmp_path / "reset_zero_false",
        reset_zero=False,
    )
    episode_continue = dataset_continue.episodes[0]
    assert episode_continue.meta["step_count"] == max_steps


def test_tracer_reset_zero_does_not_terminate_revivable_env(tmp_path):
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    type_name = next(iter(exp_cfg.types))
    type_cfg = exp_cfg.types[type_name]
    type_cfg.min_initial = 0
    type_cfg.max_initial = 0
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = None
    type_cfg.perturbations.transient_population_pulse = TransientPopulationPulseCfg(
        enabled=True,
        delta=IntRangeCfg(min=1, max=1),
        interval_steps=IntRangeCfg(min=1, max=1),
        clamp_after=AliveClampCfg(min_alive=1, max_alive=int(type_cfg.max_agents)),
    )

    env = BioMAREnv(exp_cfg)
    policy = _build_policy(env, type_name)

    key = jax.random.PRNGKey(29)
    _, state = env.reset(key)
    obs = env._observe_pack(state)[type_name]
    tf = state.pops[type_name].biochem.tf
    rec = state.pops[type_name].biochem.rec
    pop_vec = env.population_pack(state)

    params = _init_policy_params(env, type_name, policy, key, obs, tf, rec, pop_vec)

    tracer = Tracer({type_name: GenericPolicyAdapter(policy)}, TraceSpec(tensors=["alive", "done"]))
    max_steps = 4
    dataset = tracer.rollout(
        env,
        params={type_name: params},
        rng=jax.random.PRNGKey(314),
        episodes=1,
        max_steps=max_steps,
        run_dir=tmp_path / "reset_zero_revivable",
        reset_zero=True,
    )

    episode = dataset.episodes[0]
    assert episode.meta["step_count"] == max_steps
    alive = np.asarray(episode.tensors[f"{type_name}/alive"], dtype=bool)
    assert alive.shape[0] == max_steps
    assert not np.any(alive[0])
    assert np.any(alive[2:])
