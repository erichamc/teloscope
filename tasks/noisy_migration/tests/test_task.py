# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Executable task-contract checks, including the actual learned action heads."""
import copy
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import pytest
import yaml

from biomarl.config.experiments import load_experiment
from biomarl.config.runner_validation import compose_and_validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.workspace import validate_dev_task_capsule
from teloscope_noisy_migration.diagnostics import actions, rollout

ROOT = Path(__file__).resolve().parents[1]
SLUG = ROOT.name
CONFIG = ROOT / f"configs/{SLUG}_basic_environment.yaml"


@pytest.fixture(scope="module")
def runtime():
    loaded = load_experiment(CONFIG)
    runner = compose_and_validate_runner_config(config_dir=ROOT / "configs", config_name="noisy_migration_runner")
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    return loaded, runner, env


def test_manifest_source_package_and_runner(runtime):
    loaded, runner, _ = runtime
    assert validate_dev_task_capsule(ROOT)["status"] == "valid"
    source = yaml.safe_load(CONFIG.read_text())
    packaged = ROOT / f"src/teloscope_{SLUG}/conf/experiment/teloscope/{SLUG}.yaml"
    assert source == yaml.safe_load(packaged.read_text())
    # Exercise discovery through Hydra, not just reading the packaged file.
    from hydra import compose, initialize_config_module
    with initialize_config_module(version_base=None, config_module="biomarl.conf"):
        cfg = compose(config_name="runner", overrides=[f"experiment=teloscope/{SLUG}"])
    assert OmegaConf.to_container(cfg.experiment, resolve=True) == source
    assert runner.training.wG == 1
    assert runner.training.horizon == 256 and runner.run.steps == 1024
    assert runner.training.gamma == runner.training.global_return_gamma == .99
    assert runner.compute.num_envs == 64 and runner.training.minibatch_size == 8192
    assert not loaded.config.biophysics.constraints
    assert not loaded.config.biophysics.surface_mechanics.enabled
    assert set(loaded.config.rewards.terms) == {"global_proximity"}


def test_h200_launch_override_composition():
    # Schema defaults do not make omitted keys overridable in Hydra struct mode.
    run = compose_and_validate_runner_config(
        config_dir=ROOT / "configs", config_name="noisy_migration_runner",
        overrides=['hydra.searchpath=[pkg://biomarl.conf]',
                   'hydra/launcher=submitit_biomarl', 'compute.device="gpu"',
                   'compute.num_envs=64', 'hydra.launcher.timeout_min=240',
                   'hydra.launcher.additional_parameters.gres=gpu:nvidia_h200:1',
                   'hydra.launcher.gpus_per_node=null'])
    assert run.compute.device == "gpu"


def test_local_authority(runtime):
    loaded, _, env = runtime
    a = loaded.config.types["A"]
    dims = env.type_static["A"].action_dims
    assert dims["vel"] == 2 and dims["field_endocytosis"] == 4
    assert sum(dims.values()) == 19
    assert dims["p_birth"] == dims["p_die"] == dims["p_differentiate"] == 0
    assert a.actions.secreted_prod_channels == ["secB", "secC", "secD"]
    assert a.actions.surface_prod_channels == ["surfA", "surfB"]
    assert not a.static_actions.secreted_prod and not a.static_actions.field_endocytosis
    assert a.static_actions.random_move_scale == 0
    assert all(x.startswith(("field:", "grad:", "contact:", "contactdir:")) for x in a.observables.features)
    for t in loaded.config.types.values():
        assert not t.actions.proliferation.enabled and not t.actions.death.enabled
        assert t.perturbations.death_prob == t.perturbations.proliferation_prob == 0
    e = loaded.config.types["emitter"]
    assert not e.trainable and e.physics.stationary and not e.actions.velocity


def test_seeded_disc_and_source_geometry(runtime):
    _, _, env = runtime
    reset = jax.jit(env.reset)
    sources, radii = [], []
    for seed in range(16):
        _, state = reset(jax.random.PRNGKey(seed))
        assert int(state.pops["A"].alive.sum()) == 32
        assert int(state.pops["emitter"].alive.sum()) == 1
        r = np.linalg.norm(np.asarray(state.pops["A"].pos) - 5, axis=-1)
        assert np.all(r <= 1.75 + 1e-5)
        radii.extend(r)
        source = np.asarray(state.pops["emitter"].pos[0]) - 5
        assert 3.5 - 1e-5 <= np.linalg.norm(source) <= 4 + 1e-5
        sources.append(source)
    # A disc is area-uniform, not radius-uniform, and source direction varies.
    assert np.mean(np.square(radii)) == pytest.approx(1.75 ** 2 / 2, rel=.15)
    assert len(set(map(tuple, np.sign(sources)))) == 4
    one = reset(jax.random.PRNGKey(9))[1]
    two = reset(jax.random.PRNGKey(9))[1]
    np.testing.assert_array_equal(one.pops['A'].pos, two.pops['A'].pos)
    np.testing.assert_array_equal(one.field_spatial_noise_factor, two.field_spatial_noise_factor)


def test_jitted_movement_biochemistry_and_uptake(runtime):
    _, _, env = runtime
    _, state = env.reset(jax.random.PRNGKey(109))
    step = jax.jit(env.step_core)
    static = step(state, actions(env, state))
    active = step(state, actions(env, state, "oracle", signaling=1.))
    assert not np.allclose(active.pops["A"].pos, static.pops["A"].pos)
    assert float(active.pops["A"].biochem.surf.sum()) > 0
    assert float(active.fields[1:].sum()) > float(static.fields[1:].sum())
    assert float(static.fields[0].sum()) > 0
    # A positive ambient substrate gives uptake an observable actual effect.
    substrate = state.replace(fields=jnp.ones_like(state.fields))
    no_uptake = step(substrate, actions(env, substrate))
    uptake = step(substrate, actions(env, substrate, uptake=1.))
    assert float(uptake.endocytosis_rates["A"].sum()) > 0
    assert float(uptake.fields.sum()) < float(no_uptake.fields.sum())
    for t in env.types:
        np.testing.assert_array_equal(active.pops[t].alive, state.pops[t].alive)
    np.testing.assert_array_equal(active.pops['emitter'].pos, state.pops['emitter'].pos)


def test_strong_noise_in_space_and_time(runtime):
    loaded, _, env = runtime
    _, state = env.reset(jax.random.PRNGKey(0))
    factor = np.asarray(state.field_spatial_noise_factor)
    assert factor[0].std() > .5
    np.testing.assert_allclose(factor[0].mean(), 1., atol=1e-5)
    np.testing.assert_array_equal(factor[1:], 1.)
    clean_cfg = copy.deepcopy(loaded.config)
    clean_cfg.world.fields['secA'].environment_noise.scale = 0
    clean_cfg.world.fields['secA'].spatial_noise.scale = 0
    clean_env = BioMAREnv(clean_cfg)
    # Same input state and dynamics: only the final per-step noise differs.
    state = state.replace(fields=jnp.ones_like(state.fields), field_spatial_noise_factor=jnp.ones_like(state.fields))
    step = jax.jit(env.step_core)
    clean_step = jax.jit(clean_env.step_core)
    zero = actions(env, state)
    first = step(state, zero)
    second = step(state.replace(rng_key=jax.random.PRNGKey(18)), zero)
    clean = clean_step(state, zero)
    ratio = np.asarray(first.fields[0] / clean.fields[0])
    assert .9 < ratio.mean() < 1.1 and ratio.std() > .6
    assert .1 < np.mean(ratio == 0) < .22
    assert not np.allclose(first.fields[0], second.fields[0])
    np.testing.assert_allclose(first.fields[1:], clean.fields[1:], atol=1e-6)


def test_full_horizon_and_population_reward(runtime):
    _, _, env = runtime
    _, initial = env.reset(jax.random.PRNGKey(2))
    final, history = jax.jit(lambda s: rollout(env, s, mode='oracle'))(initial)
    for value in history.values():
        assert np.isfinite(np.asarray(value)).all()
    np.testing.assert_array_equal(history['alive_A'], 32)
    np.testing.assert_array_equal(history['alive_emitter'], 1)
    np.testing.assert_array_equal(initial.pops['emitter'].pos, final.pops['emitter'].pos)
    assert float(history['arrival_fraction_r2'][-1]) == 1
    assert float(history['global_reward'][-1]) > float(history['global_reward'][0])
    # Actual reward matches exp(-distance/radius), not a Gaussian or centroid score.
    distances = np.linalg.norm(np.asarray(final.pops['A'].pos - final.pops['emitter'].pos[0]), axis=-1)
    assert float(history['global_reward'][-1]) == pytest.approx(float(np.exp(-distances/2).mean()), abs=1e-5)


def test_one_optimizer_update(runtime):
    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.train.mappo import build_runner, generic_policy_params_for_training, configure_generic_policy_for_mappo
    loaded, run, env = runtime
    policy = OmegaConf.to_container(run.cfg['policy'], resolve=True)
    base = build_policy_ctor(kind=policy['kind'], params=generic_policy_params_for_training(run.training, policy['params']))
    def ctor(e, name):
        return configure_generic_policy_for_mappo(base(e, name), run.training)
    cfg = replace(run.training, num_envs=1, minibatch_size=256*32, epochs=1,
                  policy_ctor=ctor, donate_env_state=False, donate_trainstate=False)
    runner = build_runner(env, loaded.config, steps=1, config=cfg, rng_key=jax.random.PRNGKey(109))
    updated, metrics, _ = runner.run_steps(runner.initial_state, 1)
    jax.block_until_ready(updated)
    for value in jax.tree_util.tree_leaves((metrics, updated[0]['A'].params)):
        assert np.isfinite(np.asarray(value)).all()
    assert any(not np.array_equal(np.asarray(a), np.asarray(b)) for a,b in zip(
        jax.tree_util.tree_leaves(runner.initial_state[0]['A'].params),
        jax.tree_util.tree_leaves(updated[0]['A'].params)))
