# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from biomarl.config.experiments import load_experiment
from biomarl.config.runner_validation import compose_and_validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import available_reward_providers
from biomarl.workspace import load_task_manifest, plan_execution_bundle
from teloscope_scale_dependent_gradient.rewards import PROVIDER

ROOT = Path(__file__).resolve().parents[1]
SLUG = ROOT.name
SOURCE = ROOT / f'configs/{SLUG}_basic_environment.yaml'


@pytest.fixture(scope='module')
def runtime():
    loaded = load_experiment(SOURCE)
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    return loaded, env, jax.jit(env.reset), jax.jit(env.step_core)


def zero(env):
    return {name: jnp.zeros((static.N, sum(static.action_dims.values())))
            for name, static in env.type_static.items()}


def test_manifest_discovery_package_runner_and_authority(runtime):
    loaded, env, _, _ = runtime
    assert PROVIDER in available_reward_providers()
    packaged = ROOT / f'src/teloscope_{SLUG}/conf/experiment/teloscope/{SLUG}.yaml'
    assert asdict(loaded.config) == asdict(load_experiment(packaged).config)
    assert load_task_manifest(ROOT / 'task.yaml').task_id == 'teloscope.' + SLUG
    inventory = {x['path'] for x in plan_execution_bundle(task_root=ROOT)['inventory']}
    assert {'configs/scale_dependent_gradient_runner.yaml', 'task_spec.md', 'analysis/analyze_scale_dependent_gradient_environment.py'} <= inventory
    run = compose_and_validate_runner_config(config_dir=ROOT / 'configs', config_name='scale_dependent_gradient_runner')
    assert asdict(run.experiment) == asdict(loaded.config)
    assert run.training.horizon == 256 and run.training.num_envs == 64
    assert run.training.gamma == run.training.global_return_gamma == .9
    assert run.training.wG == 1. and run.training.global_credit_mode == 'agent_life_gae'
    assert env._configured_initial_symmetry_axes() == (0,)
    assert not loaded.config.biophysics.constraints
    assert loaded.config.types['A'].perturbations.proliferation_prob == .25
    for name in ('S', 'A'):
        static = env.type_static[name]
        assert sum(static.action_dims.values()) == 16
        assert static.action_dims['p_birth'] == static.action_dims['p_die'] == static.action_dims['vel'] == 0
        assert static.action_dims['field_endocytosis'] == 0
        assert loaded.config.types[name].biochem.tf_dim == 2


def test_reset_founder_counts_stromal_contact_and_symmetry(runtime):
    _, env, reset, _ = runtime
    counts = set()
    for seed in range(64):
        _, state = reset(jax.random.PRNGKey(seed))
        s = np.asarray(state.pops['S'].pos)
        a = np.asarray(state.pops['A'].pos)[np.asarray(state.pops['A'].alive, bool)]
        counts.add(len(a))
        np.testing.assert_allclose(s[:, 1], .5)
        np.testing.assert_allclose(np.sort(s[:, 0]), np.arange(10) + .5)
        np.testing.assert_allclose(a[:, 1], 1.35)
        assert np.all(np.min(np.linalg.norm(a[:, None] - s[None], axis=-1), axis=1) <= 1.)
    assert counts == set(range(5, 11))


def test_spontaneous_growth_refractory_capacity_and_stationary_s(runtime):
    _, env, reset, step = runtime
    _, state = reset(jax.random.PRNGKey(104))
    initial = state
    controls = zero(env)
    count = int(state.pops['A'].alive_count)
    # Founder clocks are randomized by the framework. Explicitly synchronize
    # them here to isolate the refractory gate from initial age heterogeneity.
    state = state.replace(pops={**state.pops, 'A': state.pops['A'].replace(
        division_elapsed=jnp.zeros_like(state.pops['A'].division_elapsed))})
    for _ in range(10):
        state = step(state, controls)
        assert int(state.pops['A'].alive_count) == count
    counts = []
    for _ in range(246):
        state = step(state, controls)
        counts.append(int(state.pops['A'].alive_count))
    assert counts[-1] == 90 and all(x <= y for x, y in zip(counts, counts[1:]))
    np.testing.assert_array_equal(state.pops['S'].pos, initial.pops['S'].pos)
    assert int(state.pops['S'].alive_count) == 10
    assert float(jnp.max(jnp.where(state.pops['A'].alive, state.pops['A'].pos[:, 1], 0))) > 1.35
    assert np.all(np.isfinite(np.asarray(state.fields)))
    assert np.isfinite(float(env._compute_global_reward(state)))


@pytest.mark.parametrize('name', ['S', 'A'])
def test_both_types_can_produce_and_release_fields(runtime, name):
    _, env, reset, step = runtime
    _, state = reset(jax.random.PRNGKey(104))
    actions = zero(env)
    # Standard order: 2 surface prod, 2 decay, 4 sec prod, 4 decay, 4 release.
    actions[name] = actions[name].at[:, 4:8].set(1.).at[:, 12:16].set(1.)
    for _ in range(3): state = step(state, actions)
    assert np.all(np.asarray(state.fields).sum(axis=(1, 2)) > 0)
    assert np.isfinite(float(env._compute_global_reward(state)))


@pytest.mark.parametrize('change', ['field', 'negative_width', 'equal_endpoints', 'mobile_source', 'source_birth', 'samples'])
def test_invalid_reward_contract_is_rejected(tmp_path, change):
    config = yaml.safe_load(SOURCE.read_text())
    p = config['rewards']['terms']['scaled_gradient']['params']
    if change == 'field': p['field_name'] = 'missing'
    elif change == 'negative_width': p['error_width'] = -1
    elif change == 'equal_endpoints': p['source_concentration'] = 0
    elif change == 'mobile_source': config['types']['S']['physics']['stationary'] = False
    elif change == 'source_birth': config['types']['S']['perturbations']['proliferation_prob'] = .1
    elif change == 'samples': p['longitudinal_samples'] = 1
    path = tmp_path / 'bad.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError): load_experiment(path)


def test_one_bounded_mappo_update_is_finite(runtime):
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.train.mappo import build_runner
    loaded, env, _, _ = runtime
    run = compose_and_validate_runner_config(config_dir=ROOT / 'configs', config_name='scale_dependent_gradient_runner')
    def ctor(environment, name):
        ts = environment.type_static[name]
        return GenericPolicy(dims=dict(ts.action_dims), tf_dim=ts.tf_dim,
            rec_dim=ts.R, move_dim=0, spatial_dim=ts.D, vmax=0.,
            tf_update_alpha=0., rate_cap=1., policy_hidden=(32, 32), value_hidden=(128, 128))
    # Keep full task geometry and policy; bound rollout/batch/epochs for local CPU validation.
    cfg = replace(run.training, horizon=16, num_envs=2, minibatch_size=32,
                  epochs=1, policy_ctor=ctor, donate_env_state=False, donate_trainstate=False)
    runner = build_runner(env, loaded.config, steps=1, config=cfg, rng_key=jax.random.PRNGKey(104))
    updated, metrics, _ = runner.run_steps(runner.initial_state, 1)
    for leaf in jax.tree_util.tree_leaves(metrics):
        assert np.all(np.isfinite(np.asarray(leaf)))
    changed = False
    for name in ('S', 'A'):
        for before, after in zip(jax.tree_util.tree_leaves(runner.initial_state[0][name].params),
                                 jax.tree_util.tree_leaves(updated[0][name].params)):
            assert np.all(np.isfinite(np.asarray(after)))
            changed |= not np.array_equal(np.asarray(before), np.asarray(after))
    assert changed
