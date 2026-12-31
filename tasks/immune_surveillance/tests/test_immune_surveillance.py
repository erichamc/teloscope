# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from biomarl.config.experiments import load_experiment
from biomarl.config.runner_validation import validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.compose import compose_global_reward
from biomarl.workspace import load_task_manifest, validate_dev_task_capsule

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'configs/immune_surveillance_basic_environment.yaml'
PACKAGED = ROOT/'src/teloscope_immune_surveillance/conf/experiment/teloscope/immune_surveillance.yaml'
RUNNER = ROOT/'configs/immune_surveillance_runner.yaml'


def test_capsule_runner_and_packaged_choice():
    cfg = load_experiment(SOURCE).config
    assert asdict(cfg) == asdict(load_experiment(PACKAGED).config)
    assert load_task_manifest(ROOT/'task.yaml').task_id == 'teloscope.immune_surveillance'
    assert validate_dev_task_capsule(ROOT)['status'] == 'valid'
    assert all((ROOT/path).is_file() for path in OmegaConf.load(ROOT/'task.yaml').execution.inputs)
    runner = validate_runner_config(OmegaConf.load(RUNNER), base_dir=ROOT)
    assert runner.policy.params['policy_hidden'] == [64, 64]
    assert runner.policy.params['value_hidden'] == [128, 128]
    assert runner.training.gamma == runner.training.global_return_gamma == .99
    assert runner.training.global_credit_mode == 'agent_life_gae'
    assert runner.training.agent_global_critic_input_profile == 'compact_state'
    assert runner.training.use_two_stream_rewards and runner.training.wG == 1
    assert runner.training.horizon == 256 and runner.training.num_envs == 64
    assert runner.run.steps == 1024
    with initialize_config_module(version_base=None, config_module='biomarl.conf'):
        composed = compose(config_name='runner', overrides=['experiment=teloscope/immune_surveillance'])
    assert OmegaConf.to_container(composed.experiment, resolve=True) == OmegaConf.to_container(OmegaConf.load(SOURCE), resolve=True)


@pytest.fixture(scope='module')
def runtime():
    env = BioMAREnv(load_experiment(SOURCE).config,
                    policy_params=OmegaConf.to_container(OmegaConf.load(RUNNER).policy.params))
    reset = jax.jit(lambda key: env.reset(key)[1])
    state = reset(jax.random.PRNGKey(0))
    zero = {name: jnp.zeros((static.N, sum(static.action_dims.values())), jnp.float32)
            for name, static in env.type_static.items()}
    return env, reset, state, zero


def population_state(env, state, counts):
    """Construct fixtures through native removal/spawn, retaining slot bookkeeping."""
    pops, freelist = dict(state.pops), dict(state.freelist)
    life, clone = state.next_life_id, state.next_clone_id
    for i, (name, count) in enumerate(counts.items()):
        pop, free, _ = env._remove_population_slots(pops[name], freelist[name], pops[name].alive)
        pop, free, _, life, clone = env._realize_spawns(
            pop, free, jnp.asarray(count, jnp.int32), jax.random.PRNGKey(100+i),
            env.type_static[name], state.tf_type_init[name], life, clone)
        pops[name], freelist[name] = pop, free
    return env.rebuild_step_cache(state.replace(pops=pops, freelist=freelist,
        next_life_id=life, next_clone_id=clone, cache=None))


def test_empty_pathogen_reset_and_policy_authority(runtime):
    env, reset, _, zero = runtime
    for seed in range(5):
        state = reset(jax.random.PRNGKey(seed))
        assert 1 <= int(state.pops['A'].alive_count) <= 48
        assert 10 <= int(state.pops['B'].alive_count) <= 16
        assert int(state.pops['C'].alive_count) == 0
        assert 32 <= int(state.pulse_next_step['C']) <= 48
        for name, pop in state.pops.items():
            assert np.isfinite(np.asarray(env._observe_pack(state)[name])).all()
            assert not np.asarray(pop.mutation.lifecycle_mask).any()
    a, b, c = (env.cfg.types[name] for name in ('A', 'B', 'C'))
    assert asdict(a.susceptibility) == asdict(c.susceptibility)
    assert not c.trainable and c.init_params_path is None
    assert env.type_static['C'].min_division_time == 1
    assert env.type_static['C'].prolif_prob == .1
    assert env.type_static['C'].action_dims['p_birth'] == env.type_static['C'].action_dims['p_die'] == 0
    assert env.type_static['A'].min_division_time == 21
    assert env.type_static['B'].min_division_time == 16
    assert env.type_static['B'].action_dims['vel'] == 2
    for cell in (a, b):
        assert cell.actions.proliferation.enabled and cell.actions.death.enabled
        assert len(cell.observables.features) == 24
        assert all(f.startswith(('contact:', 'contactdir:', 'field:', 'grad:')) for f in cell.observables.features)
        assert 'surfC' not in cell.actions.surface_prod_channels
    prepared = env._prepare_type_step_inputs('C', env.type_static['C'], state.pops['C'],
        {name: jnp.ones_like(actions) for name, actions in zero.items()})
    np.testing.assert_allclose(prepared['surf_prod'], np.tile([0, 1], (256, 1)))
    np.testing.assert_allclose(prepared['surf_decay'], np.tile([0, 1], (256, 1)))
    np.testing.assert_allclose(prepared['p_birth'], 0)
    np.testing.assert_allclose(prepared['p_die'], 0)
    np.testing.assert_allclose(env.world_static.diffusion_internal,
        env.world_static.diffusion/env.world_static.grid_spacing**2)


def test_random_arrivals_into_empty_population_and_repeated_schedule(runtime):
    env, _, state, _ = runtime
    pulse = jax.jit(env._apply_perturbations)
    due = int(state.pulse_next_step['C'])
    state = state.replace(step_idx=jnp.asarray(due, jnp.int32))
    counts, positions = [], []
    for seed in range(40):
        result = pulse(jax.random.PRNGKey(seed), state)
        c = result.pops['C']
        count = int(c.alive_count)
        counts.append(count)
        assert 0 <= count <= 3
        assert 32 <= int(result.pulse_next_step['C']) - due <= 48
        alive = np.asarray(c.alive)
        positions.extend(np.asarray(c.pos)[alive].tolist())
        assert np.all(np.asarray(c.division_elapsed)[alive] == 0)
        assert np.all(np.asarray(c.parent_id)[alive] == -1)
        assert np.all(np.asarray(c.biochem.surf)[alive] == 0)
    assert set(counts) == {0, 1, 2, 3}
    positions = np.asarray(positions)
    assert np.all((positions >= 0) & (positions < 10))
    assert np.all(np.ptp(positions, axis=0) > 8)
    # Use the actual resampled second event, then clear C to model extinction.
    result = population_state(env, result, {'C': 0})
    second_due = int(result.pulse_next_step['C'])
    result = pulse(jax.random.PRNGKey(42), result.replace(step_idx=jnp.asarray(second_due, jnp.int32)))
    assert 0 <= int(result.pops['C'].alive_count) <= 3
    assert 32 <= int(result.pulse_next_step['C']) - second_due <= 48


def test_basal_birth_probability_refractory_and_capacity(runtime):
    env, _, state, _ = runtime
    state = population_state(env, state, {'A': 0, 'B': 0, 'C': 128})
    perturb = jax.jit(env._apply_perturbations)
    # Direct perturbation calls do not advance age; the same newborns cannot divide.
    early = perturb(jax.random.PRNGKey(10), state)
    assert int(early.pops['C'].alive_count) == 128
    c = state.pops['C']
    ready = env.rebuild_step_cache(state.replace(pops={**state.pops, 'C': c.replace(
        division_elapsed=jnp.ones_like(c.division_elapsed))}, cache=None))
    births = [int(perturb(jax.random.PRNGKey(seed), ready).pops['C'].alive_count)-128
              for seed in range(40)]
    # 5,120 independent eligible trials: broad interval about the requested .1.
    assert .08 < np.mean(births)/128 < .12
    born = perturb(jax.random.PRNGKey(10), ready)
    newborn = np.asarray(born.pops['C'].alive) & ~np.asarray(ready.pops['C'].alive)
    assert newborn.any()
    np.testing.assert_allclose(np.asarray(born.pops['C'].division_elapsed)[newborn], 0)
    # Growth and immigration share C's 256 slots, never borrowing A/B capacity.
    full = population_state(env, state, {'C': 256})
    c = full.pops['C']
    full = env.rebuild_step_cache(full.replace(pops={**full.pops, 'C': c.replace(
        division_elapsed=jnp.ones_like(c.division_elapsed))},
        step_idx=full.pulse_next_step['C'], cache=None))
    result = perturb(jax.random.PRNGKey(15), full)
    assert int(result.pops['C'].alive_count) == 256
    assert int(result.freelist['C'].top) == 0


def contact_fixture(env, state, ligand=10.):
    state = population_state(env, state, {'A': 2, 'B': 2, 'C': 2})
    pops = dict(state.pops)
    locations = {'A': [[2., 2.], [2., 2.5]],
                 'B': [[2.1, 2.], [2.1, 2.5]],
                 'C': [[2.15, 2.], [2.15, 2.5]]}
    for name, pop in pops.items():
        slots = np.flatnonzero(np.asarray(pop.alive))
        surf = jnp.zeros_like(pop.biochem.surf)
        if name == 'B':
            idx = env.cfg.types[name].biochem.surface.index('ligK')
            surf = surf.at[slots, idx].set(ligand)
        if name == 'C':
            idx = env.cfg.types[name].biochem.surface.index('surfC')
            surf = surf.at[slots, idx].set(1.)
        pops[name] = pop.replace(pos=pop.pos.at[slots].set(jnp.asarray(locations[name])),
                                biochem=pop.biochem.replace(surf=surf))
    return env.rebuild_step_cache(state.replace(pops=pops, cache=None))


def test_b_force_exclusion_preserves_contacts_and_a_c_killing(runtime):
    env, _, state, zero = runtime
    state = contact_fixture(env, state)
    vel = {name: jnp.ones_like(pop.pos)*(.1 if name == 'B' else 0.) for name, pop in state.pops.items()}
    mechanics = jax.jit(env._apply_mechanics_step)
    result = mechanics(state.pops, vel, state.cache)
    alive_b = np.asarray(state.pops['B'].alive)
    np.testing.assert_allclose(np.asarray(result['B'].vel)[alive_b], .1, atol=1e-6)
    no_b = population_state(env, state, {'B': 0})
    baseline = mechanics(no_b.pops, vel, no_b.cache)
    for name in ('A', 'C'):
        np.testing.assert_allclose(result[name].pos, baseline[name].pos, atol=1e-6)
        assert np.max(np.abs(np.asarray(result[name].vel))) > 0
        p = env._susceptibility_prob(env.type_static[name], state.fields, state.pops[name], state, state.cache)
        assert np.min(np.asarray(p)[np.asarray(state.pops[name].alive)]) > .99
    # Marker is visible to B through real observations, despite mechanical exclusion.
    obs = np.asarray(env._observe_pack(state)['B'])
    silent_c = state.pops['C'].replace(biochem=state.pops['C'].biochem.replace(surf=jnp.zeros_like(state.pops['C'].biochem.surf)))
    silent = env.rebuild_step_cache(state.replace(pops={**state.pops, 'C': silent_c}, cache=None))
    assert np.max(np.abs(obs[alive_b] - np.asarray(env._observe_pack(silent)['B'])[alive_b])) > 0
    killed = jax.jit(env._apply_perturbations)(jax.random.PRNGKey(0), state)
    assert int(killed.pops['A'].alive_count) == int(killed.pops['C'].alive_count) == 0
    assert int(killed.pops['B'].alive_count) == 2
    quiet = contact_fixture(env, state, ligand=0.)
    for name in ('A', 'C'):
        p = env._susceptibility_prob(env.type_static[name], quiet.fields, quiet.pops[name], quiet, quiet.cache)
        assert np.max(np.asarray(p)) < 1e-5


@pytest.mark.parametrize('a_count,c_count', [(0,0), (64,0), (64,1), (64,128), (64,256), (56,3), (128,256)])
def test_global_reward_uses_c_capacity_even_with_empty_initial_population(a_count, c_count):
    cfg = load_experiment(SOURCE).config
    names = {name: tuple(f'{name}:{i:05}' for i in range(cell.max_agents)) for name, cell in cfg.types.items()}
    agents = sum(names.values(), ())
    def score(b_count):
        alive = {'A': jnp.arange(128)<a_count, 'B': jnp.arange(48)<b_count, 'C': jnp.arange(256)<c_count}
        return compose_global_reward(cfg.rewards.terms, {'alive': alive, 'agent_names': names,
            'initial_alive': {'C': jnp.zeros(256, dtype=bool)}}, tuple(cfg.types), agents)[0]
    expected = np.exp(-abs(a_count-64)/8) + 1-c_count/256
    for b_count in (0,13,48):
        np.testing.assert_allclose(jax.jit(score)(b_count), expected, rtol=1e-5)


def test_full_capacity_jitted_rollout_crosses_multiple_arrivals(runtime):
    env, _, state, zero = runtime
    step, reward = jax.jit(env.step_core), jax.jit(env._compute_global_reward)
    arrival_steps, c_counts = [], []
    for i in range(160):
        due = int(state.pulse_next_step['C'])
        state = step(state, zero)
        if i == due:
            arrival_steps.append(i)
        c_counts.append(int(state.pops['C'].alive_count))
        assert np.isfinite(float(reward(state)))
        assert np.isfinite(np.asarray(state.fields)).all()
        for name, pop in state.pops.items():
            assert np.isfinite(np.asarray(pop.pos)).all()
            assert int(pop.alive_count) == np.asarray(pop.alive).sum()
            assert 0 <= int(pop.alive_count) <= env.type_static[name].N
    assert len(arrival_steps) >= 3
    assert np.all((np.diff(arrival_steps) >= 32) & (np.diff(arrival_steps) <= 48))
    assert max(c_counts) > 3
    assert c_counts[:arrival_steps[0]] == [0]*arrival_steps[0]
    # No C policy input was needed to grow or express the marker.
    c = state.pops['C']
    marker_idx = env.cfg.types['C'].biochem.surface.index('surfC')
    assert np.asarray(c.biochem.surf)[np.asarray(c.alive), marker_idx].max() > .5
