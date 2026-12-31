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
from omegaconf import OmegaConf

from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import builtin_reward_registry
from biomarl.workspace import load_task_manifest
from teloscope_stem_proportioning.rewards import (
    reward_provider,
)


TASK_ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    TASK_ROOT
    / "configs"
    / "stem_proportioning_basic_environment.yaml"
)
PACKAGED = (
    TASK_ROOT
    / "src"
    / "teloscope_stem_proportioning"
    / "conf"
    / "experiment"
    / "teloscope"
    / "stem_proportioning.yaml"
)
RUNNER = TASK_ROOT / "configs" / "stem_proportioning_p100_runner.yaml"
FIELDS = {
    "secA": (0.02, 0.20),
    "secB": (0.02, 0.02),
    "secC": (0.20, 0.20),
    "secD": (0.20, 0.02),
}
FEATURES = [
    feature
    for name in ("surfA", "surfB")
    for feature in (
        f"contact:{name}:sum",
        f"contactdir:{name}:x",
        f"contactdir:{name}:y",
    )
] + [
    feature
    for name in FIELDS
    for feature in (
        f"field:{name}:mean",
        f"grad:{name}:x",
        f"grad:{name}:y",
    )
]


def _loaded(path=SOURCE):
    registry = builtin_reward_registry.extend(reward_provider())
    return load_experiment(path, reward_registry=registry)


def _zero_actions(env):
    return {
        name: jnp.zeros(
            (static.N, sum(static.action_dims.values())), dtype=jnp.float32
        )
        for name, static in env.type_static.items()
    }


def _action_spans(static):
    order = [
        "surf_prod",
        "surf_decay",
        "sec_prod",
        "sec_decay",
        "sec_release",
        "rec_prod",
        "rec_decay",
        "field_endocytosis",
        "tf_dt",
        "tf_sigma",
        "p_birth",
        "p_differentiate",
        "p_die",
        "vel",
    ]
    offset = 0
    spans = {}
    for name in order:
        width = int(static.action_dims.get(name, 0))
        spans[name] = slice(offset, offset + width)
        offset += width
    return spans


def test_source_and_packaged_configs_are_equivalent_and_exact():
    source = _loaded()
    packaged = _loaded(PACKAGED)
    assert asdict(source.config) == asdict(packaged.config)
    cfg = source.config

    assert cfg.world.size == [10, 10]
    assert cfg.world.grid == [64, 64]
    assert cfg.world.boundary == "wrap"
    assert cfg.world.symmetry == "all"
    assert {
        name: (field.diffusion, field.decay)
        for name, field in cfg.world.fields.items()
    } == FIELDS
    assert cfg.biophysics.constraints == []
    assert cfg.biophysics.k_repulsion == 0.30

    sc = cfg.types["SC"]
    assert sc.max_agents == 12
    assert (sc.min_initial, sc.max_initial) == (1, 5)
    assert sc.initial_placement.mode == "uniform"
    assert sc.actions.proliferation.enabled
    assert sc.actions.proliferation.min_division_time == 12.0
    assert sc.actions.death.enabled
    assert sc.actions.differentiate
    assert sc.actions.differentiate_targets == ["A", "B"]
    assert sc.actions.stem
    assert sc.trainable
    assert sc.perturbations.proliferation_prob == 0.0
    assert sc.perturbations.death_prob == 0.0

    for name in ("SC", "A", "B"):
        cell = cfg.types[name]
        assert not cell.physics.stationary
        assert cell.physics.vmax == 0.0
        assert not cell.actions.velocity
        assert cell.biochem.tf_dim == 3
        assert cell.biochem.tf_init_mode == "orthogonal_by_type"
        assert cell.observables.features == FEATURES
        assert cell.actions.surface_prod_channels == ["surfA", "surfB"]
        assert cell.actions.surface_decay_channels == ["surfA", "surfB"]
        assert cell.actions.secreted_prod_channels == list(FIELDS)
        assert cell.actions.secreted_decay_channels == list(FIELDS)
        assert cell.actions.secreted_release_channels == list(FIELDS)

    for name in ("A", "B"):
        cell = cfg.types[name]
        assert not cell.trainable
        assert cell.max_agents == 72
        assert (cell.min_initial, cell.max_initial) == (0, 0)
        assert not cell.actions.proliferation.enabled
        assert not cell.actions.death.enabled
        assert not cell.actions.differentiate
        assert not cell.actions.stem
        assert cell.perturbations.proliferation_prob == 0.0
        assert cell.perturbations.death_prob == 0.01
        assert cell.static_actions.surface_prod == {"surfA": 0.0, "surfB": 0.0}
        assert cell.static_actions.surface_decay == {"surfA": 0.0, "surfB": 0.0}
        for values in (
            cell.static_actions.secreted_prod,
            cell.static_actions.secreted_decay,
            cell.static_actions.secreted_release,
        ):
            assert values == {field_name: 0.0 for field_name in FIELDS}


def test_resets_cover_founder_count_range_and_world_coordinates():
    env = BioMAREnv(_loaded().config, reward_registry=_loaded().reward_registry)
    reset = jax.jit(env.reset)
    counts = []
    positions = []
    for seed in range(64):
        _, state = reset(jax.random.PRNGKey(seed))
        alive = np.asarray(state.pops["SC"].alive, dtype=bool)
        counts.append(int(alive.sum()))
        positions.append(np.asarray(state.pops["SC"].pos)[alive])
        assert int(np.asarray(state.pops["A"].alive_count)) == 0
        assert int(np.asarray(state.pops["B"].alive_count)) == 0

    all_positions = np.concatenate(positions, axis=0)
    assert set(counts) == {1, 2, 3, 4, 5}
    assert np.all(all_positions >= 0.0)
    assert np.all(all_positions < 10.0)
    assert np.ptp(all_positions[:, 0]) > 8.0
    assert np.ptp(all_positions[:, 1]) > 8.0
    assert np.any(all_positions[:, 0] < 2.5) and np.any(all_positions[:, 0] > 7.5)
    assert np.any(all_positions[:, 1] < 2.5) and np.any(all_positions[:, 1] > 7.5)


def test_stem_action_contract_forces_each_daughter_type():
    loaded = _loaded()
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    static = env.type_static["SC"]
    spans = _action_spans(static)
    assert static.differentiate_child_types == ("SC", "A", "B")
    assert static.action_dims["p_birth"] == 1
    assert static.action_dims["p_differentiate"] == 3
    assert static.action_dims["p_die"] == 1
    assert env.type_static["A"].action_dims["p_birth"] == 0
    assert env.type_static["A"].action_dims["p_die"] == 0
    assert env.type_static["B"].action_dims["p_birth"] == 0
    assert env.type_static["B"].action_dims["p_die"] == 0
    assert env.type_static["SC"].trainable
    assert not env.type_static["A"].trainable
    assert not env.type_static["B"].trainable

    _, initial = env.reset(jax.random.PRNGKey(7))
    pop = initial.pops["SC"]
    pop = pop.replace(division_elapsed=pop.division_elapsed.at[0].set(12.0))
    initial = initial.replace(pops={**initial.pops, "SC": pop})
    initial_counts = {
        name: int(np.asarray(initial.pops[name].alive_count))
        for name in ("SC", "A", "B")
    }

    for daughter_index, daughter_name in enumerate(("SC", "A", "B")):
        actions = _zero_actions(env)
        sc_actions = actions["SC"]
        sc_actions = sc_actions.at[0, spans["p_birth"]].set(1.0)
        sc_actions = sc_actions.at[
            0, spans["p_differentiate"].start + daughter_index
        ].set(1.0)
        actions["SC"] = sc_actions
        next_state = env.step_core(initial, actions)
        counts = {
            name: int(np.asarray(next_state.pops[name].alive_count))
            for name in ("SC", "A", "B")
        }
        assert counts[daughter_name] == initial_counts[daughter_name] + 1
        for other_name in {"SC", "A", "B"} - {daughter_name}:
            assert counts[other_name] == initial_counts[other_name]


def test_jitted_reset_and_step_are_finite():
    loaded = _loaded()
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    _, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    next_state = jax.jit(env.step_core)(state, _zero_actions(env))
    assert bool(jnp.all(jnp.isfinite(next_state.fields)))
    assert bool(jnp.isfinite(env._compute_global_reward(next_state)))


def test_runner_and_task_manifest_capture_dev_parent():
    runner = OmegaConf.load(RUNNER)
    assert runner.run.steps == 1024
    assert runner.run.seed == 0
    assert runner.compute.num_envs == 64
    assert runner.training.global_credit_mode == "agent_life_gae"
    assert runner.training.agent_global_critic_input_profile == "compact_state"
    assert runner.training.gamma == 0.9
    assert runner.training.lam == 0.95
    assert runner.training.horizon == 256
    assert runner.training.minibatch_size == 8192
    assert runner.training.wG == 1.0
    assert not runner.training.wG_schedule.enabled

    manifest = load_task_manifest(TASK_ROOT / "task.yaml")
    assert manifest.maturity == "executable"
    assert manifest.hydra_choices == (
        "teloscope/stem_proportioning",
        "teloscope/stem_proportioning_paper",
    )
