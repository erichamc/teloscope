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
from biomarl.workspace import load_task_manifest


TASK_ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    TASK_ROOT
    / "configs"
    / "population_control_basic_environment.yaml"
)
PACKAGED = (
    TASK_ROOT
    / "src"
    / "teloscope_population_control"
    / "conf"
    / "experiment"
    / "teloscope"
    / "population_control.yaml"
)
RUNNER = TASK_ROOT / "configs" / "population_control_p100_runner.yaml"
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
    return load_experiment(path)


def _zero_actions(env):
    return {
        name: jnp.zeros(
            (static.N, sum(static.action_dims.values())), dtype=jnp.float32
        )
        for name, static in env.type_static.items()
    }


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

    cell = cfg.types["A"]
    assert cell.max_agents == 128
    assert (cell.min_initial, cell.max_initial) == (1, 48)
    assert cell.initial_placement.mode == "uniform"
    assert cell.initial_placement.spacing == "random"
    assert not cell.physics.stationary
    assert cell.physics.vmax == 0.0
    assert cell.physics.cell_radius == 0.5
    assert cell.contact.radius == 0.5
    assert cell.contact.neighbor_limit == 128
    assert cell.observables.features == FEATURES
    assert cell.actions.surface_prod_channels == ["surfA", "surfB"]
    assert cell.actions.surface_decay_channels == ["surfA", "surfB"]
    assert cell.actions.secreted_prod_channels == list(FIELDS)
    assert cell.actions.secreted_decay_channels == list(FIELDS)
    assert cell.actions.secreted_release_channels == list(FIELDS)
    assert cell.actions.field_endocytosis_channels == []


def test_lifecycle_perturbation_and_reward_contract():
    cfg = _loaded().config
    cell = cfg.types["A"]
    assert cell.actions.proliferation.enabled
    assert cell.actions.proliferation.min_division_time == 21.0
    assert cell.actions.death.enabled
    assert cell.actions.death.min_death_time == 0.0
    assert cell.perturbations.proliferation_prob == 0.0
    assert cell.perturbations.death_prob == 0.005
    assert cell.perturbations.spontaneous_births.probability == 0.0
    assert cell.perturbations.spontaneous_births.count == 0

    pulse = cell.perturbations.transient_population_pulse
    assert pulse.enabled
    assert (pulse.delta.min, pulse.delta.max) == (-24, 24)
    assert (pulse.interval_steps.min, pulse.interval_steps.max) == (64, 96)
    assert (pulse.clamp_after.min_alive, pulse.clamp_after.max_alive) == (1, 128)

    reward = cfg.rewards.terms["proliferation"]
    assert reward.scope == "global"
    assert reward.weight == 1.0
    assert reward.types == ["A"]
    assert reward.source_types == ["A"]
    assert reward.target == {"A": 64}
    assert reward.permissivity == {"A": 8.0}


def test_resets_cover_count_range_and_world_coordinates():
    env = BioMAREnv(_loaded().config)
    reset = jax.jit(env.reset)
    counts = []
    positions = []
    for seed in range(192):
        _, state = reset(jax.random.PRNGKey(seed))
        alive = np.asarray(state.pops["A"].alive, dtype=bool)
        counts.append(int(alive.sum()))
        positions.append(np.asarray(state.pops["A"].pos)[alive])

    all_positions = np.concatenate(positions, axis=0)
    assert min(counts) == 1
    assert max(counts) == 48
    assert len(set(counts)) >= 44
    assert np.all(all_positions >= 0.0)
    assert np.all(all_positions < 10.0)
    assert np.ptp(all_positions[:, 0]) > 9.5
    assert np.ptp(all_positions[:, 1]) > 9.5


def test_jitted_reset_and_step_are_finite_and_have_both_lifecycle_heads():
    env = BioMAREnv(_loaded().config)
    static = env.type_static["A"]
    assert static.action_dims["p_birth"] == 1
    assert static.action_dims["p_die"] == 1
    assert static.action_dims["vel"] == 0

    _, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    next_state = jax.jit(env.step_core)(state, _zero_actions(env))
    assert bool(jnp.all(jnp.isfinite(next_state.fields)))
    assert bool(jnp.isfinite(env._compute_global_reward(next_state)))


def test_runner_and_task_manifest_capture_p100_dev_parent():
    runner = OmegaConf.load(RUNNER)
    assert runner.run.steps == 1024
    assert runner.run.seed == 0
    assert runner.run.name == "population-control-homeostasis-pulse24-death005-s1024-seed0"
    assert len(runner.run.name) <= 80
    assert runner.compute.num_envs == 64
    assert runner.compute.slurm.additional_parameters.gres == "gpu:p100:1"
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
        "teloscope/population_control",
    )
