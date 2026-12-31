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
from omegaconf import OmegaConf

from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import builtin_reward_registry
from biomarl.workspace import load_framework_lock, load_task_manifest
from teloscope_scale_invariant_morphogen.rewards import reward_provider


TASK_ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    TASK_ROOT
    / "configs"
    / "scale_invariant_morphogen_basic_environment.yaml"
)
PACKAGED = (
    TASK_ROOT
    / "src"
    / "teloscope_scale_invariant_morphogen"
    / "conf"
    / "experiment"
    / "teloscope"
    / "scale_invariant_morphogen.yaml"
)
RUNNER = TASK_ROOT / "configs" / "scale_invariant_morphogen_p100_runner.yaml"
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


def test_source_and_packaged_configs_are_equivalent_and_exact():
    source = _loaded()
    packaged = _loaded(PACKAGED)
    assert asdict(source.config) == asdict(packaged.config)
    cfg = source.config
    assert cfg.world.size == [10, 10]
    assert cfg.world.grid == [64, 64]
    assert cfg.world.boundary == "wrap"
    assert {
        name: (field.diffusion, field.decay)
        for name, field in cfg.world.fields.items()
    } == FIELDS
    cell = cfg.types["A"]
    assert cell.max_agents == 64
    assert cell.min_initial == cell.max_initial == 1
    assert cell.initial_placement.center == [5.0, 5.0]
    assert cell.initial_placement.radius_min == cell.initial_placement.radius_max == 0.0
    assert not cell.physics.stationary
    assert cell.physics.vmax == 0.0
    assert not cell.actions.velocity
    assert cell.biochem.tf_dim == 2
    assert cell.biochem.tf_init_mode == "orthogonal_by_type"
    assert cell.observables.features == FEATURES
    assert cell.actions.surface_prod_channels == ["surfA", "surfB"]
    assert cell.actions.surface_decay_channels == ["surfA", "surfB"]
    for channels in (
        cell.actions.secreted_prod_channels,
        cell.actions.secreted_decay_channels,
        cell.actions.secreted_release_channels,
    ):
        assert channels == list(FIELDS)
    assert cell.actions.field_endocytosis_channels == []
    assert not cell.actions.proliferation.enabled
    assert not cell.actions.death.enabled
    assert cell.perturbations.proliferation_prob == 0.1
    assert cell.perturbations.death_prob == 0.0
    source_text = SOURCE.read_text()
    assert "tf_zero" not in source_text
    assert "sensing_noise" not in source_text
    assert cfg.biophysics.constraints == []


def test_reset_and_growth_step_are_finite():
    loaded = _loaded()
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    _, state = env.reset(jax.random.PRNGKey(0))
    pop = state.pops["A"]
    assert int(pop.alive_count) == 1
    assert jnp.allclose(pop.pos[pop.alive][0], jnp.asarray([5.0, 5.0]))
    actions = {
        "A": jnp.zeros(
            (64, sum(env.type_static["A"].action_dims.values())), jnp.float32
        )
    }
    next_state = jax.jit(env.step_core)(state, actions)
    assert bool(jnp.all(jnp.isfinite(next_state.fields)))
    assert bool(jnp.isfinite(env._compute_global_reward(next_state)))


def test_p100_runner_uses_confirmed_training_settings():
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
    assert runner.training.entropy_coef_schedule.start == 0.002
    assert runner.training.entropy_coef_schedule.end == 0.0
    assert runner.training.learning_rate_schedule.start == 0.0005
    assert runner.training.learning_rate_schedule.end == 0.000005
    assert runner.compute.slurm.gpus_per_node is None
    assert runner.compute.slurm.additional_parameters.gres == "gpu:p100:1"


def test_capsule_capabilities_are_covered_by_framework_lock():
    manifest = load_task_manifest(TASK_ROOT / "task.yaml")
    lock = load_framework_lock(
        TASK_ROOT / "framework.lock.json", task_root=TASK_ROOT
    )
    assert set(manifest.required_capabilities) <= set(lock.capabilities)
    assert manifest.hydra_choices == (
        "teloscope/scale_invariant_morphogen",
        "teloscope/scale_invariant_morphogen_paper",
    )
