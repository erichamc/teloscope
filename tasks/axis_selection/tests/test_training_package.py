# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import biomarl
from biomarl.config.experiments import load_experiment
from biomarl.config.runner_validation import compose_and_validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import builtin_reward_registry
from biomarl.workspace import load_framework_lock, load_task_manifest
from teloscope_axis_selection.rewards import reward_provider


TASK_ROOT = Path(__file__).resolve().parents[1]
SOURCE = TASK_ROOT / "configs" / "axis_selection_basic_environment.yaml"
PACKAGED = TASK_ROOT / "src" / "teloscope_axis_selection" / "conf" / "experiment" / "teloscope" / "axis_selection.yaml"
FIELDS = {
    "secA": (0.02, 0.20),
    "secB": (0.02, 0.02),
    "secC": (0.20, 0.20),
    "secD": (0.20, 0.02),
}


def _registry():
    return builtin_reward_registry.extend(reward_provider())


def _loaded():
    return load_experiment(SOURCE, reward_registry=_registry())


def test_capsule_metadata_and_packaged_config() -> None:
    manifest = load_task_manifest(TASK_ROOT / "task.yaml")
    lock = load_framework_lock(TASK_ROOT / "framework.lock.json", task_root=TASK_ROOT)
    source = _loaded()
    packaged = load_experiment(PACKAGED, reward_registry=_registry())
    assert set(manifest.required_capabilities) <= set(lock.capabilities)
    assert "hex-packed-placement-v1" in lock.capabilities
    assert asdict(source.config) == asdict(packaged.config)


def test_exact_nondirectional_interface_and_field_matrix() -> None:
    cfg = _loaded().config
    assert cfg.world.size == [10, 10]
    assert cfg.world.grid == [64, 64]
    assert cfg.world.boundary == "wrap"
    assert cfg.world.field_solver.method == "spectral_wrap"
    assert "tf_baseline" not in cfg.world.fields
    assert set(cfg.world.fields) == set(FIELDS)
    for name, (diffusion, decay) in FIELDS.items():
        assert cfg.world.fields[name].diffusion == pytest.approx(diffusion)
        assert cfg.world.fields[name].decay == pytest.approx(decay)

    cell = cfg.types["A"]
    assert cell.max_agents == cell.min_initial == cell.max_initial == 37
    assert cell.biochem.tf_dim == 2
    assert cell.biochem.surface == ["surfA", "surfB"]
    assert set(cell.biochem.secreted) == set(FIELDS)
    assert cell.contact.reducers == ["sum"]
    assert cell.observables.features == [
        "contact:surfA:sum",
        "contact:surfB:sum",
        "field:secA:mean",
        "field:secB:mean",
        "field:secC:mean",
        "field:secD:mean",
    ]
    assert not any("count" in feature for feature in cell.observables.features)
    assert not any("grad:" in feature or "contactdir:" in feature for feature in cell.observables.features)
    assert set(cell.actions.surface_prod_channels) == {"surfA", "surfB"}
    assert set(cell.actions.surface_decay_channels) == {"surfA", "surfB"}
    assert set(cell.actions.secreted_prod_channels) == set(FIELDS)
    assert set(cell.actions.secreted_decay_channels) == set(FIELDS)
    assert set(cell.actions.secreted_release_channels) == set(FIELDS)


def test_dense_disk_has_force_only_motion_and_random_orientation() -> None:
    loaded = _loaded()
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    assert not env.type_static["A"].stationary
    assert env.type_static["A"].action_dims["vel"] == 0
    assert env.type_static["A"].vmax == pytest.approx(0.0)

    _, state0 = env.reset(jax.random.PRNGKey(0))
    _, state1 = env.reset(jax.random.PRNGKey(1))
    positions0 = np.asarray(state0.pops["A"].pos)
    positions1 = np.asarray(state1.pops["A"].pos)
    center = np.asarray([5.0, 5.0], dtype=np.float32)
    radii = np.linalg.norm(positions0 - center, axis=1)
    pairwise = np.linalg.norm(positions0[:, None, :] - positions0[None, :, :], axis=-1)
    nearest = np.partition(pairwise + np.eye(37) * 100.0, 0, axis=1)[:, 0]
    assert np.sum(radii < 1.0e-5) == 1
    assert radii.max() == pytest.approx(1.47, abs=2.0e-5)
    np.testing.assert_allclose(nearest, np.full(37, 0.49), atol=3.0e-5)
    assert not np.allclose(positions0, positions1)

    zero_actions = {
        "A": jnp.zeros(
            (37, sum(env.type_static["A"].action_dims.values())), dtype=jnp.float32
        )
    }
    stepped = env.step_core(state0, zero_actions)
    displacement = np.linalg.norm(np.asarray(stepped.pops["A"].pos) - positions0, axis=1)
    assert displacement.max() > 0.0
    assert displacement.max() < 0.05


def test_reset_step_and_reward_jit_smoke() -> None:
    loaded = _loaded()
    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    _, state = env.reset(jax.random.PRNGKey(3))
    action_dim = sum(env.type_static["A"].action_dims.values())
    actions = {"A": jnp.zeros((37, action_dim), dtype=jnp.float32)}
    state_next = jax.jit(env.step_core)(state, actions)
    rewards, _ = env._compute_rewards(state_next)
    global_reward = env._compute_global_reward(state_next)
    assert bool(jnp.all(jnp.isfinite(state_next.fields)))
    assert all(bool(jnp.all(jnp.isfinite(value))) for value in rewards.values())
    assert bool(jnp.isfinite(global_reward))


def test_production_runner_profile_composes_and_validates() -> None:
    overrides = [
        line.strip()
        for line in (TASK_ROOT / "launches" / "training_overrides.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    result = compose_and_validate_runner_config(
        overrides,
        config_dir=Path(biomarl.__file__).resolve().parent / "conf",
    )
    training = result.training
    assert training.global_credit_mode == "agent_life_gae"
    assert training.use_two_stream_rewards
    assert training.gamma == pytest.approx(0.9)
    assert training.global_return_gamma == pytest.approx(0.9)
    assert training.lam == pytest.approx(0.95)
    assert training.wG == pytest.approx(1.0)
    assert training.horizon == 192
    assert training.minibatch_size == 8192
    assert result.policy.params["value_hidden"] == [128, 128]
    assert result.compute.slurm is not None
    assert result.compute.slurm.additional_parameters["gres"] == "gpu:1"
    assert result.compute.num_envs == 64
    assert result.run.name == "axis-selection-paper-seed0"
    assert result.run.steps == 1024
    assert result.run.seed == 0
    assert result.run.seeds is None
