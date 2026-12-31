# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import biomarl
import pytest

from biomarl.config.experiments import load_experiment
from biomarl.config.runner_validation import compose_and_validate_runner_config
from biomarl.rewards import builtin_reward_registry
from biomarl.workspace import load_framework_lock, load_task_manifest
from teloscope_core_shell_assembly.rewards import reward_provider

TASK_ROOT = Path(__file__).resolve().parents[1]
SOURCE = TASK_ROOT / "configs" / "core_shell_assembly_basic_environment.yaml"
PACKAGED = TASK_ROOT / "src" / "teloscope_core_shell_assembly" / "conf" / "experiment" / "teloscope" / "core_shell_assembly.yaml"
EXPECTED_WG = 0.7
EXPECTED_HORIZON = 192
EXPECTED_SURFACE_COUNT = 3
FIELDS = {
    "secA": (0.02, 0.20),
    "secB": (0.02, 0.02),
    "secC": (0.20, 0.20),
    "secD": (0.20, 0.02),
}


def _registry():
    return builtin_reward_registry.extend(reward_provider())


def test_capsule_metadata_and_packaged_config() -> None:
    manifest = load_task_manifest(TASK_ROOT / "task.yaml")
    lock = load_framework_lock(TASK_ROOT / "framework.lock.json", task_root=TASK_ROOT)
    source = load_experiment(SOURCE, reward_registry=_registry())
    packaged = load_experiment(PACKAGED, reward_registry=_registry())
    assert set(manifest.required_capabilities) <= set(lock.capabilities)
    assert not lock.dirty
    assert asdict(source.config) == asdict(packaged.config)


def test_learnable_surface_and_four_field_interface() -> None:
    cfg = load_experiment(SOURCE, reward_registry=_registry()).config
    assert cfg.world.grid == [64, 64]
    assert cfg.world.boundary == "wrap"
    assert cfg.world.field_solver.method == "spectral_wrap"
    for name, (diffusion, decay) in FIELDS.items():
        field = cfg.world.fields[name]
        assert field.diffusion == pytest.approx(diffusion)
        assert field.decay == pytest.approx(decay)
    for type_cfg in cfg.types.values():
        if not type_cfg.trainable:
            continue
        surfaces = list(type_cfg.biochem.surface)
        assert len(surfaces) == EXPECTED_SURFACE_COUNT
        assert set(type_cfg.actions.surface_prod_channels) == set(surfaces)
        assert set(type_cfg.actions.surface_decay_channels) == set(surfaces)
        assert set(type_cfg.actions.secreted_prod_channels) == set(FIELDS)
        assert set(type_cfg.actions.secreted_decay_channels) == set(FIELDS)
        assert set(type_cfg.actions.secreted_release_channels) == set(FIELDS)
        mutations = getattr(type_cfg.perturbations, "mutations", None)
        assert mutations is None or getattr(mutations, "surface", None) is None
        static = getattr(type_cfg, "static_actions", None)
        if static is not None:
            assert dict(static.surface_prod) == {}
            assert dict(static.surface_decay) == {}
        observed = set(type_cfg.observables.features)
        for name in FIELDS:
            assert {f"field:{name}:mean", f"grad:{name}:x", f"grad:{name}:y"} <= observed
        for name in surfaces:
            assert {f"contact:{name}:sum", f"contactdir:{name}:x", f"contactdir:{name}:y"} <= observed


def test_production_runner_profile_composes_and_validates() -> None:
    path = TASK_ROOT / "launches" / "training_overrides.txt"
    overrides = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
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
    assert training.wG == pytest.approx(EXPECTED_WG)
    assert not training.wG_schedule["enabled"]
    assert training.horizon == EXPECTED_HORIZON
    assert training.minibatch_size == 8192
    assert training.entropy_coef == pytest.approx(0.002)
    assert training.entropy_coef_schedule == {
        "enabled": True, "kind": "linear", "start": 0.002,
        "end": 0.0, "steps": 1024, "midpoint": 0.5, "steepness": 3.0,
    }
    assert training.learning_rate == pytest.approx(5e-4)
    assert training.learning_rate_schedule == {
        "enabled": True, "kind": "linear", "start": 5e-4,
        "end": 5e-6, "steps": 1024, "midpoint": 0.5, "steepness": 3.0,
    }
    assert result.policy.params["value_hidden"] == [128, 128]
    assert result.compute.slurm is not None
    assert result.compute.slurm.partition == "gpu"
    assert result.compute.slurm.additional_parameters["gres"] == "gpu:1"
    assert result.compute.num_envs == 64
    assert result.run.steps == 1024
    assert result.run.seed == 0
    assert result.run.seeds is None
