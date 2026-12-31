# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict
from pathlib import Path

from biomarl.config.experiments import load_experiment
from biomarl.rewards import builtin_reward_registry
from biomarl.workspace import load_framework_lock, load_task_manifest
from omegaconf import OmegaConf
from teloscope_organizer_election.rewards import (
    reward_provider,
)


TASK_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = (
    TASK_ROOT
    / "configs"
    / "organizer_election_basic_environment.yaml"
)
PRODUCTION_RUNNER_CONFIG_PATH = TASK_ROOT / "configs" / "organizer_election_v100_runner.yaml"
PACKAGED_CONFIG_PATH = (
    TASK_ROOT
    / "src"
    / "teloscope_organizer_election"
    / "conf"
    / "experiment"
    / "teloscope"
    / "organizer_election.yaml"
)


def _registry():
    return builtin_reward_registry.extend(reward_provider())


def test_both_fates_can_endocytose_all_four_secreted_fields():
    config = OmegaConf.load(CONFIG_PATH)
    expected = ["secA", "secB", "secC", "secD"]
    for type_name in ("A", "B"):
        assert list(config.types[type_name].actions.field_endocytosis_channels) == expected


def test_endocytosis_has_no_inferred_shared_machinery_cap():
    config = OmegaConf.load(CONFIG_PATH)
    assert config.biophysics.machinery.endocytosis.enabled is False


def test_agent_life_gae_uses_compact_global_critic_input():
    config = OmegaConf.load(PRODUCTION_RUNNER_CONFIG_PATH)
    assert config.training.global_credit_mode == "agent_life_gae"
    assert config.training.agent_global_critic_input_profile == "compact_state"


def test_production_runner_requests_one_v100():
    config = OmegaConf.load(PRODUCTION_RUNNER_CONFIG_PATH)
    assert config.compute.slurm.gpus_per_node is None
    assert config.compute.slurm.additional_parameters.gres == "gpu:v100:1"


def test_packaged_choice_resolves_to_the_task_owned_source_config():
    packaged = OmegaConf.to_container(OmegaConf.load(PACKAGED_CONFIG_PATH), resolve=True)
    assert packaged["experiment_file"] == (
        "configs/organizer_election_basic_environment.yaml"
    )
    source = load_experiment(CONFIG_PATH, reward_registry=_registry())
    packaged_target = load_experiment(
        TASK_ROOT / packaged["experiment_file"], reward_registry=_registry()
    )
    assert asdict(source.config) == asdict(packaged_target.config)


def test_capsule_requires_episode_reward_capability_recorded_by_lock():
    manifest = load_task_manifest(TASK_ROOT / "task.yaml")
    lock = load_framework_lock(TASK_ROOT / "framework.lock.json", task_root=TASK_ROOT)
    assert "episode-program-ppo-v1" in manifest.required_capabilities
    assert set(manifest.required_capabilities) <= set(lock.capabilities)
