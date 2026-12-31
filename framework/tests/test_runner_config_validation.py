# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from biomarl.config.runner_validation import (
    LoggingSection,
    compose_and_validate_runner_config,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_validation_logging_section_disables_wandb_by_default():
    assert LoggingSection().wandb.enabled is False


def test_packaged_config_composes_submitit_launcher():
    with initialize_config_module(config_module="biomarl.conf", version_base=None):
        cfg = compose(
            config_name="runner",
            overrides=[
                "hydra/launcher=submitit_biomarl",
                "compute=slurm",
                "compute.profile=cpu",
                "hydra.launcher.gpus_per_node=0",
                "hydra.launcher.additional_parameters.gres=null",
            ],
            return_hydra_config=True,
        )

    assert cfg.hydra.launcher.partition == "gpu"
    assert cfg.hydra.launcher.gpus_per_node == 0
    assert cfg.hydra.launcher.additional_parameters.gres is None


def test_compose_and_validate_runner_config_accepts_valid_overrides():
    result = compose_and_validate_runner_config(
        ["logging=off", "run.steps=4", "run.seed=123"],
        config_dir=REPO_ROOT / "configs",
    )

    assert result.run.steps == 4
    assert result.run.seed == 123
    assert result.logging.wandb.enabled is False
    assert result.training.seed is None
    assert result.trainer_kind == "mappo"


def test_retired_training_algorithm_is_rejected():
    with pytest.raises(ValueError, match="Unsupported training.algorithm='grpo'"):
        compose_and_validate_runner_config(["training.algorithm=grpo"], config_dir=REPO_ROOT / "configs")


@pytest.mark.parametrize("tree", ["configs", "biomarl/conf"])
def test_default_training_preset_is_an_alias_for_mappo(tree):
    def training(choice):
        result = compose_and_validate_runner_config(
            [f"training={choice}", "compute.num_envs=2", "training.horizon=8"],
            config_dir=REPO_ROOT / tree,
        )
        return OmegaConf.to_container(result.cfg.training, resolve=True)

    assert training("default") == training("mappo")


def test_source_and_packaged_mappo_training_choices_match():
    source = OmegaConf.to_container(
        OmegaConf.load(REPO_ROOT / "configs" / "training" / "mappo.yaml"),
        resolve=False,
    )
    packaged = OmegaConf.to_container(
        OmegaConf.load(
            REPO_ROOT / "biomarl" / "conf" / "training" / "mappo.yaml"
        ),
        resolve=False,
    )

    assert source == packaged
    assert source["global_credit_mode"] == "env_shared"
    assert source["agent_global_critic_hidden"] is None
    assert source["agent_global_critic_input_profile"] == "existing"
    assert source["individual_critic_input_profile"] == "existing"


def test_compose_and_validate_runner_config_accepts_schedule_overrides():
    result = compose_and_validate_runner_config(
        [
            "logging=off",
            "training.entropy_coef_schedule.kind=cosine",
            "training.entropy_coef_schedule.end=0.0",
            "training.learning_rate_schedule.kind=cosine",
            "training.learning_rate_schedule.end=0.00005",
        ],
        config_dir=REPO_ROOT / "configs",
    )

    assert result.training.entropy_coef_schedule["kind"] == "cosine"
    assert result.training.entropy_coef_schedule["end"] == pytest.approx(0.0)
    assert result.training.learning_rate_schedule["kind"] == "cosine"
    assert result.training.learning_rate_schedule["end"] == pytest.approx(0.00005)


def test_compose_and_validate_runner_config_accepts_global_critic_hidden_override():
    result = compose_and_validate_runner_config(
        ["logging=off", "training.global_critic_hidden=[64,32]"],
        config_dir=REPO_ROOT / "configs",
    )

    assert result.training.global_critic_hidden == [64, 32]


def test_compose_and_validate_agent_conditioned_global_credit():
    result = compose_and_validate_runner_config(
        [
            "logging=off",
            "training.global_credit_mode=agent_conditioned",
            "training.agent_global_critic_hidden=[64,32]",
            "training.agent_global_critic_input_profile=compact_state",
        ],
        config_dir=REPO_ROOT / "configs",
    )

    assert result.training.global_credit_mode == "agent_conditioned"
    assert result.training.agent_global_critic_hidden == [64, 32]
    assert result.training.agent_global_critic_input_profile == "compact_state"


def test_compose_and_validate_agent_life_gae_global_credit():
    result = compose_and_validate_runner_config(
        [
            "logging=off",
            "training.global_credit_mode=agent_life_gae",
            "training.agent_global_critic_hidden=[64,32]",
            "training.agent_global_critic_input_profile=compact_state",
        ],
        config_dir=REPO_ROOT / "configs",
    )

    assert result.training.global_credit_mode == "agent_life_gae"
    assert result.training.agent_global_critic_hidden == [64, 32]
    assert result.training.agent_global_critic_input_profile == "compact_state"


def test_compose_and_validate_compact_individual_critic_with_env_shared_credit():
    result = compose_and_validate_runner_config(
        [
            "logging=off",
            "training.individual_critic_input_profile=compact_state",
        ],
        config_dir=REPO_ROOT / "configs",
    )

    assert result.training.global_credit_mode == "env_shared"
    assert result.training.individual_critic_input_profile == "compact_state"


def test_compose_and_validate_accepts_distinct_global_return_gamma():
    result = compose_and_validate_runner_config(
        [
            "logging=off",
            "training.gamma=0.99",
            "training.global_return_gamma=1.0",
        ],
        config_dir=REPO_ROOT / "configs",
    )

    assert result.training.gamma == pytest.approx(0.99)
    assert result.training.global_return_gamma == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            ["training.global_credit_mode=unknown"],
            "global_credit_mode",
        ),
        (
            [
                "training.global_credit_mode=agent_conditioned",
                "training.use_two_stream_rewards=false",
            ],
            "use_two_stream_rewards",
        ),
        (
            [
                "training.global_credit_mode=agent_conditioned",
                "training.mask_alive=false",
            ],
            "mask_alive",
        ),
        (
            [
                "training.global_credit_mode=agent_conditioned",
                "policy.kind=biopolicy",
            ],
            "policy.kind=generic",
        ),
        (
            ["training.agent_global_critic_hidden=[32,0]"],
            "positive integers",
        ),
        (
            ["training.global_return_gamma=1.01"],
            "global_return_gamma",
        ),
        (
            ["training.agent_global_critic_input_profile=compact_state"],
            "requires.*agent_conditioned",
        ),
        (
            ["training.agent_global_critic_input_profile=unknown"],
            "agent_global_critic_input_profile",
        ),
        (
            ["training.individual_critic_input_profile=unknown"],
            "individual_critic_input_profile",
        ),
        (
            [
                "training.individual_critic_input_profile=compact_state",
                "policy.kind=biopolicy",
            ],
            "individual_critic_input_profile.*policy.kind=generic",
        ),
        (
            [
                "training.individual_critic_input_profile=compact_state",
                "training.mask_alive=false",
            ],
            "individual_critic_input_profile.*mask_alive=true",
        ),
    ],
)
def test_compose_and_validate_rejects_invalid_global_credit_config(
    overrides,
    message,
):
    with pytest.raises(ValueError, match=message):
        compose_and_validate_runner_config(
            ["logging=off", *overrides],
            config_dir=REPO_ROOT / "configs",
        )


def test_compose_and_validate_runner_config_accepts_keep_all_checkpoints_override():
    result = compose_and_validate_runner_config(
        ["logging=off", "run.keep_all_checkpoints=true"],
        config_dir=REPO_ROOT / "configs",
    )

    assert result.run.keep_all_checkpoints is True


def test_compose_and_validate_runner_config_rejects_unknown_training_override():
    with pytest.raises(ValueError, match="Unknown MAPPOConfig field override: not_a_field"):
        compose_and_validate_runner_config(
            ["logging=off", "++training.not_a_field=1"],
            config_dir=REPO_ROOT / "configs",
        )


@pytest.mark.parametrize(
    ("override", "message"),
    [
        (
            "training.policy_compute_dtype=float8",
            "GenericPolicy compute_dtype",
        ),
        (
            "training.policy_dot_precision=fastest",
            "GenericPolicy dot_precision",
        ),
    ],
)
def test_compose_and_validate_runner_config_rejects_invalid_policy_precision(
    override,
    message,
):
    with pytest.raises(ValueError, match=message):
        compose_and_validate_runner_config(
            ["logging=off", override],
            config_dir=REPO_ROOT / "configs",
        )


def test_compose_and_validate_runner_config_rejects_unknown_policy_param():
    with pytest.raises(ValueError, match="Unknown GenericPolicy policy parameter"):
        compose_and_validate_runner_config(
            ["logging=off", "++policy.params.bad=1"],
            config_dir=REPO_ROOT / "configs",
        )


def test_compose_and_validate_runner_config_rejects_invalid_experiment_override():
    with pytest.raises(ValueError, match="All agent types must share the same tf_dim"):
        compose_and_validate_runner_config(
            ["logging=off", "experiment.types.A.biochem.tf_dim=3"],
            config_dir=REPO_ROOT / "configs",
        )


def test_compose_and_validate_runner_config_rejects_retired_biopolicy():
    with pytest.raises(ValueError, match="Unsupported policy kind"):
        compose_and_validate_runner_config(
            ["logging=off", "policy.kind=biopolicy"],
            config_dir=REPO_ROOT / "configs",
        )
