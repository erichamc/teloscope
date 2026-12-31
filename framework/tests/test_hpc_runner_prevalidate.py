# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from scripts import prevalidate_hpc_runner_command as validator


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_normalize_command_text_flattens_multiline_command():
    raw = """
    uv run python scripts/runner.py --multirun \\
    hydra/launcher=submitit_biomarl \\
    run.seed=233,334
    """
    normalized = validator.normalize_command_text(raw)
    assert normalized == (
        "uv run python scripts/runner.py --multirun "
        "hydra/launcher=submitit_biomarl run.seed=233,334"
    )


def test_prevalidate_rejects_bracket_list_index_syntax():
    command = (
        "uv run python scripts/runner.py --multirun "
        "hydra/launcher=submitit_biomarl "
        "compute=slurm compute.device=gpu compute.num_envs=16 "
        "experiment.exogenous.functions[1].params.k=3"
    )
    report = validator.prevalidate_command(command, repo_root=REPO_ROOT, max_compose_checks=16)
    assert not report.ok
    assert any("List index syntax" in message for message in report.errors)


def test_prevalidate_requires_hydra_launcher_group_when_launcher_keys_are_set():
    command = (
        "uv run python scripts/runner.py --multirun "
        "compute=slurm compute.device=gpu compute.num_envs=16 "
        "hydra.launcher.gpus_per_node=null"
    )
    report = validator.prevalidate_command(command, repo_root=REPO_ROOT, max_compose_checks=16)
    assert not report.ok
    assert any("hydra/launcher=submitit_biomarl" in message for message in report.errors)


def test_prevalidate_warns_on_unescaped_notes_commas():
    command = (
        "uv run python scripts/runner.py --multirun "
        "hydra/launcher=submitit_biomarl "
        "compute=slurm compute.device=gpu compute.num_envs=16 "
        "logging=wandb logging.wandb.notes=alpha,beta"
    )
    report = validator.prevalidate_command(command, repo_root=REPO_ROOT, max_compose_checks=16)
    assert report.ok
    assert any("logging.wandb.notes" in message for message in report.warnings)


def test_prevalidate_accepts_valid_multirun_and_reports_cardinality():
    command = (
        "uv --cache-dir /tmp/cache run --no-sync --offline "
        "python scripts/runner.py --multirun "
        "hydra/launcher=submitit_biomarl "
        "compute=slurm compute.device=gpu compute.num_envs=16 "
        "logging=off run.steps=4 run.seed=1,2"
    )
    report = validator.prevalidate_command(command, repo_root=REPO_ROOT, max_compose_checks=16)
    assert report.ok
    assert report.sweep_cardinality == 2
    assert report.compose_checks_run == 2


def test_prevalidate_accepts_installed_runner_without_source_checkout_prefix():
    command = (
        "/task/.biomarl-workspace/.venv/bin/biomarl-train --multirun "
        "hydra/launcher=submitit_biomarl "
        "compute=slurm compute.device=gpu compute.num_envs=16 "
        "logging=off run.steps=4 run.seed=1,2"
    )
    report = validator.prevalidate_command(command, repo_root=REPO_ROOT, max_compose_checks=16)
    assert report.ok
    assert report.sweep_cardinality == 2
    parsed, errors = validator.parse_runner_command(command)
    assert not errors
    assert parsed is not None and parsed.runner_kind == "installed"


def test_prevalidate_rejects_unknown_training_override():
    command = (
        "uv run python scripts/runner.py --multirun "
        "hydra/launcher=submitit_biomarl "
        "logging=off ++training.not_a_field=1"
    )
    report = validator.prevalidate_command(command, repo_root=REPO_ROOT, max_compose_checks=16)
    assert not report.ok
    assert any("Unknown MAPPOConfig field override: not_a_field" in message for message in report.errors)
