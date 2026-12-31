# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from biomarl.utils.cpu_job_tuning import (
    CPU_JOB_ENV_DEFAULTS,
    apply_cpu_job_env_defaults_from_argv,
    cpu_job_env_defaults,
    cpu_job_env_defaults_from_argv,
    should_enable_cpu_job_tuning,
)


def test_should_enable_cpu_job_tuning_requires_cpu_and_multiple_cpus() -> None:
    assert should_enable_cpu_job_tuning(
        compute_device="cpu",
        compute_profile=None,
        cpus_per_task=8,
    )
    assert should_enable_cpu_job_tuning(
        compute_device=None,
        compute_profile="cpu",
        cpus_per_task="4",
    )
    assert not should_enable_cpu_job_tuning(
        compute_device="cpu",
        compute_profile=None,
        cpus_per_task=1,
    )
    assert not should_enable_cpu_job_tuning(
        compute_device="gpu",
        compute_profile=None,
        cpus_per_task=8,
    )


def test_cpu_job_env_defaults_preserves_existing_values() -> None:
    updates = cpu_job_env_defaults(
        compute_device="cpu",
        compute_profile=None,
        cpus_per_task=8,
        existing_env={"OMP_NUM_THREADS": "7"},
    )
    assert updates == {
        "JAX_PLATFORMS": "cpu",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }


def test_cpu_job_env_defaults_from_argv_requires_cpu_override_and_slurm_cpu_count() -> None:
    env = {"SLURM_CPUS_PER_TASK": "8"}
    updates = cpu_job_env_defaults_from_argv(
        ["--multirun", "compute.device=cpu", "run.steps=24"],
        env=env,
    )
    assert updates == CPU_JOB_ENV_DEFAULTS

    no_updates = cpu_job_env_defaults_from_argv(
        ["--multirun", "compute.device=gpu", "run.steps=24"],
        env=env,
    )
    assert no_updates == {}

    single_cpu = cpu_job_env_defaults_from_argv(
        ["--multirun", "compute.profile=cpu", "run.steps=24"],
        env={"SLURM_CPUS_PER_TASK": "1"},
    )
    assert single_cpu == {}


def test_apply_cpu_job_env_defaults_from_argv_handles_prefixed_overrides() -> None:
    env: dict[str, str] = {"SLURM_CPUS_PER_TASK": "16"}
    updates = apply_cpu_job_env_defaults_from_argv(
        ["--multirun", "+compute.profile=cpu", "run.steps=24"],
        env=env,
    )

    assert updates == CPU_JOB_ENV_DEFAULTS
    assert env["JAX_PLATFORMS"] == "cpu"
    assert env["OMP_NUM_THREADS"] == "1"
