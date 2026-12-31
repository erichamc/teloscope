# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Helpers for conditional CPU HPC runtime tuning.

These utilities are intentionally lightweight so they can be imported before
JAX without pulling in the training stack.
"""

from __future__ import annotations

import os
from typing import Mapping, MutableMapping, Sequence


CPU_JOB_ENV_DEFAULTS: dict[str, str] = {
    "JAX_PLATFORMS": "cpu",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def _normalize_token(value: object | None) -> str | None:
    if value is None:
        return None
    token = str(value).strip().lower()
    return token or None


def _parse_optional_int(value: object | None) -> int | None:
    if value is None:
        return None
    token = str(value).strip()
    if not token:
        return None
    try:
        return int(token)
    except ValueError:
        return None


def _extract_override_map(argv: Sequence[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for token in argv:
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        key = key.lstrip("+").strip()
        if not key:
            continue
        overrides[key] = value.strip()
    return overrides


def should_enable_cpu_job_tuning(
    *,
    compute_device: object | None,
    compute_profile: object | None,
    cpus_per_task: object | None,
) -> bool:
    """Return whether CPU-job runtime tuning should be enabled."""
    cpus = _parse_optional_int(cpus_per_task)
    if cpus is None or cpus <= 1:
        return False
    return (
        _normalize_token(compute_device) == "cpu"
        or _normalize_token(compute_profile) == "cpu"
    )


def cpu_job_env_defaults(
    *,
    compute_device: object | None,
    compute_profile: object | None,
    cpus_per_task: object | None,
    existing_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return env defaults for tuned CPU jobs, preserving explicit overrides."""
    env = os.environ if existing_env is None else existing_env
    if not should_enable_cpu_job_tuning(
        compute_device=compute_device,
        compute_profile=compute_profile,
        cpus_per_task=cpus_per_task,
    ):
        return {}
    return {
        key: value
        for key, value in CPU_JOB_ENV_DEFAULTS.items()
        if not env.get(key)
    }


def cpu_job_env_defaults_from_argv(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Resolve conditional CPU-job env defaults from CLI overrides plus env."""
    env_map = os.environ if env is None else env
    overrides = _extract_override_map(argv)
    return cpu_job_env_defaults(
        compute_device=overrides.get("compute.device"),
        compute_profile=overrides.get("compute.profile"),
        cpus_per_task=env_map.get("SLURM_CPUS_PER_TASK"),
        existing_env=env_map,
    )


def apply_cpu_job_env_defaults_from_argv(
    argv: Sequence[str],
    *,
    env: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Apply conditional CPU-job env defaults to a mutable environment mapping."""
    target_env = os.environ if env is None else env
    updates = cpu_job_env_defaults_from_argv(argv, env=target_env)
    for key, value in updates.items():
        target_env.setdefault(key, value)
    return updates
