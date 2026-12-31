# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
import re


CUDA_EXTRAS_BY_MAJOR = {"12": "cuda12", "13": "cuda13"}
DEFAULT_CUDA_EXTRA = "cuda13"
DEFAULT_PROJECT_ENV_NAME = ".venv"
PROJECT_ENV_NAME_BY_EXTRA = {
    None: DEFAULT_PROJECT_ENV_NAME,
    "cuda12": ".venv-cuda12",
    "cuda13": ".venv-cuda13",
}

_CPU_GPU_TYPES = {"", "cpu", "none", "null", "generic"}
_GPU_TYPE_TOKEN_TO_EXTRA = {
    "p100": "cuda12",
    "v100": "cuda12",
    "h100": "cuda13",
    "l40s": "cuda13",
    "h200": "cuda13",
}


def parse_cuda_extra_label(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().lower()
    if normalized in {"cuda12", "12"}:
        return "cuda12"
    if normalized in {"cuda13", "13"}:
        return "cuda13"
    return None


def detect_cuda_extra_from_text(text: str) -> str | None:
    match = re.search(r"CUDA Version:\s*([0-9]+)", text)
    if not match:
        return None
    major = match.group(1)
    return CUDA_EXTRAS_BY_MAJOR.get(major, DEFAULT_CUDA_EXTRA)


def project_env_path(project_root: Path, extra: str | None) -> Path:
    try:
        env_name = PROJECT_ENV_NAME_BY_EXTRA[extra]
    except KeyError as exc:  # pragma: no cover - defensive guard
        raise ValueError(f"Unsupported project environment extra: {extra!r}") from exc
    return project_root / env_name


def project_python_path(project_root: Path, extra: str | None) -> Path:
    return project_env_path(project_root, extra) / "bin" / "python"


def sync_targets_for_project(project_root: Path, *, all_envs: bool, extra: str | None) -> list[tuple[str | None, Path]]:
    if all_envs:
        return [
            (None, project_env_path(project_root, None)),
            ("cuda12", project_env_path(project_root, "cuda12")),
            ("cuda13", project_env_path(project_root, "cuda13")),
        ]
    return [(extra, project_env_path(project_root, None))]


def cuda_extra_for_gpu_type(gpu_type: str | None) -> str | None:
    normalized = (gpu_type or "").strip().lower()
    if normalized in _CPU_GPU_TYPES:
        return None
    for token, extra in _GPU_TYPE_TOKEN_TO_EXTRA.items():
        if token in normalized:
            return extra
    raise ValueError(
        "No CUDA environment mapping is configured for GPU type "
        f"{gpu_type!r}. Add it to biomarl.utils.project_env._GPU_TYPE_TOKEN_TO_EXTRA."
    )
