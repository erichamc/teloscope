#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Synchronize one or more uv project environments from the shared lockfile."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from biomarl.utils.project_env import (
    DEFAULT_CUDA_EXTRA,
    detect_cuda_extra_from_text,
    parse_cuda_extra_label,
    sync_targets_for_project,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_ALL_ENVS_FLAG = "--all-envs"


@lru_cache(maxsize=1)
def _detect_cuda_extra() -> str | None:
    """Inspect `nvidia-smi` output and map the CUDA version to a JAX extra."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None

    try:
        result = subprocess.run(
            [nvidia_smi],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    return detect_cuda_extra_from_text(result.stdout)


def _cli_override(argv: Sequence[str]) -> str | None | bool:
    if "--force-cpu" in argv:
        return False

    for arg in argv:
        if arg == "--force-cuda":
            return _detect_cuda_extra() or DEFAULT_CUDA_EXTRA
        if arg.startswith("--force-cuda="):
            forced = parse_cuda_extra_label(arg.split("=", 1)[1])
            return forced or DEFAULT_CUDA_EXTRA

    return None


def _env_override() -> str | None | bool:
    value = os.getenv("BIOMARL_FORCE_CUDA")
    if value is None:
        return None

    normalized = value.strip().lower()
    if normalized in {"0", "false", "no", "off", "cpu"}:
        return False
    if normalized in {"1", "true", "yes", "on"}:
        return _detect_cuda_extra() or DEFAULT_CUDA_EXTRA

    mapped = parse_cuda_extra_label(normalized)
    if mapped:
        return mapped
    if normalized == "auto":
        return _detect_cuda_extra()

    # Allow specifying a raw extra name for advanced cases.
    return value.strip() or None


def _select_cuda_extra(argv: Sequence[str]) -> str | None:
    cli_override = _cli_override(argv)
    if cli_override is False:
        return None
    if isinstance(cli_override, str):
        return cli_override

    env_override = _env_override()
    if env_override is False:
        return None
    if isinstance(env_override, str):
        return env_override

    return _detect_cuda_extra()


def _clean_args(argv: Sequence[str]) -> list[str]:
    """Strip internal flags before forwarding arguments to `uv sync`."""
    cleaned: list[str] = []
    for arg in argv[1:]:
        if arg in {"--force-cpu", "--dry-run", _ALL_ENVS_FLAG}:
            continue
        if arg.startswith("--force-cuda"):
            continue
        cleaned.append(arg)
    return cleaned


def _build_uv_command(argv: Sequence[str], *, extra: str | None) -> list[str]:
    command = ["uv", "sync"]
    if extra:
        command.extend(["--extra", extra])
    command.extend(_clean_args(argv))
    return command


def _build_sync_commands(argv: Sequence[str]) -> list[tuple[Path, list[str]]]:
    all_envs = _ALL_ENVS_FLAG in argv
    if all_envs and any(
        arg == "--force-cpu" or arg.startswith("--force-cuda") for arg in argv[1:]
    ):
        raise ValueError(f"{_ALL_ENVS_FLAG} cannot be combined with force flags.")

    selected_extra = None if all_envs else _select_cuda_extra(argv)
    targets = sync_targets_for_project(
        PROJECT_ROOT,
        all_envs=all_envs,
        extra=selected_extra,
    )
    return [
        (env_path, _build_uv_command(argv, extra=extra))
        for extra, env_path in targets
    ]


def _command_display(env_path: Path, command: Sequence[str]) -> str:
    return " ".join([f"UV_PROJECT_ENVIRONMENT={env_path}", *command])


def main(argv: Sequence[str]) -> int:
    try:
        commands = _build_sync_commands(argv)
    except Exception as exc:  # pragma: no cover
        print(f"Failed to prepare uv command: {exc}", file=sys.stderr)
        return 1

    if "--dry-run" in argv:
        for env_path, command in commands:
            print(_command_display(env_path, command))
        return 0

    for env_path, command in commands:
        env = os.environ.copy()
        env["UV_PROJECT_ENVIRONMENT"] = str(env_path)
        print(_command_display(env_path, command))
        try:
            exit_code = subprocess.call(command, cwd=PROJECT_ROOT, env=env)
        except OSError as exc:  # pragma: no cover
            print(f"Failed to execute {' '.join(command)}: {exc}", file=sys.stderr)
            return 1
        if exit_code != 0:
            return exit_code
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv))
