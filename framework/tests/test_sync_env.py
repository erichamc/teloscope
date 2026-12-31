# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from scripts import sync_env


def test_build_sync_commands_uses_default_project_env_for_single_sync(monkeypatch) -> None:
    monkeypatch.setattr(sync_env, "_select_cuda_extra", lambda argv: "cuda13")

    commands = sync_env._build_sync_commands(["sync_env.py"])

    assert commands == [
        (
            sync_env.PROJECT_ROOT / ".venv",
            ["uv", "sync", "--extra", "cuda13"],
        )
    ]


def test_build_sync_commands_builds_cpu_and_cuda_variants_for_all_envs() -> None:
    commands = sync_env._build_sync_commands(["sync_env.py", "--all-envs"])

    assert commands == [
        (
            sync_env.PROJECT_ROOT / ".venv",
            ["uv", "sync"],
        ),
        (
            sync_env.PROJECT_ROOT / ".venv-cuda12",
            ["uv", "sync", "--extra", "cuda12"],
        ),
        (
            sync_env.PROJECT_ROOT / ".venv-cuda13",
            ["uv", "sync", "--extra", "cuda13"],
        ),
    ]


def test_build_sync_commands_rejects_force_flags_with_all_envs() -> None:
    try:
        sync_env._build_sync_commands(["sync_env.py", "--all-envs", "--force-cuda=13"])
    except ValueError as exc:
        message = str(exc)
    else:  # pragma: no cover - defensive guard
        raise AssertionError("Expected --all-envs with force flags to raise ValueError")

    assert "--all-envs cannot be combined with force flags" in message
