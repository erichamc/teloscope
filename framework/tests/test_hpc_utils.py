# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path, PurePosixPath

import pytest

from biomarl.utils.hpc import (
    build_scp_download_command,
    build_scp_upload_command,
    build_ssh_command,
    get_local_config_value,
    load_hpc_config,
)


@pytest.fixture
def local_config_path(tmp_path: Path) -> Path:
    path = tmp_path / "local_config.yaml"
    path.write_text(
        "hpc:\n"
        "  ssh_host: user@login.example.edu\n"
        "  repo_dir: /cluster/projects/example/user/src/biomarl\n"
        "  log_dir: logs\n"
        "  uv_bin: /home/user/.local/bin/uv\n"
    )
    return path


def test_get_local_config_value_reads_nested_keys(local_config_path: Path):
    assert get_local_config_value("hpc.ssh_host", config_path=local_config_path) == "user@login.example.edu"


def test_load_hpc_config_resolves_remote_paths(local_config_path: Path):
    cfg = load_hpc_config(local_config_path)

    assert cfg.ssh_host == "user@login.example.edu"
    assert cfg.repo_dir == PurePosixPath("/cluster/projects/example/user/src/biomarl")
    assert cfg.log_dir == PurePosixPath("/cluster/projects/example/user/src/biomarl/logs")
    assert cfg.uv_bin == PurePosixPath("/home/user/.local/bin/uv")


def test_transport_command_builders_use_local_config(local_config_path: Path):
    assert build_ssh_command("pwd", config_path=local_config_path) == [
        "ssh",
        "user@login.example.edu",
        "pwd",
    ]
    assert build_scp_upload_command("local.txt", "/remote/file.txt", config_path=local_config_path) == [
        "scp",
        "local.txt",
        "user@login.example.edu:/remote/file.txt",
    ]
    assert build_scp_download_command("/remote/file.txt", "local.txt", config_path=local_config_path) == [
        "scp",
        "user@login.example.edu:/remote/file.txt",
        "local.txt",
    ]


def test_missing_local_config_key_raises_clear_error(local_config_path: Path):
    with pytest.raises(KeyError, match="Missing key: hpc.missing"):
        get_local_config_value("hpc.missing", config_path=local_config_path)
