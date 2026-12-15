# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Contracts shared by the Teloscope checkout, starter tour and compute handoff."""

from pathlib import Path
import os
import subprocess
import sys

import pytest
import yaml

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def test_workspace_installs_framework_and_all_task_packages():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    members = project["tool"]["uv"]["workspace"]["members"]
    packages = sorted(path.parent.relative_to(ROOT).as_posix()
                      for path in (ROOT / "tasks").glob("*/pyproject.toml"))
    assert sorted(members) == ["framework", *packages]


@pytest.mark.parametrize("name", ["tour", "hpc-launcher", "hpc-poller", "experimentor"])
def test_agent_entry_points_share_the_same_skill(name):
    source = ROOT / "framework/.agents/skills" / name / "SKILL.md"
    for directory in (".agents", ".claude"):
        assert (ROOT / directory / "skills" / name / "SKILL.md").samefile(source)
    metadata = yaml.safe_load(source.read_text().split("---", 2)[1])
    assert metadata["name"] == name
    assert metadata["description"]


def test_site_template_can_be_used_by_both_launcher_and_poller():
    from biomarl.utils.hpc import load_hpc_config
    from biomarl.hpc_launch_batch import load_remote_root_policy
    from scripts.check_run_registry_batch import _remote_user_from_host

    path = ROOT / "framework/configs/local_config.example.yaml"
    config = load_hpc_config(path)
    assert _remote_user_from_host(config.ssh_host)
    assert config.repo_dir.is_absolute()
    policy = load_remote_root_policy(config_path=path)
    assert policy.capsule_roots and policy.environment_roots and policy.output_roots


def test_slurm_example_needs_an_allocation_and_never_submits(tmp_path):
    script = ROOT / "scripts/first_gpu_job.sh"
    subprocess.run(["bash", "-n", script], check=True)
    env = dict(os.environ)
    env.pop("SLURM_JOB_ID", None)
    result = subprocess.run(["bash", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "SLURM_JOB_ID" in result.stderr
    assert not (tmp_path / "runs").exists()


def test_first_job_uses_gpu_environment_and_isolates_its_outputs(tmp_path):
    # Check job plumbing with a stand-in. No scheduler or actual GPU is needed.
    (tmp_path / "framework/examples/population_size").mkdir(parents=True)
    command = tmp_path / ".venv-gpu/bin/biomarl-example"
    command.parent.mkdir(parents=True)
    command.write_text(
        '#!/usr/bin/env bash\n'
        'echo "$*" >> args\n'
        'if [[ "$1" == train ]]; then echo "{}" > runner_summary.json; fi\n'
    )
    command.chmod(0o755)
    env = dict(os.environ, SLURM_JOB_ID="123", SLURM_SUBMIT_DIR=str(tmp_path))
    subprocess.run(["bash", ROOT / "scripts/first_gpu_job.sh"], env=env, check=True)
    log, = (tmp_path / "runs/first-gpu").glob("123.*/args")
    assert log.read_text().splitlines() == ["machine", "train population_size --gpu --updates 1"]
    assert not (tmp_path / "runner_summary.json").exists()
