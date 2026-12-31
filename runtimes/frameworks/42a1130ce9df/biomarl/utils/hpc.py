# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Helpers for reading local HPC config and building transport commands."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import subprocess
import time
from typing import Any, Dict, Mapping, Sequence

import yaml


DEFAULT_LOCAL_CONFIG_PATH = Path("configs/local_config.yaml")


def _get_nested(cfg: Dict[str, Any], key: str) -> Any:
    cur: Any = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(key)
        cur = cur[part]
    return cur


def _resolve_remote_path(value: str, *, base_dir: PurePosixPath | None = None) -> PurePosixPath:
    path = PurePosixPath(value)
    if value.startswith("~/"):
        return path
    if path.is_absolute() or base_dir is None:
        return path
    return base_dir / path


@dataclass(frozen=True)
class HPCConfig:
    ssh_host: str
    repo_dir: PurePosixPath
    log_dir: PurePosixPath
    uv_bin: PurePosixPath
    raw: Dict[str, Any]
    config_path: Path


def load_local_config(config_path: str | Path = DEFAULT_LOCAL_CONFIG_PATH) -> Dict[str, Any]:
    path = Path(config_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    cfg = yaml.safe_load(path.read_text()) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} must deserialize to a mapping")
    return cfg


def get_local_config_value(
    key: str,
    *,
    config_path: str | Path = DEFAULT_LOCAL_CONFIG_PATH,
) -> Any:
    cfg = load_local_config(config_path)
    try:
        return _get_nested(cfg, key)
    except KeyError as exc:
        raise KeyError(f"Missing key: {exc.args[0]}") from exc


def load_hpc_config(config_path: str | Path = DEFAULT_LOCAL_CONFIG_PATH) -> HPCConfig:
    path = Path(config_path).expanduser()
    cfg = load_local_config(path)
    try:
        ssh_host = str(_get_nested(cfg, "hpc.ssh_host"))
        repo_dir_value = str(_get_nested(cfg, "hpc.repo_dir"))
        log_dir_value = str(_get_nested(cfg, "hpc.log_dir"))
        uv_bin_value = str(_get_nested(cfg, "hpc.uv_bin"))
    except KeyError as exc:
        raise KeyError(f"Missing key: {exc.args[0]}") from exc

    repo_dir = _resolve_remote_path(repo_dir_value)
    log_dir = _resolve_remote_path(log_dir_value, base_dir=repo_dir)
    uv_bin = _resolve_remote_path(uv_bin_value, base_dir=repo_dir)
    return HPCConfig(
        ssh_host=ssh_host,
        repo_dir=repo_dir,
        log_dir=log_dir,
        uv_bin=uv_bin,
        raw=cfg,
        config_path=path.resolve(),
    )


def build_ssh_command(
    remote_command: str,
    *,
    config_path: str | Path = DEFAULT_LOCAL_CONFIG_PATH,
) -> list[str]:
    cfg = load_hpc_config(config_path)
    return ["ssh", cfg.ssh_host, remote_command]


def build_scp_upload_command(
    local_path: str | Path,
    remote_path: str | Path,
    *,
    config_path: str | Path = DEFAULT_LOCAL_CONFIG_PATH,
) -> list[str]:
    cfg = load_hpc_config(config_path)
    return ["scp", str(local_path), f"{cfg.ssh_host}:{remote_path}"]


def build_scp_download_command(
    remote_path: str | Path,
    local_path: str | Path,
    *,
    config_path: str | Path = DEFAULT_LOCAL_CONFIG_PATH,
) -> list[str]:
    cfg = load_hpc_config(config_path)
    return ["scp", f"{cfg.ssh_host}:{remote_path}", str(local_path)]


def submit_sbatch_job(
    *,
    wrap_command: str,
    job_name: str,
    log_path: str | Path,
    partition: str = "expansion",
    cpus_per_task: int = 1,
    mem: str = "48GB",
    time_minutes: int = 500,
    runner: Any = subprocess.run,
) -> str:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "sbatch",
        "--parsable",
        f"--partition={partition}",
        f"--cpus-per-task={cpus_per_task}",
        f"--mem={mem}",
        f"--time={time_minutes}",
        f"--output={log_path}",
        f"--job-name={job_name}",
        "--wrap",
        wrap_command,
    ]
    result = runner(cmd, check=True, capture_output=True, text=True)
    return result.stdout.strip().split(";")[0]


def collect_slurm_job_states(
    job_ids: Sequence[str],
    *,
    runner: Any = subprocess.run,
) -> dict[str, str]:
    if not job_ids:
        return {}

    active_result = runner(
        ["squeue", "-h", "-o", "%A %T"],
        check=True,
        capture_output=True,
        text=True,
    )
    active: dict[str, str] = {}
    for line in active_result.stdout.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2 and parts[0] in job_ids:
            active[parts[0]] = parts[1]

    pending = [job_id for job_id in job_ids if job_id not in active]
    terminal: dict[str, str] = {}
    if pending:
        sacct_result = runner(
            ["sacct", "-n", "-P", "--format=JobIDRaw,State", "-j", ",".join(pending)],
            check=True,
            capture_output=True,
            text=True,
        )
        for line in sacct_result.stdout.splitlines():
            parts = line.split("|")
            if len(parts) != 2:
                continue
            job_id, state = parts
            if "." in job_id or job_id not in pending:
                continue
            terminal[job_id] = state
    return {**active, **terminal}


def poll_slurm_job_states(
    job_ids: Sequence[str],
    *,
    interval_seconds: int = 60,
    runner: Any = subprocess.run,
    sleep: Any = time.sleep,
    active_states: Sequence[str] = ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING"),
    failure_prefixes: Sequence[str] = ("FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "NODE_FAIL"),
) -> dict[str, str]:
    pending = set(job_ids)
    final_states: dict[str, str] = {}
    while pending:
        states = collect_slurm_job_states(sorted(pending), runner=runner)
        finished: list[str] = []
        for job_id in pending:
            state = states.get(job_id, "UNKNOWN")
            final_states[job_id] = state
            if state.startswith("COMPLETED"):
                finished.append(job_id)
            elif state in active_states:
                continue
            elif any(state.startswith(prefix) for prefix in failure_prefixes):
                raise RuntimeError(f"Job {job_id} ended in state {state}")
            else:
                raise RuntimeError(f"Job {job_id} ended in unexpected state {state}")
        for job_id in finished:
            pending.remove(job_id)
        if pending:
            sleep(interval_seconds)
    return final_states
