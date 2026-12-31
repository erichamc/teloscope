# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Lightweight Hydra entrypoint for BioMARL training submissions.

This module is intentionally safe to import on a scheduler login node.  Hydra
and its launcher plugins compose and expand jobs here; the JAX-heavy training
runtime is imported only after Hydra invokes the task on a worker.
"""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import traceback
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from biomarl.utils.cpu_job_tuning import cpu_job_env_defaults


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _verify_worker_inputs() -> None:
    """Recheck controller-verified files at the worker execution boundary."""
    for path_key, digest_key, label in (
        ("BIOMARL_CAPSULE_MANIFEST", "BIOMARL_CAPSULE_DIGEST", "capsule manifest"),
        ("BIOMARL_CONFIG_PATH", "BIOMARL_CONFIG_DIGEST", "resolved config"),
    ):
        path_value = os.environ.get(path_key)
        expected = os.environ.get(digest_key)
        if not path_value and not expected:
            continue
        if not path_value or not expected:
            raise RuntimeError(f"Incomplete {label} provenance environment.")
        path = Path(path_value).expanduser().resolve()
        observed = _digest_file(path)
        if observed != expected:
            raise RuntimeError(
                f"{label.capitalize()} changed after controller verification: "
                f"expected {expected}, observed {observed}."
            )


def _scheduler_job_record() -> dict[str, Any]:
    """Return the small scheduler/Hydra identity used by registry polling."""
    job_num: int | str | None = None
    try:
        job_num = HydraConfig.get().job.num
    except Exception:
        pass
    return {
        "hydra_job_num": job_num,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    }


def run_training_task(cfg: DictConfig) -> dict[str, Any]:
    """Execute one composed Hydra job and leave poller-readable evidence."""
    _verify_worker_inputs()
    compute_device = OmegaConf.select(cfg, "compute.device")
    compute_profile = OmegaConf.select(cfg, "compute.profile")
    for key, value in cpu_job_env_defaults(
        compute_device=compute_device,
        compute_profile=compute_profile,
        cpus_per_task=os.environ.get("SLURM_CPUS_PER_TASK"),
    ).items():
        os.environ.setdefault(key, value)
    executed_config = OmegaConf.to_container(cfg, resolve=True, enum_to_str=True)
    os.environ["BIOMARL_EXECUTED_CONFIG_DIGEST"] = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                executed_config, sort_keys=True, separators=(",", ":"), default=str
            ).encode("utf-8")
        ).hexdigest()
    )
    run_dir = Path.cwd()
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "bm_runner.log"
    job_record = _scheduler_job_record()
    (run_dir / "runner_job.json").write_text(
        json.dumps(job_record, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": "worker_started", **job_record}, sort_keys=True))
        handle.write("\n")

    try:
        # Importing biomarl.runner initializes JAX and the training stack.  Keep
        # this import inside the Hydra task so the login-node submitter remains
        # lightweight.
        from biomarl.runner import run_experiment

        result = run_experiment(cfg)
    except BaseException:
        with log_path.open("a", encoding="utf-8") as handle:
            traceback.print_exc(file=handle)
        raise

    summary_path = run_dir / "runner_summary.json"
    summary_path.write_text(
        json.dumps({**result, **job_record}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": "worker_completed", **job_record}, sort_keys=True))
        handle.write("\n")
    print(f"Saved training artifact to {result['artifact_dir']}")
    print(f"Wrote run summary to {summary_path}")
    return result


@hydra.main(version_base=None, config_path="conf", config_name="runner")
def hydra_main(cfg: DictConfig) -> None:
    run_training_task(cfg)


if __name__ == "__main__":  # pragma: no cover
    hydra_main()
