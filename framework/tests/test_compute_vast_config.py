# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from omegaconf import OmegaConf

from scripts.runner import _convert_compute_section


def test_convert_compute_section_includes_vast():
    compute_cfg = OmegaConf.create(
        {
            "device": "gpu",
            "num_envs": 4,
            "slurm": None,
            "vast": {
                "gpu_type": "A100",
                "min_gpu_mem_gb": 40,
                "max_price_per_hour": 3.5,
                "jobs_per_instance": 2,
                "output": {
                    "mode": "wandb+rsync",
                    "local_wandb_dir": "wandb",
                    "remote_wandb_dir": "/workspace/biomarl/wandb",
                },
            },
        }
    )
    compute = _convert_compute_section(compute_cfg)
    assert compute.vast is not None
    assert compute.vast.gpu_type == "A100"
    assert compute.vast.min_gpu_mem_gb == 40
    assert compute.vast.max_price_per_hour == 3.5
    assert compute.vast.jobs_per_instance == 2
    assert compute.vast.output.local_wandb_dir == "wandb"
