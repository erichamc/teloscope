# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Bounded canonical-reconstruction smoke executed inside a captured runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import jax
from omegaconf import OmegaConf
import yaml

from biomarl.config.runner_validation import validate_runner_config
from biomarl.envs.adapter.marl_env import BioMAREnv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-root", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    task = Path(args.task_root).expanduser().resolve()
    source = task / "src"
    if source.is_dir() and str(source) not in sys.path:
        sys.path.insert(0, str(source))
    config_path = Path(args.config).expanduser().resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    validation = validate_runner_config(OmegaConf.create(raw), base_dir=task)
    env = BioMAREnv(validation.experiment)
    observation, _state = env.reset(jax.random.PRNGKey(0))
    print(
        json.dumps(
            {
                "status": "passed",
                "types": list(validation.experiment.types),
                "observation_types": sorted(observation),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
