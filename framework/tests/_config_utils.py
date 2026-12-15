# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from biomarl.config.schemas import ExperimentCfg
from biomarl.utils.validate import validate_experiment_file


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "experiment"
FIXTURE_CONFIG_DIR = Path(__file__).resolve().parent / "fixtures" / "experiment_configs"


def load_experiment_cfg(cfg_name: str) -> ExperimentCfg:
    cfg_path = CONFIG_DIR / cfg_name
    if not cfg_path.is_file():
        cfg_path = FIXTURE_CONFIG_DIR / cfg_name
    return validate_experiment_file(cfg_path)
