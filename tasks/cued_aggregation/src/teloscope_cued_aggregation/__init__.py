# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Teloscope Cued aggregation package."""
from .rewards import TASK_KIND, TASK_PROVIDER, reward_provider
__all__ = ["TASK_KIND", "TASK_PROVIDER", "reward_provider"]
