#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compatibility shim for the packaged BioMARL HPC launch controller."""

from __future__ import annotations

import sys

from biomarl import hpc_launch_batch as _implementation


if __name__ == "__main__":
    raise SystemExit(_implementation.main())

# Preserve historical ``from scripts import hpc_launch_batch`` callers while
# ensuring monkeypatches and module globals address the packaged implementation.
sys.modules[__name__] = _implementation
