# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Test each installed task separately so task-local test modules cannot shadow one another."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
for tests in sorted((root / "tasks").glob("*/tests")):
    print(tests.parent.name, flush=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests", *sys.argv[1:]],
                   cwd=tests.parent, check=True)
