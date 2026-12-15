# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build Figure 4 from the survey rollout selection and mechanism drawings."""
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    repo = here.parents[2]
    script = repo / "paper/supplement_analyses/survey_mechanisms/survey_figure.py"
    env = {**os.environ, "TELOSCOPE_EXPERIMENTS": str(here.parents[2])}
    subprocess.run([sys.executable, script, "--manuscript-dir", here], env=env, check=True)
