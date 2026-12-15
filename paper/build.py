# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build one or more paper figures from this checkout, or the full set by default."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

PAPER = Path(__file__).resolve().parent
SUPPLEMENT = "supplement_analyses"
FIGURES = {
    "1": ("main_figures/build_manuscript.py", "1"),
    "2": ("main_figures/figure2/generate.py", "--assemble"),
    "3": ("main_figures/build_manuscript.py", "3"),
    "4": ("main_figures/build_manuscript.py", "4"),
    "environment": (f"{SUPPLEMENT}/s_environment/generate.py",),
    "sizecontrol": (f"{SUPPLEMENT}/s_sizecontrol/generate.py",),
    "ratio": (f"{SUPPLEMENT}/s_ratio/generate.py",),
    "spatial_optimization": (f"{SUPPLEMENT}/s_spatial_optimization/draw.py",),
    "bud": (f"{SUPPLEMENT}/s_bud/generate.py",),
    "survey_configs": (f"{SUPPLEMENT}/s_survey_configs/generate.py",),
    "survey_rollouts": (f"{SUPPLEMENT}/s_survey_rollouts/generate.py",),
    "mechanisms": (f"{SUPPLEMENT}/survey_mechanisms/generate.py",),
    "supplement": (f"{SUPPLEMENT}/assemble_supplement.py",),
}


def run(script, *args):
    print("Building", script, *args, flush=True)
    subprocess.run([sys.executable, PAPER / script, *args], cwd=PAPER.parent, check=True,
                   env=dict(os.environ, MPLBACKEND="Agg", PYTHONPATH="", WANDB_MODE="disabled"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", help=", ".join(FIGURES))
    names = parser.parse_args().figures or list(FIGURES)
    unknown = set(names) - FIGURES.keys()
    if unknown:
        parser.error(f"Unknown figures: {sorted(unknown)}")
    for name in names:
        if name == "survey_rollouts":
            run(f"{SUPPLEMENT}/s_survey_rollouts/render_films.py")
        run(*FIGURES[name])


if __name__ == "__main__":
    main()
