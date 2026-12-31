# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Constants of the revised rule for Synchronized oscillation, fitted to the probed responses of the trained policy.

    python refinements/aligned_synchronized_oscillation_fit.py

reads analysis_outputs/survey_mechanism_pages/105/probe.npz (written by pages/tools/sim.py with
pages/analysis/study_synchronized_oscillation.py --probe): the trained policy's mean action on 2,000 recorded cell states with
sensed A and D replaced over a 15 by 14 grid. Each closed form is fitted by least squares, with grid points
weighted by how often the recorded states visit them. The rule in aligned_synchronized_oscillation.py uses the rounded values.
Nothing here reads a simulated tissue or a task score.
"""
import os
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

ROOT = Path(os.environ.get("BIOMARL_CHECKOUT", Path(__file__).resolve().parents[5] / "biomarl"))   # folder of the hourly replays (not included)
PROBE = ROOT / "analysis_outputs/survey_mechanism_pages/105/probe.npz"
SWITCH = 1.42
FORMS = {   # name: (action head, closed form, start, lower bounds, upper bounds, values used in the rule)
    "D synthesis = P s[k (A - a) - m (D - 1.42)]":
        (7, lambda p, a, d: p[0]*expit(p[1]*(a - p[2]) - p[3]*(d - SWITCH)), [.7, 1, 5, 3], [0, 0, 0, 0], [1, 9, 9, 30],
         [.75, .9, 6.6, 4.6]),
    "D release = 0.85 s[k (A - a)], ceiling set to the largest probed release":
        (15, lambda p, a, d: .85*expit(p[0]*(a - p[1])), [1, 5], [0, 0], [9, 9], [.9, 5.1]),
    "D uptake = E s[k (a - A)]":
        (19, lambda p, a, d: p[0]*expit(p[1]*(p[2] - a)), [.6, 4, 2.2], [0, 0, 0], [1, 9, 9], [.62, 3., 2.2]),
}


def main():
    z = np.load(PROBE)
    grid_a, grid_d, surface = z["surface_A"], z["surface_D"], z["neural_by_AD"]
    a, d = np.meshgrid(grid_a, grid_d, indexing="ij")
    edges = lambda g: np.r_[g - (g[1] - g[0])/2, g[-1] + (g[1] - g[0])/2]
    visits, _, _ = np.histogram2d(z["natural_A"], z["natural_D"], bins=[edges(grid_a), edges(grid_d)])
    share = visits/visits.sum()
    weight = np.sqrt(share + .002)          # a small floor keeps unvisited grid points in the fit
    for name, (head, form, start, low, high, used) in FORMS.items():
        target = surface[:, :, head]
        fit = least_squares(lambda p: ((form(p, a, d) - target)*weight).ravel(), start, bounds=(low, high)).x
        error = lambda p: float(np.sqrt((share*(form(p, a, d) - target)**2).sum()))
        print(f"{name}\n  fitted {np.round(fit, 3)} (rms {error(fit):.3f})   used {used} (rms {error(used):.3f})")
    print(f"D store loss: mean over visited grid points {float((share*surface[:, :, 11]).sum()):.3f}, used 0.2")
    print(f"largest probed D release {surface[:, :, 15].max():.2f}")


if __name__ == "__main__":
    main()
