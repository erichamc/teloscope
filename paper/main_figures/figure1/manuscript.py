# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Figure 1 placement measurements in points from the top left of Fig1_v1.ai."""
from pathlib import Path

SIZE = (540, 355.4)
ROWS = [
    ("ABCDE", 13.3875, (4.4952, 130.4952, 268.6032, 351.8952, 436.1232)),
    ("FGH", 125.7675, (5.0712, 232.2312, 351.8112)),
    # M sits right of the Capacity and Target labels of L, which end near x = 424.
    # J stands clear of the heading of I, which ends near x = 100, and left of J's first ink at 112.
    ("IJKLM", 266.3595, (7.0752, 108.5, 208.5672, 307.3512, 427.5)),
]
# Panel placement pages omit the letters.
BOUNDS = {
    "A": (5, 20, 127, 113), "B": (134, 19, 269, 116),
    "C": (270, 18, 348, 112), "D": (356, 16, 430, 116),
    "E": (431, 18, 533, 133), "F": (15, 122, 232, 249),
    "G": (245, 126, 349, 252), "H": (352, 133, 534, 238),
    "I": (4, 254, 107, 355.4), "J": (107, 254, 208.9, 355.4),
    "K": (215, 266, 312.4, 355.4), "L": (312.4, 259, 425, 355.4),
    "M": (425, 260, 540, 355.4),
}
GROUPS = {"I_J": ("I", "J"), "K_L_M": ("K", "L", "M")}


def sources(parts):
    here = Path(__file__).resolve().parent
    def local(path, x, y, scale=1):
        return (here / (path + ".pdf"), x, y, scale)
    return {
        "A": [local("design_problem/design_problem", 6.059, 21.5)],
        "B": [local("turing/no_legend/turing_drawing_row", 136.292, 21.492, .979167)],
        "C": [local("workflow", 270, 18)],
        "D": [local("cell_ligands/cell_ligands", 357.600, 18)],
        "E": [local("control_policy/control_policy", 431.278, 18.917)],
        "F": [local("simulation_loop/simulation_loop", 16.350, 122.762, .99405)],
        "G": [local("policy_training/policy_training", 246.762, 127.180, .972)],
        "H": [local("training_scaling/parallel_simulations_and_cells", 352.561, 134.387)],
        "I": [(parts / "I.pdf", 4.464, 254.416, 1)],
        "J": [(parts / "J.pdf", 4.464, 254.416, 1)],
        "K": [local("population_size/training_reward", 214.996, 251.944)],
        "L": [local("population_size/training", 308.315, 251.946)],
        "M": [local("population_size/perturbations", 424.408, 251.944)],
    }


def generators(parts):
    return [
        ("figure1/design_problem/draw.py", "--insert-only"),
        ("figure1/turing/draw.py", "--no-legend"), ("figure1/workflow.py",),
        ("fig1_cell_ligands/draw.py",),
        ("fig1_control_policy/draw.py",), ("fig1_simulation_loop/draw.py",),
        ("figure1/policy_training/draw.py",), ("figure1/training_scaling/draw.py", "--pair"),
        ("figure1/population_size/draw.py",), ("figure1/population_size/training_reward.py",),
        ("figure1/population_size/schematics.py", "--manuscript-parts", parts),
    ]
