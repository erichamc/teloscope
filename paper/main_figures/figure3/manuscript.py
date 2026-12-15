# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Figure 3 placement measurements in points from the top left of Fig3_1.ai."""
from pathlib import Path

SIZE = (540, 434.138)
ROWS = [
    ("A", 14.4638, (4.2285,)),
    ("BCD", 100.9598, (4.1216, 160.6103, 311.0171)),
    ("EF", 242.2358, (4.4542, 235.4811)),
    ("GHIJ", 332.9798, (3.8009, 172.3938, 250.6857, 373.0709)),
]
BOUNDS = {
    "A": (11, 5, 524, 90),
    "B": (8, 98, 159.5, 198), "C": (165, 98, 313, 198),
    "B_C_reward": (8, 198, 319.9, 228),
    "D": (324, 101, 531, 239),
    "E": (11, 243, 230, 318), "F": (245, 243, 535, 329),
    "G": (10, 333, 174, 433), "H": (178, 334, 257.5, 434.138),
    "I": (258.055, 329.998, 373.555, 431.136), "J": (377, 335, 538, 434.138),
}
GROUPS = {"B_C": ("B", "C", "B_C_reward"), "E_F": ("E", "F")}
FOUR_INPUT = (Path("../supplement_analyses/protuberance_formation/mechanism")
              / "secad-move-train2/evidence/seca-growth-response/four_input")


def sources(parts):
    base = Path(__file__).resolve().parents[1]
    def local(path, x, y):
        return (base / (str(path) + ".pdf"), x, y, 1)
    return {
        "A": [local("fig3a_spatial_mechanics/fig3a_spatial_mechanics", 11.999, 6.321)],
        "B": [(parts / "B.pdf", 7.792, 95.626, 1)],
        "C": [(parts / "C.pdf", 7.792, 95.626, 1)],
        "B_C_reward": [(parts / "reward.pdf", 7.792, 95.626, 1)],
        "D": [local("fig3d_contact_v01_rollout/fig3d_tall_world_trial", 325.436, 101.992)],
        "E": [(parts / "E.pdf", 11.999, 242.510, 1)],
        "F": [(parts / "F.pdf", 11.999, 242.510, 1)],
        "G": [local("protrusion_mechanism/maturing_stalk_turnover", 11.735, 332.754)],
        "H": [local(FOUR_INPUT / "edge_vs_linking_death", 179.416, 334.979)],
        "I": [local(FOUR_INPUT / "seca_checkpoint_death_density", 258.091, 330.753)],
        "J": [local("protrusion_mechanism/lattice_neighborhoods_and_contours", 378.795, 335.980)],
    }


def generators(parts):
    return [
        ("fig3a_spatial_mechanics/draw_schematics.py",),
        ("figure1/protrusion/draw.py", "--protrusion", "--manuscript-parts", parts),
        ("fig3d_contact_v01_rollout/make_panel.py", "--tall-world", "--frames-only"),
        ("protrusion_mechanism/draw.py", "--manuscript-parts", parts, "--panel",
         "maturing_stalk_turnover", "lattice_neighborhoods_and_contours"),
        (FOUR_INPUT / "plot_edge_link_death.py",),
        (FOUR_INPUT / "plot_seca_natural_death_density.py", "--checkpoint"),
    ]
