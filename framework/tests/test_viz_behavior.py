# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from biomarl.viz import behavior


def test_transition_schematic_node_positions_single_center():
    positions = behavior.transition_schematic_node_positions(("SC",))
    assert set(positions.keys()) == {"SC"}
    np.testing.assert_allclose(positions["SC"], np.array([0.0, 0.0]), atol=1e-8)


def test_transition_schematic_node_positions_two_horizontal():
    positions = behavior.transition_schematic_node_positions(("A", "B"), radius=2.0)
    np.testing.assert_allclose(positions["A"], np.array([-2.0, 0.0]), atol=1e-8)
    np.testing.assert_allclose(positions["B"], np.array([2.0, 0.0]), atol=1e-8)


def test_transition_schematic_node_positions_three_anchor_first_on_left():
    positions = behavior.transition_schematic_node_positions(("SC", "A", "B"), radius=1.0)
    xs = {name: pos[0] for name, pos in positions.items()}
    assert xs["SC"] == pytest.approx(min(xs.values()))
    assert positions["SC"][1] == pytest.approx(0.0, abs=1e-8)
    radii = [np.linalg.norm(pos) for pos in positions.values()]
    assert max(radii) - min(radii) < 1e-8


def test_transition_schematic_node_positions_four_have_equal_angle_spacing():
    node_order = ("A", "B", "C", "D")
    positions = behavior.transition_schematic_node_positions(node_order, radius=1.0)
    angles = sorted((math.atan2(pos[1], pos[0]) + 2.0 * math.pi) % (2.0 * math.pi) for pos in positions.values())
    wrapped = angles + [angles[0] + 2.0 * math.pi]
    diffs = np.diff(wrapped)
    np.testing.assert_allclose(diffs, np.full(4, math.pi / 2.0), atol=1e-8)


def test_transition_schematic_death_center_points_outward():
    positions = behavior.transition_schematic_node_positions(("SC", "A", "B"), radius=1.0)
    centroid = behavior.transition_schematic_centroid(positions)
    for position in positions.values():
        outward = behavior.transition_schematic_outward_unit(position, centroid)
        death_center = behavior.transition_schematic_death_center(
            position,
            centroid,
            node_radius=0.2,
            death_gap=0.3,
        )
        delta = death_center - position
        assert float(np.dot(delta, outward)) > 0.0


def test_transition_schematic_self_loop_points_are_oriented_outward():
    positions = behavior.transition_schematic_node_positions(("SC", "A", "B"), radius=1.0)
    centroid = behavior.transition_schematic_centroid(positions)
    position = positions["A"]
    start, end = behavior.transition_schematic_self_loop_points(
        position,
        centroid,
        node_radius=0.2,
    )
    midpoint = 0.5 * (start + end)
    outward = behavior.transition_schematic_outward_unit(position, centroid)
    assert float(np.dot(midpoint - position, outward)) > 0.0
    assert not np.allclose(start, end)


def test_transition_schematic_self_and_death_anchors_are_on_opposite_sides():
    positions = behavior.transition_schematic_node_positions(("SC", "A", "B"), radius=1.0)
    centroid = behavior.transition_schematic_centroid(positions)
    position = positions["B"]
    outward = behavior.transition_schematic_outward_unit(position, centroid)
    tangent = np.array([-outward[1], outward[0]])

    self_anchor = behavior.transition_schematic_offset_anchor(
        position,
        centroid,
        node_radius=0.2,
        angle_offset=0.55,
    )
    death_anchor = behavior.transition_schematic_offset_anchor(
        position,
        centroid,
        node_radius=0.2,
        angle_offset=-0.55,
    )
    self_signed = float(np.dot(self_anchor - position, tangent))
    death_signed = float(np.dot(death_anchor - position, tangent))
    assert self_signed * death_signed < 0.0


def test_transition_schematic_edge_curvature_changes_by_direction():
    node_order = ("SC", "A", "B", "C")
    forward = behavior.transition_schematic_edge_curvature(node_order, "SC", "A")
    reverse = behavior.transition_schematic_edge_curvature(node_order, "A", "SC")
    assert forward == pytest.approx(-reverse)
    assert forward != 0.0


def test_transition_schematic_net_edges_collapse_to_single_direction():
    net = behavior.transition_schematic_net_edges(
        ("SC", "A", "B"),
        {
            ("SC", "SC"): 0.4,
            ("A", "A"): 0.5,
            ("B", "B"): 0.6,
            ("SC", "A"): 0.3,
            ("A", "SC"): 0.1,
            ("SC", "B"): 0.2,
            ("B", "SC"): 0.35,
            ("A", "B"): 0.4,
            ("B", "A"): 0.4,
        },
    )
    assert net[("SC", "SC")] == pytest.approx(0.4)
    assert net[("A", "A")] == pytest.approx(0.5)
    assert net[("B", "B")] == pytest.approx(0.6)
    assert net[("SC", "A")] == pytest.approx(0.2)
    assert ("A", "SC") not in net
    assert net[("B", "SC")] == pytest.approx(0.15)
    assert ("SC", "B") not in net
    assert ("A", "B") not in net
    assert ("B", "A") not in net


def test_render_transition_schematic_smoke():
    fig, ax = plt.subplots(1, 1, figsize=(4, 3))
    try:
        behavior.transition_schematic(
            ax,
            ("SC", "A", "B"),
            {
                ("SC", "SC"): 0.4,
                ("SC", "A"): 0.2,
                ("SC", "B"): 0.1,
                ("A", "SC"): 0.3,
                ("A", "A"): 0.5,
                ("A", "B"): 0.1,
                ("B", "SC"): 0.25,
                ("B", "A"): 0.15,
                ("B", "B"): 0.45,
            },
            {"SC": 0.05, "A": 0.08, "B": 0.07},
            title="secA = 0",
        )
        assert len(ax.patches) >= 9
        assert len(ax.texts) >= 3
    finally:
        plt.close(fig)
