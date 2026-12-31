# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Semantic checks for the symbols used in manuscript configuration panels."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.textpath import TextPath, TextToPath
import pytest

from biomarl.viz import task_diagram as d


def test_shared_field_set_and_ligands_have_local_labels():
    fig, ax = plt.subplots()
    try:
        fields = ("secA", "secB", "secC", "secD")
        d.secreted_signals(ax, (48, 25), fields)
        assert [mark.get_marker() for mark in ax.lines] == [d.SIGNALS[f].marker for f in fields]

        centers = [(28, 74), (68, 74)]
        sites = [(c, 10, ("surfA", "surfB", "surfC")) for c in centers]
        d.surface_ligands(ax, sites, label_xy=(48, 102))
        release = [((x, 62), end) for (x, _), end in zip(centers, [(42, 31), (54, 31)])]
        d.action(ax, "Secrete", release, label_xy=(48, 51))
        assert [p.get_gid() for p in ax.patches] == ["head", "shaft"]*2
        assert [(t.get_text(), t.get_fontstyle()) for t in ax.texts] == [
            ("Four secreted signals", "normal"),
            ("Three surface ligands on each type", "normal"),
            ("Secrete", "italic"),
        ]
    finally:
        plt.close(fig)


def test_field_exchange_centers_each_producers_arrows(monkeypatch):
    fig, ax = plt.subplots()
    shafts = []
    monkeypatch.setattr(d, "link", lambda ax, start, end: shafts.append((start, end)))
    try:
        d.field_exchange(ax, [((40, 60), (45, 35), ["secA", "secB"]),
                              ((80, 60), (75, 35), [])],
                         released=["secB"], label_xy=(63, 48))
        assert shafts == [
            ((42.5, 60), (47.5, 35)),  # release to the right of the paired path
            ((80, 60), (75, 35)),      # release alone stays centered
            ((42.5, 35), (37.5, 60)),  # uptake on the left, toward the first cell
        ]
        secrete, uptake, note = ax.texts
        assert [t.get_text() for t in ax.texts] == ["Secrete", "Uptake", "secA, secB"]
        assert uptake.get_position()[0] < 37.5 < secrete.get_position()[0]
        assert secrete.get_position()[1] == uptake.get_position()[1]
        assert secrete.get_va() == uptake.get_va() == "baseline"
        assert note.get_position()[1] > uptake.get_position()[1]

        def clearance(text, shaft, origin_shift, side):
            (x1, y1), (x2, y2) = shaft
            word, font = text.get_text(), text.get_fontproperties()
            width = TextToPath().get_text_width_height_descent(word, font, False)[0]
            x, y = text.get_position()
            polygons = TextPath((x - origin_shift * width, 0), word, prop=font).to_polygons()
            # Evaluate the shaft at each outline point's page height.
            return min((side * (px - x1 - (y - py - y1) * (x2 - x1) / (y2 - y1)))
                       for polygon in polygons for px, py in polygon)

        right_gap = clearance(secrete, shafts[0], 0.5, 1)
        assert right_gap > 0
        assert clearance(uptake, shafts[2], 1, -1) == pytest.approx(right_gap, abs=0.05)
    finally:
        plt.close(fig)


def test_center_column_moves_inset_and_caption_as_one_group():
    fig = plt.figure(figsize=(3, 3))
    try:
        ax = fig.add_axes([0, 0, 1, 1])
        d.canvas(ax, 216, 216)
        plot = d.behavior_axes(ax, (38, 20, 100, 36), ylabel="Count")
        plot.set_xlabel("Time")
        d.label(ax, (80, 83), "Example trajectory")
        fig.draw_without_rendering()
        before = d.content_bounds(ax)
        to_page = ax.transData + fig.transFigure.inverted()
        target = to_page.transform((0, 115))[1]

        d.center_column(ax, top=35, bottom=195)
        fig.draw_without_rendering()
        after = d.content_bounds(ax)
        center = (after.y0 + after.y1) / 2
        to_page = ax.transData + fig.transFigure.inverted()
        assert abs(to_page.transform((0, center))[1] - target) < 1e-6
        assert abs(after.height - before.height) < 1e-6
    finally:
        plt.close(fig)


def test_balance_column_gaps_uses_visible_artwork():
    fig = plt.figure(figsize=(3, 1))
    try:
        columns = [fig.add_axes([i/3, 0, 1/3, 1]) for i in range(3)]
        for ax in columns:
            d.canvas(ax, 72, 72)
        for ax, extent in zip(columns, [(12, 60), (2, 40), (20, 57)]):
            ax.plot(extent, [30, 30])
        fig.draw_without_rendering()
        d.balance_column_gaps(*columns)
        intervals = [ax.lines[0].get_window_extent().intervalx for ax in columns]
        left, middle, right = intervals
        assert middle[0] - left[1] == pytest.approx(right[0] - middle[1])
        assert columns[0].get_position().x0 == 0
        assert columns[2].get_position().x0 == pytest.approx(2/3)
    finally:
        plt.close(fig)


def test_every_arrow_helper_draws_the_same_notched_head():
    fig, ax = plt.subplots()
    try:
        d.dart(ax, (10, 20), (60, 20), head=4)
        d.dart_head(ax, (60, 40), (10, 40), head=4)
        d._rate_arrow(ax, (10, 60), 46, 4)
        heads = [p.get_xy()[:4] - p.get_xy()[0] for p in ax.patches if p.get_gid() == "head"]
        assert len(heads) == 3
        # Wings 0.4 of the head length to each side and a notch 0.3 of it deep.
        notched = [(0, 0), (-4, 1.6), (-2.8, 0), (-4, -1.6)]
        for head in heads:
            np.testing.assert_allclose(head, notched, atol=1e-9)

        # On a data axes the head keeps that outline in points whatever the axis scales.
        ax.set(xlim=(0, 100), ylim=(0, 1))
        shaft, head = d.dart_patch(ax, (10, .5), (60, .5), head=4, lw=.8)
        fig.canvas.draw()
        def points(patch):
            return patch.get_transform().transform(patch.get_path().vertices)*72/fig.dpi
        outline = points(head)[:4]
        np.testing.assert_allclose(outline - outline[0], notched, atol=1e-6)
        assert (shaft.get_linewidth(), head.get_linewidth()) == (.8, 0)
        # The shaft stops inside the notch, so no stroke shows past the tip.
        assert outline[0][0] - points(shaft)[-1][0] == pytest.approx(2.4, abs=.05)
    finally:
        plt.close(fig)
