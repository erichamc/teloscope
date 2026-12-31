# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compose the Figure 4 mechanism panel in the horizontal triptych grid's page coordinates.

Every task occupies the slot of its rollout triptych. The left two frames hold
the cell rule: what one cell senses and how that changes an action. The right
frame holds the effect of that rule in the tissue. Drawings are made at print
size in page points. Ligand letters are task-specific.
"""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle
import numpy as np

from biomarl.viz import plotting, task_diagram as diagram

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "survey_task_grid"
OUTPUT = HERE / "survey_mechanism_grid"

# Geometry of strips() in survey_task_grid/generate_time_layouts.py.
WIDTH, MARGIN, GAP, HEADER, KEY = 7.18*72, 3, 9, 10, 13
COLUMN = (WIDTH - 2*MARGIN - 2*GAP)/3
SIDE = (COLUMN - 2)/3
ROW = SIDE + 12
RULE = 2*SIDE + 1

INK, MUTED = diagram.INK, diagram.MUTED
CUE = "#c08a2b"
PANEL = "#f3f4f5"
FILL = {"A": "#a1dcea", "B": "#e6c5df", "C": "#edc17e", "S": "#e4eaec", "blank": "#fbfcfc"}
COLOR = {name[-1]: style.color for name, style in diagram.SIGNALS.items()}
MARK = {name[-1]: style.marker for name, style in diagram.SIGNALS.items()}
DEAD_FILL, DEAD_EDGE = "#f0b5b2", "#c9545a"
TEXT, CAPTION = 5.2, 5.4


# Drawing primitives ------------------------------------------------------------------------

def words(ax, x, y, value, *, size=None, align="center", color=INK, **kwargs):
    """A label. Its size is the panel's own label size where a figure has set one (ax.text_size), else TEXT."""
    if size is None:
        size = getattr(ax, "text_size", TEXT)
    return ax.text(x, y, value, ha=align, va="center", fontsize=size, color=color, linespacing=1.05, **kwargs)


def verb(ax, x, y, value, **kwargs):
    return words(ax, x, y, value, style="italic", **kwargs)


def caption(ax, value):
    return words(ax, sum(ax.get_xlim())/2, SIDE - 5.2, value, size=getattr(ax, "caption_size", CAPTION))


def cell(ax, x, y, r=5.5, kind="A", name="", lw=.6, fill=None, edge=INK):
    ax.add_patch(Circle((x, y), r, fc=fill or FILL[kind], ec=edge, lw=lw, zorder=3))
    if name:
        words(ax, x, y - .1, name, size=min(TEXT, r*.95), weight="bold", zorder=4)


def token(ax, x, y, ligand, size=3.8):
    """One mark naming a ligand, as in a key, a label or a cell's product."""
    return diagram.signal(ax, (x, y), "sec" + ligand, size=size, zorder=5)


def cloud(ax, x, y, ligand, count=3, size=3.3, label="right"):
    """A released pool of a ligand, with its letter on the named side.

    Pass label=None only where adjacent words already name the ligand, as in "D, broad".
    """
    marks = diagram.signal_cloud(ax, (x, y), "sec" + ligand, count=count, size=size, zorder=5)
    if label:
        xs, ys = np.array([mark.get_xydata()[0] for mark in marks]).T
        reach = size/2 + 1.9
        if label in ("left", "right"):
            side = 1 if label == "right" else -1
            words(ax, (xs.max() if side > 0 else xs.min()) + side*reach, y, ligand, align="left" if side > 0 else "right")
        else:
            side = 1 if label == "below" else -1
            words(ax, x, (ys.max() if side > 0 else ys.min()) + side*(reach + 2.2), ligand)
    return marks


def halo(ax, x, y, r, ligand):
    """The field of a ligand in the tissue, centered on its source. The radius gives its range.

    Draw one only where position in the field or its range does work in the mechanism: a cell moves along it,
    a cell's fate depends on being inside it, or a local ligand is set against a broad one. Use tokens alone
    where only the level matters, and a curve where the cell compares levels or slopes. Opacity carries no
    meaning. Small halos are drawn stronger so that they stay visible.
    """
    diagram.field_halo(ax, (x, y), r, "sec" + ligand, strength=.42 if r <= 8 else .3)


def _polyline(start, end, bend):
    """Points along a shaft drawn by the diagram library."""
    if not bend:
        return np.linspace(start, end, 12)
    first, second = diagram._controls(start, end, bend)
    t = np.linspace(0, 1, 28)[:, None]
    return ((1 - t)**3*np.array(start) + 3*(1 - t)**2*t*np.array(first) + 3*(1 - t)*t**2*np.array(second)
            + t**3*np.array(end))


def _casing(ax, points):
    """Record a stroke. Return the panel color if it passes over an earlier one, to open a gap there."""
    points = np.asarray(points, float)
    earlier = ax.__dict__.setdefault("strokes", [])

    def crossing(p, q):
        a, b, c, d = p[:-1, None], p[1:, None], q[None, :-1], q[None, 1:]
        side = lambda u, v, w: np.sign((v[..., 0] - u[..., 0])*(w[..., 1] - u[..., 1])
                                       - (v[..., 1] - u[..., 1])*(w[..., 0] - u[..., 0]))
        return bool(np.any((side(a, b, c) != side(a, b, d)) & (side(c, d, a) != side(c, d, b))))

    crossed = any(crossing(points, other) for other in earlier)
    earlier.append(points)
    return ax.__dict__.get("ground", PANEL) if crossed else None


def arrow(ax, start, end, color=INK, rad=0., lw=.7, dashed=False, both=False):
    """The notched dart of Figure 3. Lighter strokes take a slightly smaller head."""
    head = 3.7 if lw < .65 else 4.3 if lw <= .75 else 4.9
    return diagram.dart(ax, start, end, head=head, color=color, lw=lw, bend=rad, dashed=dashed, both=both,
                        casing=_casing(ax, _polyline(start, end, rad)))


def bar(ax, start, end, color=INK, rad=0., lw=.7):
    return diagram.tee(ax, start, end, bar=4.2, color=color, lw=lw, bend=rad,
                       casing=_casing(ax, _polyline(start, end, rad)))


def daughters(ax, x, y, kind="S", r=2.5):
    cell(ax, x - 2.1, y + 1.4, r, kind, lw=.5)
    cell(ax, x + 2.1, y - 1.4, r, kind, lw=.5)


def loss(ax, x, y, r=2.8):
    ax.add_patch(Circle((x, y), r, fc="none", ec=INK, lw=.6, zorder=3))
    ax.plot([x - r, x + r], [y + r*1.15, y - r*1.15], color=INK, lw=.6, zorder=3)


def star(ax, x, y, size=6.5):
    ax.plot(x, y, marker="*", ms=size, mfc=FILL["C"], mec=INK, mew=.35, zorder=5)


def stalk(ax, x, y, r, angle, length=4.4, tip=2.7):
    """A surface ligand: a membrane stalk with a hollow square tip."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    ax.plot([x + r*c, x + (r + length)*c], [y + r*s, y + (r + length)*s], color=INK, lw=.6, zorder=4,
            solid_capstyle="butt")
    ax.plot(x + (r + length)*c, y + (r + length)*s, marker=diagram._token("s"), ms=tip, mfc="white", mec=INK,
            mew=.5, ls="none", zorder=5)


def wedge(ax, start, end, ligand, width=3.4):
    """The local gradient of a ligand, widening toward higher concentration."""
    start, end = np.array(start, float), np.array(end, float)
    along = (end - start)/np.hypot(*(end - start))
    across = np.array([-along[1], along[0]])*width/2
    ax.add_patch(Polygon([start, end + across, end - across], closed=True, fc=COLOR[ligand], ec="none", zorder=3))


def hexdisc(rings, pitch):
    return np.array([(pitch*(q + s/2), pitch*np.sqrt(3)/2*s) for q in range(-rings, rings + 1)
                     for s in range(max(-rings, -q - rings), min(rings, -q + rings) + 1)])


def curve(ax, xs, ys, ligand, lw=.9):
    _casing(ax, np.column_stack([xs, ys]))
    ax.plot(xs, ys, color=COLOR[ligand], lw=lw, solid_capstyle="round", zorder=2)


def line(ax, xs, ys, color=MUTED, lw=.4, **kwargs):
    """A reference line: a baseline, an axis or a guide."""
    _casing(ax, np.column_stack([xs, ys]))
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", **kwargs)


# Mobile assembly ---------------------------------------------------------------------------

def aggregation_rule(ax):
    # Every cell secretes short-range C and long-range D. At high cue cells climb C. At low cue they descend D and C.
    cell(ax, 15, 31, 5)
    arrow(ax, (15, 25), (15, 13.5)); cloud(ax, 7.5, 8.5, "C", label="below"); cloud(ax, 22.5, 8.5, "D", label="below")
    verb(ax, 15, 41, "Secrete")
    for x0, title, sign, note in ((51, "Cue high", 1, "Up C"), (91.5, "Cue low", -1, "Down D, C")):
        words(ax, x0, 6, title, color=MUTED)
        gap = 14 if sign > 0 else 4.7
        for side in (-1, 1):
            x = x0 + side*gap
            if sign < 0:
                halo(ax, x, 25, 10.5, "D")
            halo(ax, x, 25, 6.5, "C")
        for side in (-1, 1):
            x = x0 + side*gap
            cell(ax, x, 25, 4.2)
            if sign > 0:
                arrow(ax, (x - side*5.2, 25), (x - side*12.2, 25))
            else:
                arrow(ax, (x + side*5.2, 25), (x + side*12.6, 25))
        words(ax, x0, 40, note)
    caption(ax, "Cue sets the sign of chemotaxis")


def aggregation_effect(ax):
    for x, y in ((9, 22), (14.5, 18.5), (15, 25.5), (9.5, 29), (20, 22.5)):
        cell(ax, x, y, 3, lw=.45)
    arrow(ax, (24.5, 23.5), (33, 23.5), both=True, lw=.6)
    for x, y in ((37.5, 12), (48, 17), (40, 24), (48.5, 31), (37.5, 35.5)):
        cell(ax, x, y, 3, lw=.45)
    caption(ax, "Gather or disperse")


def sizing_rule(ax):
    # Cells secrete C and D and climb them. High C and D in a crowd lower further release.
    cell(ax, 23, 35)
    arrow(ax, (23, 28.5), (23, 14.5)); verb(ax, 20.5, 22, "Secrete", align="right")
    cloud(ax, 16.5, 8.5, "C", label="left"); cloud(ax, 30, 8.5, "D")
    bar(ax, (46.6, 14.5), (26.8, 24), MUTED, rad=-.45)
    words(ax, 48.5, 14.5, "High C, D", align="left", color=MUTED)
    halo(ax, 66, 31, 12.5, "D"); halo(ax, 66, 31, 8, "C")
    for dx, dy in ((-3, -2.6), (3, -2.6), (0, 2.8)):
        cell(ax, 66 + dx, 31 + dy, 3, lw=.45)
    cell(ax, 101, 29.5, 5); arrow(ax, (94.5, 29.5), (80.5, 29.5)); verb(ax, 88, 24, "Move")
    words(ax, 89, 38.5, "Up C, D")
    caption(ax, "Crowded cells release less C and D")


def sizing_effect(ax):
    for cx, cy in ((15.5, 16), (38, 30)):
        halo(ax, cx, cy, 12, "C")
        for x, y in hexdisc(1, 5.8):
            cell(ax, cx + x, cy + y, 2.9, lw=.45)
    caption(ax, "Several groups form")


def sorting_rule(ax):
    # A cells secrete and follow C. B cells secrete and follow D.
    y = 22
    for sign, kind, ligand in ((-1, "A", "C"), (1, "B", "D")):
        cx = 54.6 + sign*47.5
        for dx, dy in ((0, -3.3), (sign*-0.4, 3.3), (sign*5.2, 0)):
            cell(ax, cx + dx - sign*2, y + dy, 3.1, kind, lw=.45)
        arrow(ax, (54.6 + sign*41.6, y), (54.6 + sign*35.6, y), lw=.6)
        halo(ax, 54.6 + sign*28.5, y, 6.5, ligand)
        cloud(ax, 54.6 + sign*28.5, y, ligand, label="below")
        cell(ax, 54.6 + sign*7.5, y, 5, kind)
        arrow(ax, (54.6 + sign*13.3, y), (54.6 + sign*21.4, y))
        verb(ax, 54.6 + sign*17.5, y - 6, "Move")
        verb(ax, 54.6 + sign*40, y - 10.5, "Secrete")
        words(ax, 54.6 + sign*27, y + 15, f"Follows {ligand}", color=MUTED)
    caption(ax, "Each type follows its own attractant")


def sorting_effect(ax):
    for cx, cy, kind in ((15.5, 16.5, "A"), (38, 30, "B")):
        for x, y in hexdisc(1, 5.8):
            cell(ax, cx + x, cy + y, 2.9, kind, lw=.45)
    caption(ax, "Types separate")


def shell_rule(ax):
    # All cells make D and A. A shell cell climbs D toward the tissue and moves down A, away
    # from the core and its neighbors. The shell drifts as a whole unless a cell's own A sits at its set level.
    halo(ax, 16, 22, 17, "D")
    for dx, dy in ((-3, -2.6), (3, -2.6), (0, 2.8)):
        cell(ax, 16 + dx, 22 + dy, 3, "A", lw=.45)
    cloud(ax, 30.5, 15, "D", label="below")
    words(ax, 16, 32.5, "Core", color=MUTED)
    cell(ax, 64, 15, 4.8, "B"); words(ax, 64, 23.5, "Shell", color=MUTED)
    arrow(ax, (58, 15), (39, 15)); words(ax, 48.5, 9.5, "Up D")
    arrow(ax, (70, 15), (86, 15)); words(ax, 88.5, 15, "Down A", align="left")
    halo(ax, 48, 36, 9.5, "A")
    cell(ax, 48, 36, 4.8, "B")
    token(ax, 41.5, 29.5, "A", 3); token(ax, 55, 30, "A", 3); token(ax, 52.5, 43, "A", 3)
    words(ax, 59.5, 36, "Own A at\nset level", align="left")
    bar(ax, (86.6, 36), (91, 36), COLOR["A"])
    arrow(ax, (94, 36), (108, 36), dashed=True, both=True); words(ax, 101, 30.3, "Drift")
    caption(ax, "Shell climbs D, avoids A; own A sets drift")


def shell_effect(ax):
    cx, cy = 27, 23
    for k in range(9):
        a = 2*np.pi*k/9
        halo(ax, cx + 13.5*np.cos(a), cy + 13.5*np.sin(a), 5.5, "A")
    for k in range(9):
        a = 2*np.pi*k/9
        cell(ax, cx + 13.5*np.cos(a), cy + 13.5*np.sin(a), 2.9, "B", lw=.45)
    for x, y in hexdisc(1, 5.6):
        cell(ax, cx + x, cy + y, 2.8, "A", lw=.45)
    caption(ax, "Shell encloses core")


def migration_rule(ax):
    # Every cell releases D. Cells that sense the source weakly take it back up. D therefore stays highest
    # toward the source, as the curve shows, and every cell climbs it.
    xs = np.linspace(14, 105, 120)
    fall = np.exp(-(xs - 14)/42)
    curve(ax, xs, 20 - 12*fall, "D")
    line(ax, [14, 105], [21, 21])
    words(ax, 10.5, 9, "D", color=COLOR["D"], weight="bold")
    star(ax, 9, 35); words(ax, 9, 27.3, "Source")
    # Only the right-hand cell's arrows are labeled. Its move label sits in line with the arrow, between the cells.
    cell(ax, 26.5, 35, 4.6); words(ax, 27, 42.8, "Cue strong", color=MUTED)
    arrow(ax, (26.5, 29.6), (26.5, 17.5))
    arrow(ax, (20.9, 35), (14.4, 35))
    cell(ax, 78, 35, 4.6); words(ax, 83, 42.8, "Cue weak", color=MUTED)
    arrow(ax, (75.5, 29.8), (75.5, 18.6)); verb(ax, 72.6, 26.2, "Secrete", align="right")
    arrow(ax, (80.7, 19.6), (80.7, 29.6)); verb(ax, 83.6, 26.2, "Take back", align="left")
    arrow(ax, (72.4, 35), (63.6, 35)); verb(ax, 47.4, 35, "Move up D")
    caption(ax, "Cells build a D gradient and climb it")


def migration_effect(ax):
    star(ax, 45, 10)
    for i in range(6):
        token(ax, 8 + 6.6*i, 39 - 5.2*i + 2.5, "D", 1.8 + .45*i)
    for x, y in ((9, 26), (15.5, 21), (16.5, 30), (23, 25), (23, 16.5), (30, 20.5)):
        cell(ax, x, y, 2.9, lw=.45)
    arrow(ax, (31.5, 14), (39.5, 9.5), lw=.6)
    caption(ax, "Cells climb D")


def patrol_rule(ax):
    # Target contact triggers pursuit and surface killing ligand. Healthy contact lowers killing ligand.
    cell(ax, 42, 28, 5.8, "B")
    for angle in (-125, -90, -55):
        stalk(ax, 42, 28, 5.8, angle)
    words(ax, 42, 9.5, "Surface killing ligand")
    words(ax, 41, 38.5, "Sentinel", color=MUTED)
    cell(ax, 11, 28, 4.8, "A"); words(ax, 11.5, 38, "Healthy", color=MUTED)
    bar(ax, (14, 23), (32.5, 16.5), MUTED, rad=-.2)
    cell(ax, 84, 28, 4.8, "C"); words(ax, 91, 28, "Target", align="left", color=MUTED)
    arrow(ax, (49, 28), (77.5, 28)); verb(ax, 62, 23.5, "Pursue")
    arrow(ax, (81, 23.2), (51.5, 16.5), CUE, rad=.2)
    caption(ax, "Targets arm; healthy cells disarm")


def patrol_effect(ax):
    sentinels = {(1, 0), (4, 1), (2, 3), (5, 4), (0, 4)}
    for i in range(6):
        for j in range(5):
            x, y = 7 + 8*i, 6.5 + 8*j
            if (i, j) == (3, 2):
                loss(ax, x, y, 2.6)
            else:
                cell(ax, x, y, 3.4, "B" if (i, j) in sentinels else "A", lw=.45)
    caption(ax, "Targets cleared")


# Symmetry breaking -------------------------------------------------------------------------

def axis_rule(ax):
    # Cells co-release short-range A and wider-ranging C. A reinforces release and C restrains it. An inactive
    # neighbor, read from its surface ligand, lowers release. Every cell secretes long-lived D, which raises the gain.
    halo(ax, 82, 18.5, 5.5, "A"); halo(ax, 82, 35, 8.5, "C"); halo(ax, 55, 8, 10.5, "D")
    cell(ax, 13, 26)
    arrow(ax, (19.6, 26), (71, 26)); verb(ax, 34.5, 21.4, "Secrete A, C")
    cloud(ax, 82, 18.5, "A", label=None); cloud(ax, 82, 35, "C", label=None)
    words(ax, 87.5, 18.5, "A, local", align="left"); words(ax, 87.5, 35, "C, broad", align="left")
    arrow(ax, (76.5, 14.5), (63.5, 23.8), COLOR["A"], rad=.45)
    bar(ax, (75, 39.2), (59.5, 29.3), COLOR["C"], rad=-.4)
    cloud(ax, 55, 8, "D", label=None); words(ax, 47.5, 8.5, "D from all cells\nbuilds up", align="right")
    arrow(ax, (55, 14), (55, 23.8), COLOR["D"])
    cell(ax, 13, 40.5, 4.6); stalk(ax, 13, 40.5, 4.6, -90)
    bar(ax, (18.8, 39.6), (30, 29.4), rad=.3)
    words(ax, 23, 42.6, "Inactive neighbor", align="left", color=MUTED)
    caption(ax, "A reinforces, C restrains, D amplifies")


def axis_effect(ax):
    points = hexdisc(2, 7)
    lo, hi = points[:, 0].min(), points[:, 0].max()
    for x, y in points:
        s = (x - lo)/(hi - lo)
        cell(ax, 27 + x, 23 + y, 3.3, lw=.4, fill=(1 - .70*s, 1 - .36*s, 1 - .68*s))
    caption(ax, "One pole of A")


def organizer_rule(ax):
    # Organizers secrete D. A newcomer on the steep flank of an incumbent's D withdraws. The incumbent stays
    # because its neighbors keep their surface ligand, which blocks its withdrawal.
    xs = np.linspace(4, 60, 140)
    level = 3.5 + 14*np.exp(-((xs - 22)/12)**2) + 1.2*np.exp(-((xs - 35)/4)**2)
    curve(ax, xs, 22.5 - level, "D"); line(ax, [4, 60], [22.5, 22.5])
    words(ax, 32.5, 5.6, "D", color=COLOR["D"], weight="bold")
    cloud(ax, 22, 12.5, "D", label=None)
    cell(ax, 22, 36, 3.6, "B"); words(ax, 12.5, 42.9, "Incumbent", color=MUTED)
    arrow(ax, (22, 31.6), (22, 20.6), lw=.6); verb(ax, 19.3, 27.4, "Secrete", align="right")
    ax.plot([35, 35], [31.6, 14], color=MUTED, lw=.45, ls=(0, (1.4, 1.2)), zorder=1)
    cell(ax, 35, 36, 3.6, "B"); arrow(ax, (39.6, 36), (68, 36)); cell(ax, 72.6, 36, 3.6, "S")
    words(ax, 43, 42.9, "Newcomer", color=MUTED); verb(ax, 78.5, 36.4, "Withdraw", align="left")
    words(ax, 42, 9.8, "Steep D", align="left", color=MUTED)
    arrow(ax, (39.8, 18.6), (45.5, 33.8), COLOR["D"], rad=-.15)
    # The incumbent between two neighbors whose surface ligand it reads by contact.
    cell(ax, 90, 14, 3.6, "B")
    for x, angle in ((78, 0), (102, 180)):
        cell(ax, x, 14, 3.6, "S"); stalk(ax, x, 14, 3.6, angle)
    words(ax, 90, 24.6, "Neighbor ligand\nholds incumbent", color=MUTED)
    caption(ax, "Steep D ousts newcomers; neighbors hold")


def organizer_effect(ax):
    cx, cy = 27, 23
    for k in range(12):
        a = 2*np.pi*k/12 - np.pi/2
        x, y = cx + 14.5*np.cos(a), cy + 14.5*np.sin(a)
        if k == 0:
            halo(ax, x, y, 9.5, "D")
        cell(ax, x, y, 3.1, "B" if k == 0 else "S", lw=.45)
    caption(ax, "One organizer")


def spots_rule(ax):
    # A neighboring spot blocks a claim and promotes withdrawal. Non-spot neighbors block withdrawal.
    top, low = 14, 38
    start, end = low - 4.4 - 4.4 - 1.35 - 3.4, top + 2.7
    cell(ax, 9, top, 4.4, "A"); cell(ax, 39, top, 4.4, "B")
    arrow(ax, (15, top), (33, top)); verb(ax, 24, top - 6, "Claim"); words(ax, 39, top + 8, "Spot", color=MUTED)
    cell(ax, 24, low, 4.4, "B"); stalk(ax, 24, low, 4.4, -90); bar(ax, (24, start), (24, end))
    cell(ax, 64, top, 4.4, "B"); cell(ax, 100, top, 4.4, "A")
    arrow(ax, (70, top), (94, top)); verb(ax, 82, top - 6, "Withdraw")
    cell(ax, 74, low, 4.4, "A"); stalk(ax, 74, low, 4.4, -90); bar(ax, (74, start), (74, end))
    cell(ax, 90, low, 4.4, "B"); stalk(ax, 90, low, 4.4, -90); arrow(ax, (90, start), (90, end - .4))
    caption(ax, "Spots inhibit; non-spots stabilize")


def spots_effect(ax):
    spots = {0, 5, 9, 13, 17}
    for i, (x, y) in enumerate(hexdisc(2, 7)):
        cell(ax, 27 + x, 23 + y, 3.3, "B" if i in spots else "A", lw=.45)
    caption(ax, "Isolated spots")


def rod_rule(ax):
    # Once long-lived D has built up, cells can die. A cell flanked on both sides sees a weak A gradient and is
    # spared. An exposed cell sees a steep A gradient and is pruned. At exposed cells, the turn from the A
    # gradient to the B gradient decides between division (aligned) and death (B clockwise of A, as the rollouts
    # are drawn). Wedges widen toward higher concentration.
    row = (9, 17, 25, 33, 41)
    for x in row:
        halo(ax, x, 36, 8.5, "A")
    for x in row:
        cell(ax, x, 36, 3.8, lw=.45)
    cell(ax, 37, 29.1, 3.8, lw=.45)
    arrow(ax, (37, 24.3), (37, 12)); loss(ax, 37, 7.3); verb(ax, 42, 7.3, "Die", align="left")
    cloud(ax, 16, 21.5, "D", label=None); words(ax, 17, 12.5, "D builds up")
    arrow(ax, (22, 20.6), (34.6, 20.6), COLOR["D"])
    words(ax, 43, 27.3, "Steep A", align="left"); words(ax, 22, 43.3, "Weak A: spared")
    words(ax, 87, 6.5, "A and B gradients", color=MUTED)
    # Division: the B gradient runs along the A gradient.
    cell(ax, 73, 30, 3.4, lw=.45)
    wedge(ax, (70.6, 25.4), (70.6, 13.5), "A"); wedge(ax, (75.4, 25.4), (75.4, 13.5), "B")
    words(ax, 67, 15, "A", color=COLOR["A"], align="right", weight="bold")
    words(ax, 79, 15, "B", color=COLOR["B"], align="left", weight="bold")
    verb(ax, 73, 38.7, "Divide")
    # Death: the B gradient is turned clockwise from the A gradient.
    cell(ax, 94, 30, 3.4, lw=.45)
    wedge(ax, (94, 25.6), (94, 13.5), "A")
    words(ax, 90.4, 15, "A", color=COLOR["A"], align="right", weight="bold")
    dx, dy = np.sin(np.radians(112)), -np.cos(np.radians(112))
    wedge(ax, (94 + 4.4*dx, 30 + 4.4*dy), (94 + 13.5*dx, 30 + 13.5*dy), "B")
    words(ax, 103.5, 27.3, "B", color=COLOR["B"], weight="bold")
    verb(ax, 94, 38.7, "Die")
    caption(ax, "D licenses pruning of exposed cells")


def rod_effect(ax):
    for j, y in enumerate((19, 24.5, 30)):
        for i in range(7 if j != 1 else 8):
            x = 7.5 + 5.8*i + (2.9 if j != 1 else 0)
            dying = (j, i) in ((0, 2), (2, 4))
            cell(ax, x, y, 2.8, lw=.45, fill=DEAD_FILL if dying else None, edge=DEAD_EDGE if dying else INK)
    arrow(ax, (20, 10), (6, 10), lw=.6); arrow(ax, (34, 10), (48, 10), lw=.6)
    caption(ax, "Elongated rod")


# Positional patterning ---------------------------------------------------------------------

def domains_rule(ax):
    # At the first hour the level of the D cue selects the ligand a cell secretes: A at high D, B at intermediate
    # D and C at low D. Afterwards a cell takes up the two other ligands, more strongly where its own ligand is
    # high, so its own ligand keeps the lead around it.
    for x, ligand, level, count, shift in ((13, "A", "High", 3, 12), (37, "B", "Mid", 2, 7.5), (61, "C", "Low", 1, 8)):
        cell(ax, x, 31, 4.6)
        arrow(ax, (x, 25.8), (x, 15))
        cloud(ax, x, 9, ligand)
        for i in range(count):
            token(ax, x - shift + 4.4*i, 40.7, "D", 3.3)
        words(ax, x - shift + 4.4*count - .8, 40.7, level, align="left", color=MUTED)
    verb(ax, 14.6, 23.3, "Secrete", align="left")
    cell(ax, 88, 31, 4.6)
    token(ax, 85.3, 8.5, "B", 3.5); token(ax, 90.7, 8.5, "C", 3.5)
    words(ax, 81.2, 8.5, "B", align="right"); words(ax, 94.6, 8.5, "C", align="left")
    arrow(ax, (88, 13.8), (88, 25.2)); verb(ax, 84.6, 23.3, "Take up", align="right")
    token(ax, 104, 19.5, "A", 3.5); arrow(ax, (99.2, 19.5), (90.8, 19.5), COLOR["A"])
    words(ax, 101.2, 26.3, "Own A")
    words(ax, 88, 41.3, "After the cue", color=MUTED)
    caption(ax, "Early D picks a ligand; uptake keeps it")


def domains_effect(ax):
    tint = {"A": "#f3cfc9", "B": "#cfdaee", "C": "#cfe6d0"}  # pale tones of the ligand colors
    for i in range(6):
        for j in range(4):
            ligand = "ABC"[i//2]
            cell(ax, 7 + 8*i, 15.5 + 8*j, 3.4, lw=.45, fill=tint[ligand])
    for x, ligand in ((11, "A"), (27, "B"), (43, "C")):
        token(ax, x, 6.8, ligand, 4)
    caption(ax, "Bands persist")


def patch_rule(ax):
    # Every cell secretes short-range B and broad D. B is high and flat only near the colony center.
    # There B promotes A secretion. D and steep slopes of B or D oppose it, and A limits its own secretion.
    xs = np.linspace(5, 51, 160)
    curve(ax, xs, 24 - 8*np.exp(-((xs - 28)/19)**2), "D")
    curve(ax, xs, 24 - 18*np.exp(-((xs - 28)/9.5)**4), "B")
    line(ax, [5, 51], [24.7, 24.7])
    words(ax, 40.5, 8, "B", color=COLOR["B"], weight="bold"); words(ax, 48.5, 15.5, "D", color=COLOR["D"], weight="bold")
    for x in (20.65, 35.35):
        ax.plot([x, x], [12.6, 24.5], color=MUTED, lw=.45, ls=(0, (1.4, 1.2)), zorder=1)
    for k in range(-4, 5):
        x = 28 + 5.4*k
        cell(ax, x, 34.6, 2.5, lw=.45, fill=COLOR["A"] if abs(k) < 2 else None)
        if abs(k) < 2:
            token(ax, x, 28.5, "A", 3.2)
    words(ax, 39.3, 28.5, "A", align="left")
    words(ax, 28, 41.4, "Cells secrete B, D", color=MUTED)
    cell(ax, 82, 38.5, 5)
    arrow(ax, (82, 32.5), (82, 12.5)); verb(ax, 75.5, 40, "Secrete", align="right")
    cloud(ax, 82, 7, "A")
    bar(ax, (75.5, 10.5), (78.5, 21), COLOR["A"], rad=.5)
    cloud(ax, 62.5, 25.5, "B", label="left"); arrow(ax, (69, 26.3), (79.3, 27.4), COLOR["B"])
    cloud(ax, 99, 28.4, "D"); bar(ax, (92.5, 28.4), (85, 28.4), COLOR["D"])
    words(ax, 102.4, 12.5, "Steep\nB, D", color=MUTED); bar(ax, (95, 20), (85.2, 21.6), MUTED)
    caption(ax, "Where B is high and flat, cells make A")


def patch_effect(ax):
    for cx, rings in ((11.5, 2), (37, 3)):
        for x, y in hexdisc(rings, 4.1):
            core = np.hypot(x, y) < 4.5
            cell(ax, cx + x, 23 + y, 1.95, lw=.3, fill=COLOR["A"] if core else FILL["blank"])
    arrow(ax, (20, 39), (27.5, 39), lw=.6)
    caption(ax, "Domain size holds")


def gradient_rule(ax):
    # The growing tissue makes its own broad D. D raises secretion of D and A. Short-range A lowers A secretion.
    cell(ax, 19, 26); verb(ax, 19, 16.5, "Secrete")
    arrow(ax, (25, 23), (48.2, 13.8)); arrow(ax, (25, 29), (48.2, 37))
    halo(ax, 55.5, 11.5, 11.5, "D"); halo(ax, 55.5, 38, 5.5, "A")
    cloud(ax, 55.5, 11.5, "D"); cloud(ax, 55.5, 38, "A")
    arrow(ax, (52, 6.5), (36, 16.2), COLOR["D"], rad=.6)
    arrow(ax, (55.5, 17.8), (39.5, 31.6), COLOR["D"], rad=-.25)
    bar(ax, (50, 43.2), (33.7, 36), COLOR["A"], rad=-.5)
    # The tissue grows away from a wall lined with stationary source cells, and A stays graded along it.
    words(ax, 92, 6.5, "Growing tissue", color=MUTED)
    line(ax, [79, 79], [10, 38.8], color=INK, lw=1)
    xs = np.linspace(81.5, 104, 40)
    curve(ax, xs, 13.5 + 13*(xs - 81.5)/22.5, "A")
    words(ax, 99.5, 15.5, "A", color=COLOR["A"], weight="bold")
    for i in range(4):
        cell(ax, 83.7 + 6*i, 35.5, 2.8, "B" if i == 0 else "A", lw=.45)
    words(ax, 85.2, 43, "Source", color=MUTED)
    arrow(ax, (97.2, 42.6), (107.5, 42.6), dashed=True, lw=.6)
    caption(ax, "Tissue-made D drives A; local A caps it")


def gradient_effect(ax):
    line(ax, [4.5, 4.5], [5, 41], lw=1)
    for j, y in enumerate((27, 34)):
        for i in range(6):
            cell(ax, 9.5 + 6.4*i, y, 3, lw=.45)
    arrow(ax, (44.5, 30.5), (52.5, 30.5), dashed=True, lw=.6)
    xs = np.linspace(7, 44, 60)
    curve(ax, xs, 8 + 12*(xs - 7)/37, "A")
    words(ax, 49, 19.5, "A", color=COLOR["A"], weight="bold")
    caption(ax, "Sustained gradient")


# Fate and homeostasis ----------------------------------------------------------------------

def lineage_rule(ax):
    cell(ax, 13, 25, 6, "S"); words(ax, 13, 14.5, "Stem", color=MUTED)
    arrow(ax, (20, 25), (40, 25)); verb(ax, 13, 36.5, "Divide")
    cell(ax, 47, 16.5, 4.4, "A"); cell(ax, 47, 33.5, 4.4, "B")
    words(ax, 47, 25, "1 : 1", color=MUTED)
    arrow(ax, (52.5, 16.5), (67.5, 13), lw=.6); arrow(ax, (52.5, 33.5), (67, 36), lw=.6)
    halo(ax, 74, 12.5, 6.5, "B"); halo(ax, 75, 36.5, 9.5, "D")
    cloud(ax, 74, 12.5, "B", label=None); cloud(ax, 75, 36.5, "D", label=None)
    words(ax, 82, 12.5, "B, local", align="left"); words(ax, 86, 36.5, "D, broad", align="left")
    arrow(ax, (69, 7.5), (31, 22.4), COLOR["B"], rad=.4)
    bar(ax, (68, 42), (27, 28.9), COLOR["D"], rad=-.36)
    caption(ax, "B promotes and D blocks division")


def lineage_effect(ax):
    kinds = "SABABAB" + "ABSABABSABAB"
    for kind, (x, y) in zip(kinds, hexdisc(2, 7)):
        cell(ax, 27 + x, 23 + y, 3.3, kind, lw=.45)
    caption(ax, "Balanced lineages")


def population_rule(ax):
    cell(ax, 16, 26, 11)
    for dx, dy in ((-4, -6), (3, -7), (-6, 5), (0, 7), (6, 5), (2, -4.5)):
        token(ax, 16 + dx, 26 + dy, "D", 2.4)
    words(ax, 16, 26, "D store", zorder=6)
    arrow(ax, (27.5, 22.5), (42.6, 16.9)); verb(ax, 32, 30, "Release", align="left")
    cloud(ax, 50.5, 14, "D", size=3.6, label="below")
    bar(ax, (47, 7), (32.5, 17), COLOR["D"], rad=.7)
    bar(ax, (57.5, 12.5), (75.5, 12.5), COLOR["D"]); daughters(ax, 82.5, 12.5, "A"); verb(ax, 98, 12.5, "Divide")
    arrow(ax, (56.5, 19), (76.5, 33.5), COLOR["D"]); loss(ax, 82.5, 35.5); verb(ax, 93.5, 35.5, "Die")
    caption(ax, "D limits growth and its own release")


def population_effect(ax):
    line(ax, [8, 8, 49], [7, 39, 39], color=INK, lw=.6)
    line(ax, [8, 49], [14, 14], lw=.55, ls=(0, (2, 1.5)))
    xs = np.linspace(8, 49, 80)
    ax.plot(xs, 39 - 25*(1 - np.exp(-(xs - 8)/7.5)) - 2.2*np.exp(-((xs - 25)/5)**2), color=INK, lw=.9)
    words(ax, 48.5, 9.5, "Target", align="right", color=MUTED)
    words(ax, 4, 23, "Cells", rotation=90, color=MUTED)
    caption(ax, "Stable population")


def zonation_rule(ax):
    # A basal stem's own B, joined later by B from nearby progeny, favors one terminal fate near the base.
    # Progeny make D, which favors the other fate. Mobile stems move outward and give mostly that other fate.
    halo(ax, 28.5, 24.5, 12.5, "B")
    for y in (16.5, 24.5, 32.5):
        cell(ax, 5, y, 3.3, "C", lw=.5)
    words(ax, 6.5, 40.3, "Base", color=MUTED)
    token(ax, 19.6, 23, "B", 3); token(ax, 19.5, 30, "B", 3); token(ax, 24.5, 15.5, "B", 3)
    words(ax, 16.5, 10.5, "Own B")
    cell(ax, 28.5, 24.5, 5.5, "S"); words(ax, 28.5, 34.2, "Stem", color=MUTED)
    arrow(ax, (35, 24.5), (46.4, 24.5)); verb(ax, 38.8, 16, "Divide")
    line(ax, [50.2, 48.6, 48.6, 50.2], [9.5, 9.5, 39.5, 39.5], lw=.5)
    cell(ax, 55.5, 13, 4.2, "B"); cell(ax, 55.5, 24.5, 4.2, "S"); cell(ax, 55.5, 36, 4.2, "A")
    arrow(ax, (28.5, 12.4), (46, 10.4), COLOR["B"], rad=-.12)
    halo(ax, 96, 31, 12.5, "D")
    # The mobile stem first moves outward, then divides there into mostly the second fate.
    arrow(ax, (61.2, 24.5), (70.2, 24.5)); verb(ax, 67, 17.6, "Move")
    cell(ax, 75.4, 24.5, 3.8, "S")
    arrow(ax, (80.8, 24.5), (89.6, 24.5)); verb(ax, 81, 33, "Divide")
    for dx, dy, kind in ((-2.7, -2.7, "A"), (2.7, -2.7, "A"), (-2.7, 2.7, "B"), (2.7, 2.7, "A")):
        cell(ax, 96 + dx, 24.5 + dy, 2.5, kind, lw=.45)
    cloud(ax, 96, 37.5, "D")
    arrow(ax, (89, 38.5), (62, 36.6), COLOR["D"], rad=-.04)
    caption(ax, "B and D bias fate; mobile stems move out")


def zonation_effect(ax):
    cyan = ({(0, 1), (1, 3)}, {(0, 0), (1, 1), (0, 2), (1, 3)}, {(0, 0), (0, 1), (0, 3), (1, 1), (1, 2), (1, 3)})
    for j in range(4):
        cell(ax, 5.5, 7 + 7.6*j, 3.2, "C", lw=.45)
    for zone in range(3):
        for c in range(2):
            for j in range(4):
                cell(ax, 14.5 + 7.2*(2*zone + c), 7 + 7.6*j, 3.2, "A" if (c, j) in cyan[zone] else "B", lw=.45)
    for zone, text in enumerate(("20", "50", "80%")):
        words(ax, 18.1 + 14.4*zone, 38.5, text, color=MUTED)
    caption(ax, "Graded fate ratio")


# Signal dynamics ---------------------------------------------------------------------------

def synchrony_rule(ax):
    # Cells make A while D is low. A raises D synthesis, and broad D shuts off new A in every cell it reaches.
    # Cells take D up again, which lets A restart.
    halo(ax, 13, 24.5, 6.5, "A"); halo(ax, 96.5, 24.5, 12.5, "D")
    cell(ax, 54.6, 24.5)
    arrow(ax, (48, 24.5), (20.5, 24.5)); verb(ax, 34, 19.3, "Secrete")
    cloud(ax, 13, 24.5, "A", label="left")
    arrow(ax, (61.2, 22.2), (88.5, 22.2)); arrow(ax, (88.5, 27), (61.4, 27)); verb(ax, 75, 32.3, "Uptake")
    cloud(ax, 96.5, 24.5, "D")
    arrow(ax, (16, 18), (75, 19.4), COLOR["A"], rad=-.28)
    bar(ax, (93.5, 32), (36, 28.8), COLOR["D"], rad=-.3)
    caption(ax, "A raises shared D, which shuts off A")


def synchrony_effect(ax):
    xs = np.linspace(11, 50, 200)
    pulse = np.exp(-(((xs - 11) % 13 - 6.5)/1.9)**2)
    for y in (17, 34):
        cell(ax, 5.5, y - 3, 2.7, lw=.45)
        ax.plot(xs, y - 9*pulse, color=COLOR["A"], lw=.9)
    for x in (17.5, 30.5, 43.5):
        ax.plot([x, x], [6, 36], color=MUTED, lw=.4, ls=(0, (1.5, 1.5)), zorder=0)
    caption(ax, "Pulses in phase")


def wave_rule(ax):
    # Cells load an A store and export it in pulses. Local A triggers export and restrains loading.
    # The D slope raises both steps.
    halo(ax, 88, 23, 6.5, "A")
    cell(ax, 48, 23, 10)
    for dx, dy in ((-4.5, -5.5), (4, -6), (-6, 4.5), (0, 6.5), (6, 4.5)):
        token(ax, 48 + dx, 23 + dy, "A", 2.4)
    words(ax, 48, 23, "A store", zorder=6)
    arrow(ax, (17.5, 23), (37.4, 23)); verb(ax, 15.5, 23, "Load", align="right")
    arrow(ax, (58.6, 23), (80.5, 23)); verb(ax, 75.5, 29.2, "Export")
    cloud(ax, 88, 23, "A")
    arrow(ax, (82, 18), (70.5, 20.4), COLOR["A"], rad=.35)
    bar(ax, (88.5, 14.5), (28, 18.8), COLOR["A"], rad=.3)
    curve(ax, [40.5, 55.5], [42, 37.2], "D"); line(ax, [40.5, 55.5], [42.6, 42.6])
    words(ax, 38, 40, "D slope", align="right")
    arrow(ax, (43.3, 37.4), (29.5, 26), COLOR["D"]); arrow(ax, (52.7, 34.6), (63.5, 26), COLOR["D"])
    caption(ax, "Local A triggers release; D slope paces it")


def wave_effect(ax):
    for i in range(7):
        x = 6 + 7*i
        cell(ax, x, 33, 3.1, lw=.45)
        height = (0, 1, 3, 1, 0, 1, 3)[i]
        for k in range(height):
            token(ax, x, 26 - 4.6*k, "A", 3.2)
    arrow(ax, (12, 7), (38, 7), lw=.6)
    caption(ax, "Traveling crests")


def relay_rule(ax):
    for x, name in ((18, "Upstream"), (54.6, "Receiver"), (91, "Downstream")):
        cell(ax, x, 31, 5.5, lw=.9 if name == "Receiver" else .6)
        words(ax, x, 41.5, name, color=MUTED)
    # Every cell exports A. A arriving from the upstream neighbor opens the receiver's export,
    # and A returning from the downstream neighbor closes it.
    halo(ax, 31, 13.5, 5.5, "A"); halo(ax, 78.2, 13.5, 5.5, "A")
    arrow(ax, (54.6, 24.5), (54.6, 11)); verb(ax, 54.6, 6, "Export A")
    cloud(ax, 31, 13.5, "A", label="left"); cloud(ax, 78.2, 13.5, "A")
    arrow(ax, (21.6, 26), (26.6, 19.3), lw=.6); arrow(ax, (87.6, 26), (82.6, 19.3), lw=.6)
    arrow(ax, (37.7, 12.8), (51, 20.5), COLOR["A"], rad=-.2)
    bar(ax, (71.5, 12.8), (59, 20.5), COLOR["A"], rad=.2)
    caption(ax, "Upstream A opens, downstream A closes")


def relay_effect(ax):
    line(ax, [3, 5.5, 5.5, 9.5, 9.5, 12], [26, 26, 20, 20, 26, 26], lw=.7)
    for i in range(5):
        x = 18 + 7.4*i
        cell(ax, x, 26, 3.2, lw=.45)
        if i == 2:
            for k in range(3):
                token(ax, x, 18.5 - 4.6*k, "A", 3.2)
    arrow(ax, (20, 36), (46, 36), lw=.6)
    caption(ax, "Pulse relayed")


SCENES = {
    "001": (aggregation_rule, aggregation_effect), "002": (sizing_rule, sizing_effect),
    "003": (sorting_rule, sorting_effect), "004": (shell_rule, shell_effect),
    "109": (migration_rule, migration_effect), "123": (patrol_rule, patrol_effect),
    "009": (axis_rule, axis_effect), "014": (organizer_rule, organizer_effect),
    "017": (spots_rule, spots_effect), "102": (rod_rule, rod_effect),
    "020": (domains_rule, domains_effect), "023": (patch_rule, patch_effect),
    "104": (gradient_rule, gradient_effect), "025": (lineage_rule, lineage_effect),
    "032": (population_rule, population_effect), "101": (zonation_rule, zonation_effect),
    "105": (synchrony_rule, synchrony_effect), "108": (wave_rule, wave_effect),
    "110": (relay_rule, relay_effect),
}


# Page --------------------------------------------------------------------------------------

def canvas(fig, left, top, width, height=SIDE, content=None, background=None, trim=(0, 0), zoom=1):
    """A panel in page points, on the white page unless a background color is given.
    A narrower content width is centered in the panel.

    trim removes unused points above and below the drawing without rescaling it.
    zoom enlarges the panel on the page. Follow the drawing with enlarge().
    """
    height -= sum(trim)
    fw, fh = fig.get_size_inches()*72
    pad = 0 if content is None else (width - content)/2
    box = [left/fw, 1 - (top + zoom*height)/fh, zoom*width/fw, zoom*height/fh]
    if background:
        fig.add_artist(Rectangle(box[:2], box[2], box[3], transform=fig.transFigure,
                                 facecolor=background, edgecolor="none", zorder=-1))
    ax = fig.add_axes(box)
    ax.set(xlim=(-pad, width - pad), ylim=(height + trim[0], trim[0]))
    ax.ground = background or "white"
    ax.set_axis_off()
    return ax


def enlarge(ax, zoom):
    """Scale type, strokes, markers and arrowheads with a zoomed panel."""
    for text in ax.texts:
        text.set_fontsize(text.get_fontsize()*zoom)
    for line in ax.lines:
        line.set_linewidth(line.get_linewidth()*zoom)
        line.set_markersize(line.get_markersize()*zoom)
        line.set_markeredgewidth(line.get_markeredgewidth()*zoom)
    for patch in ax.patches:
        patch.set_linewidth(patch.get_linewidth()*zoom)


def mechanism_pair(fig, case, center, top, zoom, header=8.6):
    """Draw the main-figure cell rule and tissue effect, enlarged, on a supplement page.

    center and top are figure fractions. Returns the bottom edge as a figure fraction.
    """
    fw, fh = fig.get_size_inches()*72
    left = center*fw - zoom*(RULE + 1 + SIDE)/2
    y = (1 - top)*fh
    for (name, draw), x, width in zip((("Cell rule", SCENES[case][0]), ("Tissue effect", SCENES[case][1])),
                                      (0, RULE + 1), (RULE, SIDE)):
        fig.text((left + zoom*(x + width/2))/fw, 1 - (y + header*.5)/fh, name, ha="center", va="center",
                 fontsize=header, color=MUTED)
        ax = canvas(fig, left + zoom*x, y + header + 4, width, zoom=zoom)
        draw(ax)
        enlarge(ax, zoom)
        ax.set_gid(f"task-{case}-{name.split()[0].lower()}")
    return 1 - (y + header + 4 + zoom*SIDE)/fh


def problems(fig):
    """Labels that leave their panel, overlap another label, or are touched by a line, arrow or token."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    point = fig.dpi/72
    found = []
    for group in (fig.texts, *(ax.texts for ax in fig.axes)):
        boxes = [(t, t.get_window_extent(renderer)) for t in group if t.get_visible()]
        for i, (text, box) in enumerate(boxes):
            frame = (fig.bbox if text in fig.texts else text.axes.bbox).padded(1)
            if not (frame.contains(*box.min) and frame.contains(*box.max)):
                found.append(f"Label leaves its panel: {text.get_text()!r}")
            found += [f"Overlapping labels: {text.get_text()!r} / {other.get_text()!r}"
                      for other, other_box in boxes[:i] if box.overlaps(other_box)]
    for ax in fig.axes:
        marks = []  # (name, display points, clearance in pixels)
        for patch in ax.patches:
            if patch.get_gid() in ("shaft", "head", "bar"):
                path = patch.get_transform().transform_path(patch.get_path())
                for polygon in path.to_polygons(closed_only=False):
                    marks.append(("arrow", _dense(polygon), .5*point))
        for item in ax.lines:
            xy = ax.transData.transform(item.get_xydata())
            if item.get_linestyle() == "None":
                marks.append(("token", xy, (item.get_markersize()/2 + .4)*point))
            else:
                marks.append(("line", _dense(xy), .5*point))
        for text in ax.texts:
            if text.get_zorder() >= 6:  # written on a cell body
                continue
            box = text.get_window_extent(renderer)
            (x0, y0), (x1, y1) = box.min, box.max
            for name, xy, gap in marks:
                dx = np.maximum(np.maximum(x0 - xy[:, 0], xy[:, 0] - x1), 0)
                dy = np.maximum(np.maximum(y0 - xy[:, 1], xy[:, 1] - y1), 0)
                if np.any(np.hypot(dx, dy) < gap):
                    found.append(f"{ax.get_gid() or ''}: {name} touches {text.get_text()!r}")
                    break
        found += [f"{ax.get_gid() or ''}: {problem}" for problem in crowded_bars(ax) + crowded_ends(ax) + touching_tokens(ax)]
    return found


def crowded_bars(ax, gap=2.4):
    """Inhibition bars closer than gap canvas points to another line, arrowhead, token or cell outline."""
    to_canvas = ax.transData.inverted().transform

    def outline(patch):
        path = patch.get_transform().transform_path(patch.get_path())
        return [_dense(to_canvas(polygon), .4) for polygon in path.to_polygons(closed_only=False)]

    found = []
    for bar in [p for p in ax.patches if p.get_gid() == "bar"]:
        points = np.concatenate(outline(bar))
        others = [(p.get_gid(), xy) for p in ax.patches if p is not bar and p is not bar.shaft
                  and (p.get_gid() in ("shaft", "head", "bar") or isinstance(p, Circle) and p.get_gid() != "halo")
                  for xy in outline(p)]
        others += [("line", _dense(item.get_xydata(), .4)) for item in ax.lines if len(item.get_xydata()) > 1]
        nearest = min(((np.hypot(*(points[:, None] - xy[None]).transpose(2, 0, 1)).min(), name)
                       for name, xy in others), default=(gap, ""))
        tokens = [(np.hypot(*(points - xy).T).min() - radius, "token") for xy, radius in _tokens(ax)]
        distance, name = min([nearest, *tokens])
        if distance < gap:
            x, y = points.mean(axis=0)
            found.append(f"bar at ({x:.0f}, {y:.0f}) is {distance:.1f} pt from a {name or 'cell'}")
    return found


def _tokens(ax):
    """Center and radius, in canvas points, of every ligand token and stalk tip."""
    scale = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])*72/ax.figure.dpi
    return [(item.get_xydata()[0], item.get_markersize()/2/scale) for item in ax.lines
            if len(item.get_xydata()) == 1 and item.get_marker() not in ("None", "", None, "*")]


def touching_tokens(ax, gap=.5):
    """Ligand tokens closer than gap canvas points to one another."""
    tokens = _tokens(ax)
    return [f"tokens at ({a[0]:.0f}, {a[1]:.0f}) and ({b[0]:.0f}, {b[1]:.0f}) are {np.hypot(*(a - b)) - ra - rb:.1f} pt apart"
            for i, (a, ra) in enumerate(tokens) for b, rb in tokens[:i] if np.hypot(*(a - b)) - ra - rb < gap]


def crowded_ends(ax, gap=2.6):
    """Arrow and bar ends closer than gap canvas points to a ligand token or stalk tip."""
    to_canvas = ax.transData.inverted().transform
    found = []
    for patch in ax.patches:
        if patch.get_gid() not in ("shaft", "head"):
            continue
        vertices = to_canvas(patch.get_transform().transform(patch.get_path().vertices))
        ends = [vertices[0]] if patch.get_gid() == "head" else [vertices[0], vertices[-1]]
        for xy, radius in _tokens(ax):
            distance = min(np.hypot(*(end - xy)) for end in ends) - radius
            if distance < gap:
                found.append(f"arrow end is {distance:.1f} pt from the token at ({xy[0]:.0f}, {xy[1]:.0f})")
    return found


def _dense(xy, step=2):
    xy = np.asarray(xy, float)
    steps = np.maximum(1, np.ceil(np.hypot(*np.diff(xy, axis=0).T)/step).astype(int))
    return np.concatenate([np.linspace(a, b, n, endpoint=False) for a, b, n in zip(xy[:-1], xy[1:], steps)] + [xy[-1:]])


def check_text(fig):
    """Every label stays inside its panel, clear of other labels and of every line, arrow and token."""
    found = problems(fig)
    if found:
        raise ValueError("\n".join(found))


def main():
    source = json.loads((REFERENCE/"survey_task_grid_centered.json").read_text())
    categories = source["settings"]["categories"]
    from atlas import ENDPOINTS      # the tasks of the figure. SCENES also keeps drawings of tasks taken out of it
    names = {p["survey"]: p["label"] for p in source["panels"] if not p.get("placeholder") and p["survey"] in ENDPOINTS}
    assert set(names) == set(ENDPOINTS) <= set(SCENES)
    columns = ((0, 5), (1, 3), (2, 4))   # two families per column
    rows = max(sum(sum(t in names for t in categories[i]["members"]) for i in families) for families in columns)
    height = 2*MARGIN + HEADER + 2*16 + rows*ROW + 4 + KEY
    diagram.apply_style()
    mpl.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None})
    fig = plt.figure(figsize=(WIDTH/72, height/72), facecolor="white")

    def label(x, y, value, size, **kwargs):
        return fig.text(x/WIDTH, 1 - y/height, value, va="center", fontsize=size, color=INK, **kwargs)

    shown = []
    for col, families in enumerate(columns):
        left = MARGIN + col*(COLUMN + GAP)
        label(left + RULE/2, MARGIN + 4, "Cell rule", 6.5, ha="center")
        label(left + RULE + 1 + SIDE/2, MARGIN + 4, "Tissue effect", 6.5, ha="center")
        y = MARGIN + HEADER
        count = sum(sum(t in names for t in categories[i]["members"]) for i in families)
        extra = (rows - count)*ROW/(count - 1)
        seen = 0
        for i in families:
            group = categories[i]
            label(left, y + 5, chr(65 + i), 9.5, weight="bold")
            label(left + 10, y + 5, group["name"], 8.5, weight="bold")
            fig.add_artist(Rectangle((left/WIDTH, 1 - (y + 12.6)/height), COLUMN/WIDTH, 1.6/height,
                                     transform=fig.transFigure, facecolor=group["color"], edgecolor="none"))
            y += 16
            for case in group["members"]:
                if case not in names:
                    continue
                shown.append(case)
                label(left, y + 4, names[case], 6.8, weight="bold").set_gid(f"task-{case}-title")
                rule, effect = SCENES[case]
                ax = canvas(fig, left, y + 9, RULE); rule(ax); ax.set_gid(f"task-{case}-rule")
                ax = canvas(fig, left + RULE + 1, y + 9, SIDE); effect(ax); ax.set_gid(f"task-{case}-effect")
                seen += 1
                y += ROW + (extra if seen < count else 0)
            y += 4
    assert len(shown) == len(set(shown)) == len(ENDPOINTS)

    # Symbol key in a strip below the grid.
    fw, fh = WIDTH, height
    key = fig.add_axes([MARGIN/fw, 0, (WIDTH - 2*MARGIN)/fw, KEY/fh])
    key.set(xlim=(0, WIDTH - 2*MARGIN), ylim=(KEY, 0)); key.set_axis_off()
    y = 6
    x = 0
    words(key, x, y, "Secreted ligands", size=6, align="left"); x += 50
    for name in "ABCD":
        token(key, x, y, name, 3.6); words(key, x + 4, y, name, size=6, align="left"); x += 15
    x += 12
    for kind, name in (("A", "A"), ("B", "B")):
        cell(key, x, y, 3.6, kind); x += 6
    words(key, x, y, "Cell types", size=6, align="left"); x += 42
    arrow(key, (x, y), (x + 13, y)); words(key, x + 16, y, "Activates", size=6, align="left"); x += 56
    bar(key, (x, y), (x + 13, y)); words(key, x + 16, y, "Inhibits", size=6, align="left"); x += 52
    verb(key, x, y, "Italic", size=6, align="left"); words(key, x + 15, y, "Cell action", size=6, align="left"); x += 62
    cell(key, x, y, 3.2, "A"); stalk(key, x, y, 3.2, 0); words(key, x + 13, y, "Surface ligand", size=6, align="left")
    words(key, WIDTH - 2*MARGIN, y, "Ligand letters are task-specific", size=6, align="right")

    plotting.save_figure(fig, OUTPUT, formats=("pdf", "svg", "png"), dpi=400, transparent=False)
    check_text(fig)


if __name__ == "__main__":
    main()
