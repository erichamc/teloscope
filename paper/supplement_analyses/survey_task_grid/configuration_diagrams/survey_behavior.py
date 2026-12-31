# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Spatial target cartoons and qualitative trajectories for the survey supplement."""
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle

from biomarl.viz import task_diagram as d

FILLS = {**d.CELL_FILLS, "Tissue": d.CELL_FILLS["A"], "emitter": "#e7b76b",
         "S": "#deb987", "SC": "#9bbdb2", "SC1": "#9bbdb2", "SC2": "#a6a3cd",
         "C": "#da7fc8"}
SHORT = {"emitter": "E", "Tissue": "T"}
TEAL, PLUM = "#217889", "#93477b"
SECA_DARK = "#9c3a2c"  # a dark tone of the secA token color, for fields and outlines of secA


def patch(n, center, *, spacing=.5, columns=None):
    columns = columns or int(np.ceil(np.sqrt(n)))
    row, col = np.divmod(np.arange(n), columns)
    points = np.column_stack((row*np.sqrt(3)/2, col + .5*(row % 2)))
    return center + spacing * (points - points.mean(axis=0))


def endpoints(key, start):
    """Return an illustrative target in simulator coordinates (y, x)."""
    end = {k: pts.copy() for k, pts in start.items()}
    if key == "002":
        end["A"] = np.concatenate([patch(6, (y, x), columns=3)
                                   for y in (2.8, 7.2) for x in (1.7, 5, 8.3)])
    elif key == "003":
        end = {"A": patch(16, (3, 3)), "B": patch(16, (7, 7))}
    elif key == "004":
        angle = np.arange(16)*2*np.pi/16
        end = {"A": patch(16, (5, 5)), "B": 5 + 1.45*np.stack([np.sin(angle), np.cos(angle)], axis=1)}
    elif key == "014":
        pts = start["A"]
        ids = [np.flatnonzero(pts[:, 0] < 5)[0], np.flatnonzero(pts[:, 0] > 5)[0]]
        end = {"A": np.delete(pts, ids, axis=0), "B": pts[ids]}
    elif key == "017":
        pts = start["A"]
        chosen = []
        for i in np.lexsort((pts[:, 0], pts[:, 1])):
            if all(np.linalg.norm(pts[i] - pts[j]) > .81 for j in chosen):
                chosen.append(i)
        end = {"A": np.delete(pts, chosen, axis=0), "B": pts[chosen]}
    elif key == "102":
        end["A"] = patch(57, (5, 5), columns=19)
    elif key == "109":
        emitter = start["emitter"][0]
        offsets = patch(225, (0, 0), columns=15)
        candidates = emitter + offsets
        distance = np.linalg.norm(offsets, axis=1)
        valid = (distance >= .5-1e-8) & np.all((candidates >= .25) & (candidates <= 9.75), axis=1)
        near = candidates[valid][np.argsort(distance[valid])]
        end["A"] = near[:len(start["A"])]
    elif key == "023":
        end["A"] = patch(100, (5, 5))
    elif key in {"104", "101"}:
        sites = np.array([(y+.5, x+1.5) for x in range(9) for y in range(10)])
        if key == "104":
            end["A"] = sites
        else:
            # Three equal-width scoring zones, each with 30 differentiated cells.
            x = np.repeat([1.05, 2.02, 3.0, 3.95, 4.95, 5.95, 6.95, 7.95, 8.95], 10)
            sites[:, 1] = x
            keep = np.zeros(90, dtype=bool)
            rng = np.random.default_rng(101)
            for zone, count in enumerate([6, 15, 24]):
                keep[30*zone+rng.choice(30, count, replace=False)] = True
            end = {"S": start["S"], "A": sites[keep], "B": sites[~keep]}
    return end


def spatial(ax, key, config, start):
    end = endpoints(key, start)
    radii = {n: t["physics"]["cell_radius"] for n, t in config["types"].items()}
    # Crop the same square in both frames when the tissue occupies a small patch.
    span = {"009": 4, "020": 4.7, "004": 5.5, "017": 7.4, "023": 7}.get(key, 10)
    center = np.array((5, 4) if key == "020" else (5, 5))
    origin = center - span/2
    if key == "109":
        # The corresponding progression triptych is displayed with a vertical flip.
        def flip(groups):
            return {n: np.column_stack((10-pts[:, 0], pts[:, 1])) for n, pts in groups.items()}
        start, end = flip(start), flip(end)
    side, top = 66, 52
    for index, (left, groups) in enumerate([(0, start), (85, end)]):
        d.label(ax, (left+side/2, top-9), ("Start", "High reward")[index])
        pts = {name: xy-origin for name, xy in groups.items()}
        fills = dict(FILLS)
        rs = dict(radii)
        if key == "009" and index:
            # Tint cells by the ambient field sampled at their positions.
            rows = pts.pop("A")
            for j, xy in enumerate(rows):
                name = f"p{j}"
                f = np.clip((xy[1]/span-.24)/.53, 0, 1)
                fills[name] = (1-f)*np.array(to_rgb(FILLS["A"])) + f*np.array(to_rgb(SECA_DARK))
                pts[name], rs[name] = [xy], radii["A"]
        if key == "020" and index:
            rows = pts.pop("Tissue")
            zones = np.clip(((rows[:, 1]+origin[1]-2)*3/4).astype(int), 0, 2)
            for j, sig in enumerate(("secA", "secB", "secC")):
                pts[sig] = rows[zones == j]
                fills[sig], rs[sig] = d.SIGNALS[sig].color, radii["Tissue"]
        d.population_snapshot(ax, (left, top), side, world_size=(span, span),
                              positions=pts, radii=rs, fills=fills)
        if index and key == "023":
            ax.add_patch(Circle((left+side/2, top+side/2), .85*side/span,
                                fc=d.SIGNALS["secA"].color, ec=SECA_DARK, lw=.5, alpha=.78))
        if index and key == "104":
            for j in range(60):
                ax.add_patch(Rectangle((left+j*side/60, top), side/60, side,
                                       fc=d.SIGNALS["secA"].color, ec="none", alpha=.75*(1-j/59)))
    d.link(ax, (69, top+side/2), (81.5, top+side/2))


def trajectory(ax, key):
    def graph(y, height, ylabel, final=False):
        plot = d.behavior_axes(ax, (37, y, 109, height), ylabel=ylabel)
        if final:
            plot.set_xlabel("Time", fontsize=d.BODY_SIZE, color=d.INK, labelpad=2)
        return plot

    if key in {"001", "110"}:
        t = np.linspace(0, 1, 401)
        if key == "001":
            cue = (t > .32) & (t < .67)
            response = .16 + .68 * (np.tanh((t-.38)/.07)-np.tanh((t-.74)/.07))/2
            label = "Neighbors\nper cell"
        else:
            cue = (t < .12) | ((t > .68) & (t < .83))
            response = ((t > .12) & (t < .24)) | ((t > .8) & (t < .95))
            label = "Far-edge\nsecA release"
        for y, h, values, name, color, final in [
            (42, 22, cue, "Cue", d.MUTED, False),
            (81, 30, response, label, TEAL, True),
        ]:
            plot = graph(y, h, name, final)
            plot.plot(t, values, color=color, lw=1.25)
            plot.set(xlim=(0, 1), ylim=(-.06, 1.06))
            if key == "001":
                if final:
                    plot.set_yticks([.16, .84], labels=["Few", "Many"])
                else:
                    plot.set_yticks([0, 1], labels=["Low", "High"])
    elif key in {"105", "108"}:
        d.label(ax, (13,76), "secA release", rotation=90)
        t = np.linspace(0, 2.5, 300)
        for site, y, phase, color in [(1, 42, 0, TEAL), (2, 83, .28 if key == "108" else 0, PLUM)]:
            plot = graph(y, 29, f"Site {site}", site == 2)
            plot.plot(t, .5+.43*np.sin(2*np.pi*(t-phase)), color=color, lw=1.25)
            plot.set(xlim=(0, 2.5), ylim=(0, 1))
    else:
        plot = graph(51, 60, "Cell count", True)
        if key == "025":
            time = [0, .13, .25, .4, .57, .7, .84, 1]
            for values, color in [([0,5,14,31,42,46,48,48], TEAL),
                                  ([0,2,6,17,31,41,47,48], PLUM)]:
                plot.step(time, values, where="post", color=color, lw=1.2)
            plot.axhline(48, color=d.MUTED, ls=":", lw=.6, zorder=0)
            plot.text(.97, 53, "Target 48 each", ha="right", fontsize=d.BODY_SIZE, color=d.MUTED)
            plot.set_ylim(-1, 64)
        else:
            if key == "032":
                x = [0,.10,.21,.31,.43,.52,.59,.66,.74,.84,.94,1]
                vals = [29,40,52,61,64,64,44,51,58,63,64,64]
                instant, tip = .59, 54
                plot.axhline(64, lw=.6, ls=":", color=d.MUTED)
                plot.text(.99, 68, "Target 64", ha="right", fontsize=d.BODY_SIZE, color=d.MUTED)
            else:
                x = [0,.28,.3,.36,.43,.50,.57,.67,.74,.86,1]
                vals = [0,0,2,3,8,12,10,5,2,0,0]
                instant, tip = .30, 2
                plot.set_ylabel("C cell count", fontsize=d.BODY_SIZE)
            plot.step(x, vals, where="post", color="#ae469f" if key == "123" else TEAL, lw=1.2)
            plot.annotate("Perturb", (instant,tip), xytext=(0,16), textcoords="offset points",
                          ha="center", va="bottom", fontsize=d.BODY_SIZE)
            d.dart_patch(plot, (0,14), (0,2), transform=d.offset_points(plot, (instant,tip)), clip_on=False)
            plot.set_ylim((21,85) if key=="032" else (-.5,16))
        plot.set_xlim(0, 1)
