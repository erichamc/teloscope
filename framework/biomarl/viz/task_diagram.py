# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Task configuration illustrations for BioMARL manuscript figures, drawn in page points.

Use a panel with equal aspect and size width/72 by height/72 inches at export.
The origin is at the upper left. Text, strokes and markers use printer's points.
Drawing on a supplied axis leaves figure assembly and export to the caller.
"""
from dataclasses import dataclass
from math import cos, hypot, isfinite, radians, sin

import matplotlib as mpl
from matplotlib.bezier import inside_circle, split_path_inout
from matplotlib.markers import MarkerStyle
from matplotlib.patches import ArrowStyle, Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath, TextToPath
from matplotlib.transforms import Affine2D, Bbox, ScaledTranslation

from biomarl.viz import plotting

BODY_SIZE = 6
INK = "#24323a"
MUTED = "#485963"
CELL_FILLS = {"A": "#a1dcea", "B": "#e6c5df"}


@dataclass(frozen=True)
class Signal:
    marker: str
    color: str


# Token colors follow the glow of each field in the rollout renderer (secA red, secB blue,
# secC green, secD amber), so a drawing and the frames beside it name a ligand by one color.
SIGNALS = {
    "secA": Signal("o", "#ce6453"),
    "secB": Signal("D", "#6487c0"),
    "secC": Signal("^", "#64a861"),
    "secD": Signal("s", "#d6a047"),
}


LIGAND_MARKERS = {"surfA": "o", "surfB": "s", "surfC": "^", "ligK": "D", "ligA": "v"}
# Marker sizes that give every token shape the visual weight of a circle of the same nominal size.
MARKER_WEIGHT = {"o": 1.0, "s": 0.88, "D": 0.80, "^": 1.08, "v": 1.08}
# Offsets, in token diameters, of the marks in a small cloud of one secreted signal.
CLOUD = {1: [(0, 0)], 2: [(-.62, .22), (.62, -.22)], 3: [(-.66, .50), (.66, .40), (-.04, -.62)],
         4: [(-.70, .62), (.70, .52), (-.58, -.66), (.74, -.60)]}
# Wider shapes are spread further, so the marks of a cloud never touch.
CLOUD_SPREAD = {"o": 1.12, "D": 1.15, "s": 1.25, "^": 1.3, "v": 1.3}
HEAD = 4.6


def apply_style():
    """Set print typography for configuration figures, including math variables."""
    plotting.apply_style()
    plotting.set_plot_params(font_family="Helvetica", font_size=BODY_SIZE)
    mpl.rcParams.update({
        "font.family": "Helvetica", "mathtext.fontset": "custom",
        "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic",
        "mathtext.bf": "Helvetica:bold", "mathtext.bfit": "Helvetica:italic:bold",
        "mathtext.sf": "Helvetica", "mathtext.cal": "Helvetica:italic",
        "mathtext.tt": "Helvetica", "svg.fonttype": "none", "savefig.bbox": None,
    })


def canvas(ax, width, height):
    ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal")
    ax.set_axis_off()


def content_bounds(ax):
    """Visible column contents in canvas coordinates, including inset plot labels.

    The upper-left canvas has increasing y down the page. The y0 and y1 of
    the returned box are its top and bottom. Exclude the empty canvas frame.
    """
    renderer = ax.figure.canvas.get_renderer()
    artists = [*ax.texts, *ax.lines, *ax.patches, *ax.collections, *ax.images]
    boxes = [artist.get_tightbbox(renderer) for artist in artists if artist.get_visible()]
    boxes.extend(child.get_tightbbox(renderer) for child in ax.child_axes if child.get_visible())
    bounds = Bbox.union([b for b in boxes if b is not None and all(map(isfinite, b.extents))])
    xy = ax.transData.inverted().transform(bounds.get_points())
    return Bbox.from_extents(*xy.min(axis=0), *xy.max(axis=0))


def center_column(ax, *, top, bottom):
    """Center the drawn contents within a row body without scaling its symbols."""
    bounds = content_bounds(ax)
    delta_y = (top + bottom - bounds.y0 - bounds.y1) / 2
    # Moving the complete axes also moves child plots and their tick labels.
    figure_coords = ax.transData + ax.figure.transFigure.inverted()
    dy = figure_coords.transform((0, delta_y))[1] - figure_coords.transform((0, 0))[1]
    ax.set_position(ax.get_position().translated(0, dy))


def balance_column_gaps(left, middle, right):
    """Move the middle artwork so the visible gaps to its neighbors are equal."""
    in_figure = middle.figure.transFigure.inverted()
    bounds = [content_bounds(ax).transformed(ax.transData + in_figure)
              for ax in (left, middle, right)]
    left_gap = bounds[1].xmin - bounds[0].xmax
    right_gap = bounds[2].xmin - bounds[1].xmax
    middle.set_position(middle.get_position().translated((right_gap - left_gap) / 2, 0))


def behavior_axes(canvas_ax, bounds, *, ylabel):
    """Add a labeled data axis inside a point-based canvas (left, top, width, height)."""
    x, y, width, height = bounds
    left, right = canvas_ax.get_xlim()
    bottom, top = canvas_ax.get_ylim()
    ax = canvas_ax.inset_axes(((x-left)/(right-left), (bottom-y-height)/(bottom-top),
                               width/(right-left), height/(bottom-top)))
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set(color=MUTED, linewidth=plotting.SPINE_WIDTH)
    ax.grid(False)
    ax.set(xticks=[], yticks=[])
    ax.tick_params(labelsize=BODY_SIZE, colors=INK, length=plotting.TICK_LENGTH, width=plotting.TICK_WIDTH, pad=plotting.TICK_PAD)
    ax.set_ylabel(ylabel, fontsize=BODY_SIZE, color=INK, labelpad=2)
    return ax


def population_snapshot(ax, xy, width, *, world_size, positions, radii, fills=None):
    """Draw one spatial cartoon using simulator (y, x) positions and cell radii."""
    x, y = xy
    world_height, world_width = world_size
    scale = width / world_width
    frame = Rectangle(xy, width, world_height * scale, facecolor="white",
                      edgecolor="#9aa9ad", linewidth=.55)
    ax.add_patch(frame)
    for name, points in positions.items():
        for cy, cx in points:
            cell_body = Circle((x + cx*scale, y + cy*scale), radii[name]*scale,
                               fc=(CELL_FILLS if fills is None else fills)[name], ec=INK, lw=.4)
            ax.add_patch(cell_body)
            cell_body.set_clip_path(frame)


def label(ax, xy, value, *, size=BODY_SIZE, align="center", valign="center", color=INK, **kwargs):
    return ax.text(*xy, value, ha=align, va=valign, fontsize=size,
                   color=color, linespacing=1.15, **kwargs)


def cell(ax, xy, name="", *, radius=10, fill=None, trainable=True):
    """Draw a representative cell and identify configured non-learning types."""
    body = Circle(xy, radius, fc=fill or CELL_FILLS.get(name, "#e4eaec"),
                  ec=INK, lw=0.85, zorder=3)
    ax.add_patch(body)
    if name:
        label(ax, xy, name, weight="bold", zorder=4)
    if not trainable:
        label(ax, (xy[0] - radius - 2.5, xy[1]), "NPC", align="right")
    return body


def _token(shape):
    """A token outline with rounded corners."""
    return MarkerStyle(shape, joinstyle="round")


def signal(ax, xy, channel, *, size=4, zorder=4):
    """Draw one extracellular signal token. Pass a Signal for a custom identity.

    The size is the diameter of the circle token in points. Other shapes are
    scaled to the same visual weight.
    """
    style = SIGNALS[channel] if isinstance(channel, str) else channel
    return ax.plot(*xy, marker=_token(style.marker), ms=size*MARKER_WEIGHT.get(style.marker, 1),
                   mfc=style.color, mec=INK, mew=max(.3, .1*size), ls="none", zorder=zorder)[0]


def signal_cloud(ax, xy, channel, *, count=3, size=4, zorder=4):
    """Draw a few tokens of one secreted signal as a small cloud centered at xy.

    Use a cloud where the drawing shows a released pool of the signal, and a
    single token where the mark names the signal, as in a key or a label.
    The number of marks carries no concentration information.
    """
    x, y = xy
    style = SIGNALS[channel] if isinstance(channel, str) else channel
    step = size*CLOUD_SPREAD.get(style.marker, 1.3)
    return [signal(ax, (x + dx*step, y + dy*step), channel, size=size, zorder=zorder) for dx, dy in CLOUD[count]]


def link(ax, start, end, *, sensing=False, color=None, lw=0.85, head=HEAD):
    """Draw a solid arrow with a notched head. Sensing links point toward the observer."""
    return dart(ax, start, end, head=head, lw=lw, color=color or (MUTED if sensing else INK), zorder=2)


def regulation(ax, start, end, *, inhibit=False, color=INK, rad=0.0, lw=0.95, dashed=False, casing=None):
    """Draw a regulatory link: an arrowhead for activation or a flat bar for inhibition.

    Use the color of the regulating signal. A nonzero rad bends the shaft.
    """
    if inhibit:
        return tee(ax, start, end, color=color, lw=lw, bend=rad, dashed=dashed, casing=casing, zorder=5)
    return dart(ax, start, end, head=HEAD, color=color, lw=lw, bend=rad, dashed=dashed, casing=casing, zorder=5)


def _shaft(ax, vertices, *, color, lw, dashed, casing, zorder):
    """Stroke a straight or cubic shaft. A casing in the background color opens a gap in the lines beneath."""
    codes = [MplPath.MOVETO] + ([MplPath.CURVE4]*3 if len(vertices) == 4 else [MplPath.LINETO])
    path = MplPath(vertices, codes)
    if casing is not None:
        ax.add_patch(PathPatch(path, fill=False, edgecolor=casing, linewidth=lw + 2.2, capstyle="butt",
                               zorder=zorder - .01, gid="casing"))
    shaft = PathPatch(path, fill=False, edgecolor=color, linewidth=lw, capstyle="butt", joinstyle="round",
                      linestyle=(0, (2.6, 1.8)) if dashed else "-", zorder=zorder, gid="shaft")
    ax.add_patch(shaft)
    return shaft


def _controls(start, tip, bend):
    """Cubic control points of a shaft bowed sideways by bend times its length."""
    (x0, y0), (x1, y1) = start, tip
    # Quadratic control point for a canvas whose y axis points down the page.
    control = ((x0 + x1)/2 - bend*(y1 - y0), (y0 + y1)/2 + bend*(x1 - x0))
    return ((x0 + 2*(control[0] - x0)/3, y0 + 2*(control[1] - y0)/3),
            (x1 + 2*(control[0] - x1)/3, y1 + 2*(control[1] - y1)/3))


def _dart_outline(tip, tail, head):
    """The four corners of a notched head at tip pointing away from tail, and the unit vector along it."""
    ux, uy = tip[0] - tail[0], tip[1] - tail[1]
    norm = hypot(ux, uy)
    ux, uy = ux/norm, uy/norm
    bx, by = tip[0] - head*ux, tip[1] - head*uy
    notch = (bx + 0.3*head*ux, by + 0.3*head*uy)
    return [tuple(tip), (bx - 0.4*head*uy, by + 0.4*head*ux), notch, (bx + 0.4*head*uy, by - 0.4*head*ux)], (ux, uy)


def dart_head(ax, tip, tail, *, head=3.4, color=INK, casing=None, zorder=4):
    """Draw the notched head of dart alone, at tip and pointing away from tail.

    Use it where a drawing supplies its own shaft, such as an arc, an elbow or
    a striped stem. Head length is in canvas points. Returns the point at which
    that shaft should end, just inside the notch.
    """
    wings, (ux, uy) = _dart_outline(tip, tail, head)
    if casing is not None:
        ax.add_patch(Polygon(wings, closed=True, facecolor=casing, edgecolor=casing, linewidth=1.6,
                             joinstyle="round", zorder=zorder - .01, gid="casing"))
    ax.add_patch(Polygon(wings, closed=True, facecolor=color, edgecolor="none", zorder=zorder, gid="head"))
    # Slight overlap keeps a seam from appearing where the shaft meets the head.
    notch = wings[2]
    return (notch[0] + 0.1*head*ux, notch[1] + 0.1*head*uy)


def dart(ax, start, tip, *, head=3.4, color=INK, lw=0.65, bend=0.0, dashed=False, both=False, casing=None,
         zorder=4):
    """Draw the notched dart of the Figure 1 and Figure 3 cell drawings.

    Head length is in canvas points and shaft width in printer's points. A
    nonzero bend bows the shaft sideways by that fraction of its length, with
    the same sign convention on the page as Matplotlib's arc3 connection.
    Set both for a head at each end. Give the background color as casing where
    the arrow passes over another line, to leave a visible gap in that line.
    """
    first, second = _controls(start, tip, bend)
    style = dict(head=head, color=color, casing=casing, zorder=zorder)
    shaft_end = dart_head(ax, tip, second if bend else start, **style)
    shaft_start = dart_head(ax, start, first if bend else tip, **style) if both else start
    vertices = [shaft_start, first, second, shaft_end] if bend else [shaft_start, shaft_end]
    return _shaft(ax, vertices, color=color, lw=lw, dashed=dashed, casing=casing, zorder=zorder)


class Dart(ArrowStyle._Base):
    """The notched dart as a Matplotlib arrow style, for arrows placed in data coordinates.

    Matplotlib strokes the whole outline of an arrow patch, which would round
    the head. The shaft and the head are therefore two patches: one with
    Dart("shaft") and one with Dart("head") at zero line width, as dart_patch
    draws them. The mutation scale of the patch is the head length in points.
    """

    def __init__(self, part="shaft"):
        if part not in ("shaft", "head"):
            raise ValueError("Expected 'shaft' or 'head'")
        self.part = part
        super().__init__()

    def transmute(self, path, mutation_size, linewidth):
        tip = tuple(path.vertices[-1])
        # The last control point gives the direction in which a curved shaft arrives.
        tail = next((tuple(v) for v in path.vertices[-2::-1] if hypot(v[0] - tip[0], v[1] - tip[1]) > 1e-9), None)
        if tail is None:
            return MplPath([tip, tip]), False
        if self.part == "head":
            wings, _ = _dart_outline(tip, tail, mutation_size)
            return MplPath([*wings, wings[0]], closed=True), True
        try:
            shaft, _ = split_path_inout(path, inside_circle(*tip, 0.6*mutation_size))
        except ValueError:  # The arrow is shorter than its head.
            return MplPath([tip, tip]), False
        return shaft, False


def dart_patch(ax, start, tip, *, head=3.4, color=INK, lw=0.65, dashed=False, zorder=4, **kwargs):
    """Draw the notched dart between two points of a data axes, with its head and stroke in points.

    Use dart on a page-point canvas and this function where the two axes have
    different scales. Further keywords go to both patches, for example a
    transform or a connection style. A linestyle applies to the shaft alone.
    """
    linestyle = kwargs.pop("linestyle", (0, (2.6, 1.8)) if dashed else "-")
    shaft, tip_patch = (
        FancyArrowPatch(start, tip, arrowstyle=Dart(part), mutation_scale=head, shrinkA=0, shrinkB=0,
                        facecolor=color, edgecolor=edge, linewidth=width, linestyle=style, capstyle="butt",
                        joinstyle="miter", zorder=zorder, **kwargs)
        for part, edge, width, style in (("shaft", color, lw, linestyle), ("head", "none", 0, "-")))
    ax.add_patch(shaft)
    ax.add_patch(tip_patch)
    return shaft, tip_patch


def offset_points(ax, xy):
    """A transform for positions measured in points from a data position, with y pointing up."""
    return Affine2D().scale(1/72) + ax.figure.dpi_scale_trans + ScaledTranslation(*xy, ax.transData)


def tee(ax, start, end, *, bar=3.6, color=INK, lw=0.65, bend=0.0, dashed=False, casing=None, zorder=4):
    """Draw an inhibition link: a shaft ending in a flat bar across its tip.

    The bar length is in canvas points. The shaft, bend and casing follow dart.
    """
    first, second = _controls(start, end, bend)
    toward = second if bend else start
    ux, uy = end[0] - toward[0], end[1] - toward[1]
    norm = hypot(ux, uy)
    ux, uy = ux/norm, uy/norm
    vertices = [start, first, second, end] if bend else [start, end]
    shaft = _shaft(ax, vertices, color=color, lw=lw, dashed=dashed, casing=casing, zorder=zorder)
    ends = [(end[0] - bar/2*uy, end[1] + bar/2*ux), (end[0] + bar/2*uy, end[1] - bar/2*ux)]
    if casing is not None:
        ax.add_patch(PathPatch(MplPath(ends), fill=False, edgecolor=casing, linewidth=lw + 2.6, capstyle="round",
                               zorder=zorder - .01, gid="casing"))
    cap = PathPatch(MplPath(ends), fill=False, edgecolor=color, linewidth=lw + .35, capstyle="round",
                    zorder=zorder, gid="bar")
    cap.shaft = shaft
    ax.add_patch(cap)
    return shaft


def field_halo(ax, xy, radius, channel, *, rings=6, strength=0.30):
    """Shade the reach of a secreted signal around its source, fading smoothly to the edge.

    strength is the opacity at the source.
    """
    style = SIGNALS[channel] if isinstance(channel, str) else channel
    alpha = 1 - (1 - strength)**(1/rings)
    for i in range(rings):
        ax.add_patch(Circle(xy, radius*(rings - i)/rings, fc=style.color, ec="none", alpha=alpha, zorder=1,
                            gid="halo"))


def _counted(count, noun):
    numbers = ("Zero", "One", "Two", "Three", "Four", "Five", "Six")
    number = numbers[count] if count < len(numbers) else str(count)
    return f"{number} {noun}" + ("" if count == 1 else "s")


def secreted_signals(ax, xy, channels, *, spacing=8, qualifier="", inline_label=False):
    """Center the field marks at xy, with a counted title above or a short label to the left."""
    x, y = xy
    channels = tuple(channels)
    first_x = x - spacing*(len(channels)-1)/2
    title = "Secreted signals" if inline_label else _counted(len(channels), "secreted signal")
    if qualifier:
        title += " " + qualifier
    if inline_label:
        label(ax, (first_x-6, y), title, align="right")
    else:
        label(ax, (x, y-10), title)
    for i, channel in enumerate(channels):
        signal(ax, (first_x + i*spacing, y), channel)


def action(ax, verb, arrows, *, label_xy, align="center"):
    """Draw solid source-to-target arrows and one italic verb beside their shafts.

    Use one call for producers sharing a field set. Use distinct calls when
    directions or capabilities differ, e.g. Secrete out and Uptake in.
    """
    for start, end in arrows:
        link(ax, start, end)
    return label(ax, label_xy, verb, style="italic", align=align)


def _ink_across_shaft(text, slope):
    """Glyph bounds relative to the text anchor, projected across a sloping shaft."""
    value, font = text.get_text(), text.get_fontproperties()
    advance = TextToPath().get_text_width_height_descent(value, font, ismath=False)[0]
    origin = -advance * {"left": 0, "center": 0.5, "right": 1}[text.get_ha()]
    # Font coordinates increase upward, while the illustration's y increases down.
    across = Affine2D.from_values(1, 0, slope, 1, origin, 0)
    return TextPath((0, 0), value, prop=font).get_extents(across)


def field_exchange(ax, paths, *, released, label_xy):
    """Draw secretion and optional uptake for producers sharing a released field set.

    Each path gives a cell anchor, a field anchor and the fields taken up.
    Both anchors mark the midpoint of a pair, or the shaft of a single arrow.
    """
    outward = []
    inward_by_fields = {}
    pair_spacing = 5
    for (cx, cy), (fx, fy), uptake_fields in paths:
        offset = pair_spacing / 2 if uptake_fields else 0
        outward.append(((cx + offset, cy), (fx + offset, fy)))
        if uptake_fields:
            inward = ((fx - offset, fy), (cx - offset, cy))
            inward_by_fields.setdefault(tuple(uptake_fields), []).append(inward)

    secrete = action(ax, "Secrete", outward, label_xy=label_xy)
    if inward_by_fields:
        secrete.set_verticalalignment("baseline")
    for fields, inward in inward_by_fields.items():
        (fx, fy), (cx, cy) = min(inward, key=lambda path: path[1][0])
        secrete_x, y = label_xy
        uptake = action(ax, "Uptake", inward, label_xy=(cx, y), align="right")
        uptake.set_verticalalignment("baseline")
        # Mirror Secrete's visible clearance on the left side of this arrow pair.
        slope = (fx - cx) / (fy - cy) if fy != cy else 0
        shaft_x = cx + slope * (y - cy)
        gap = secrete_x + _ink_across_shaft(secrete, slope).x0 - (shaft_x + pair_spacing)
        x = shaft_x - gap - _ink_across_shaft(uptake, slope).x1
        uptake.set_x(x)
        if set(fields) != set(released):
            note = "secA–D" if fields == ("secA", "secB", "secC", "secD") else ", ".join(fields)
            label(ax, (x, y + 8), note, align="right")


def surface_ligands(ax, sites, *, label_xy, markers=None, qualifier="", angles=None, compact=False, caption=None):
    """Label stalks on one or more cell bodies with an upright counted caption.

    Each site is (center, radius, expressed species). Group sites only when
    the species count is the same, or supply an explicit caption giving the
    count for each type. Positions and caption are in page points.
    """
    sites = list(sites)
    counts = {len(species) for _, _, species in sites}
    if not counts or 0 in counts:
        raise ValueError("A surface ligand group needs at least one expressed species")
    shapes = LIGAND_MARKERS if markers is None else markers
    if caption is None and len(counts) != 1:
        raise ValueError("Give a per-type caption for different ligand counts")
    for center, radius, species in sites:
        n = len(species)
        site_angles = angles
        if site_angles is None:
            site_angles = [90] if n == 1 else [135 - 90*i/(n-1) for i in range(n)]
        for angle, name in zip(site_angles, species, strict=True):
            surface_ligand(ax, center, radius, angle, shapes[name])
    if caption is not None:
        return label(ax, label_xy, caption)
    title = _counted(counts.pop(), "surface ligand")
    if compact:
        title = title.replace(" surface ", " surface\n")
    suffix = qualifier or ("on each type" if len(sites) > 1 else "")
    return label(ax, label_xy, (title + " " + suffix).rstrip())


def lifecycle_action(ax, verb, start, xy, *, fill=None, label_xy=None):
    """Connect an actor or shared bracket to labeled daughters or a loss symbol."""
    x, y = xy
    if verb == "Divide":
        division(ax, xy, fill=fill or "#e4eaec")
    elif verb == "Die":
        loss(ax, xy)
    else:
        raise ValueError("Expected Divide or Die")
    dx, dy = start[0]-x, start[1]-y
    distance = (dx*dx + dy*dy)**0.5
    end = (x+8*dx/distance, y+8*dy/distance)
    return action(ax, verb, [(start, end)], label_xy=label_xy or (x, y+11))


def division(ax, xy, *, fill="#e4eaec"):
    """Two small daughters. Use neutral fill for division available to several types."""
    x, y = xy
    for dx, dy in [(-3.4, 2.2), (3.4, -2.2)]:
        cell(ax, (x + dx, y + dy), radius=4.1, fill=fill)


def loss(ax, xy):
    x, y = xy
    ring = Circle(xy, 4.1, facecolor="none", edgecolor=INK, lw=.85)
    ax.add_patch(ring)
    ax.plot([x-4.1, x+4.1], [y+4.8, y-4.8], color=INK, lw=.85, solid_capstyle="round")
    return ring


def decay(ax, xy, channels):
    """A field-loss motif for the listed extracellular channels, centered at xy."""
    channels = tuple(channels)
    x, y = xy
    left = x - (6 * len(channels) + 17) / 2
    for i, channel in enumerate(channels):
        signal(ax, (left + 6*i, y), channel, size=3.7)
    tail = left + 6*len(channels)
    link(ax, (tail, y), (tail+10, y))
    loss(ax, (tail+16, y))
    label(ax, (x, y-10), "Decay", style="italic")


def _rate_arrow(ax, xy, shaft, head):
    x, y = xy
    end = x + shaft + head
    dart(ax, xy, (end, y), head=head)
    return end


def signal_with_rates(ax, xy, channel, diffusion, decay_rate, *, max_diffusion, max_decay):
    """Draw one secreted field with diffusion above decay beside the field marker.

    Shaft length is linear in each coefficient. Positive rates have identical
    arrowheads so even the shortest shaft has a recognizable tip.
    """
    x, y = xy
    signal(ax, xy, channel, size=4.6)
    label(ax, (x, y+10), channel)
    for dy, value, maximum in [(-3.8, diffusion, max_diffusion),
                               (3.8, decay_rate, max_decay)]:
        if not isfinite(maximum) or not isfinite(value) or not 0 <= value <= maximum:
            raise ValueError(f"Invalid rate or scale for {channel}: {value}, {maximum}")
        start = x + 4
        end = _rate_arrow(ax, (start, y+dy), 17*value/maximum, 2.4) if value else start
        label(ax, (end+2, y+dy), f"{value:g}", align="left")


def field_rates(ax, xy, fields, *, max_diffusion, max_decay, rate_arrow=_rate_arrow, signal_styles=SIGNALS):
    """Compact two-row table of configured rates, with one column per signal.

    The shaft spans up to 10 pt on each shared linear scale. A fixed 2 pt
    head keeps small positive rates visible. Zero appears as a number alone.
    """
    x, y = xy
    fields = tuple(fields)
    first_column = x + 45
    column_width = 30
    for column, (name, _, _) in enumerate(fields):
        start = first_column + column_width*column
        signal(ax, (start + 2, y), signal_styles[name], size=3.5)
        label(ax, (start+7, y), name, align="left")
    for row, (title, maximum) in enumerate([("Diffusion (x²/h)", max_diffusion),
                                            ("Decay (1/h)", max_decay)], start=1):
        baseline = y + 8*row
        label(ax, (x, baseline), title, align="left")
        for column, (name, diffusion, decay_rate) in enumerate(fields):
            value = diffusion if row == 1 else decay_rate
            if not isfinite(maximum) or not isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f"Invalid {title} rate or scale for {name}: {value}, {maximum}")
            start = first_column + column_width*column
            if value:
                rate_arrow(ax, (start, baseline), 10 * value / maximum, 2)
            label(ax, (start+14, baseline), f"{value:g}", align="left")


def surface_ligand(ax, xy, radius, angle, marker, *, stalk_length=6.0, tip_size=3.2):
    """A membrane stalk with a shaped tip, length in points and angle clockwise from right."""
    dx, dy = cos(radians(angle)), sin(radians(angle))
    x, y = xy
    end = (x + (radius + stalk_length) * dx, y + (radius + stalk_length) * dy)
    ax.plot([x + radius * dx, end[0]], [y + radius * dy, end[1]], color=INK, lw=.7, solid_capstyle="butt")
    ax.plot(*end, marker=MarkerStyle(marker, joinstyle="round"), ms=tip_size*MARKER_WEIGHT.get(marker, 1),
            mfc="white", mec=INK, mew=.65, zorder=4)


def ligand_interaction(ax, xy, *, left, right, markers, interaction, qualifier="", fills=None,
                       label_ligands=True, tip_size=3.2, cell_radius=7, draw_link=link):
    """Draw a pair of (cell type, ligand name) partners on the point-based canvas.

    Reuse the panel's ligand-name-to-marker mapping. Arrows encode force
    direction only. The optional qualifier precedes the interaction label.
    """
    if interaction not in ("adhesion", "repulsion"):
        raise ValueError("Expected 'adhesion' or 'repulsion'")
    x, y = xy
    title = f"{qualifier} {interaction}" if qualifier else interaction.capitalize()
    label(ax, (x, y-cell_radius-7), title)
    for side, (cell_type, ligand) in [(-1, left), (1, right)]:
        center = (x + side*(cell_radius+17), y)
        cell(ax, center, cell_type, radius=cell_radius, fill=None if fills is None else fills[cell_type])
        surface_ligand(ax, center, cell_radius, 0 if side == -1 else 180, markers[ligand], tip_size=tip_size)
        if label_ligands:
            label(ax, (center[0], y+12), ligand)
        outer, inner = (x + side*8, y), (x + side, y)
        start, end = (outer, inner) if interaction == "adhesion" else (inner, outer)
        draw_link(ax, start, end)


def stepped_cue(ax, xy):
    """A schematic time trace for an externally imposed, stepped cue."""
    x, y = xy
    ax.plot([x-12, x-8, x-8, x-2, x-2, x+5, x+5, x+12],
            [y+3, y+3, y-3, y-3, y+1, y+1, y-1.5, y-1.5],
            color=MUTED, lw=1)
