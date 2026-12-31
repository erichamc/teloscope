# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reusable Matplotlib style helpers for BioMARL visualisations."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib import colors as mcolors
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import seaborn as sns


FIGURE_SCALE = 1.0 / 3.0
DEFAULT_DPI = 400
DEFAULT_FIGSIZE: Tuple[float, float] = (6.4 * FIGURE_SCALE, 4.0 * FIGURE_SCALE)
_BASE_PALETTE = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
)
_PASTEL_BLEND = 0.35


def _blend_with_white(color: str, weight: float) -> str:
    """Return a pastel variant of `color` by mixing it with white."""
    r, g, b = mcolors.to_rgb(color)
    return mcolors.to_hex(
        (
            r + (1.0 - r) * weight,
            g + (1.0 - g) * weight,
            b + (1.0 - b) * weight,
        )
    )


PASTEL_PALETTE: Tuple[str, ...] = tuple(
    _blend_with_white(color, _PASTEL_BLEND) for color in _BASE_PALETTE
)

HYBRID_PASTEL_CLUSTER_PALETTE: Tuple[str, ...] = (
    "#E79D9D",
    "#9FE79D",
    "#9DC3E7",
    "#E7D679",
    "#9DE7E2",
    "#B99DE7",
    "#EEC9C9",
    "#D2EFD2",
    "#C9DCEE",
    "#EFE6B9",
    "#C9EEEC",
    "#D7C9EE",
    "#CF7777",
    "#79CF77",
    "#6DA0D0",
    "#D1BD52",
    "#77CFCA",
    "#9570D2",
    "#DE8C8C",
    "#8EDE8C",
    "#8CB7DE",
    "#E2D178",
    "#8CDED9",
    "#AB8CDE",
)


def outline_grid_group(ax, cells, *, color, linewidth=1.0, inset=0.0,
                       column_bounds=None, row_bounds=None):
    """Outline a union of unit grid cells, omitting shared internal edges.

    Cells are (row, column) pairs, with rows increasing downward. ``inset``
    moves the boundary inward in grid units (negative values move it outward).
    Disconnected groups get separate
    outlines. Optional column/row bounds give the exact rendered cell edges in
    axes data coordinates; ``inset`` then uses those units. This keeps outlines
    aligned when raster frames have been rounded to output-pixel boundaries.
    The caller controls the axes transform, limits, and aspect.
    """
    import numpy as np
    from matplotlib.patches import Polygon

    if (column_bounds is None) != (row_bounds is None):
        raise ValueError("Supply both column and row bounds")
    if column_bounds is not None:
        if any(right - left <= max(0, 2 * inset) for left, right in [*column_bounds, *row_bounds]):
            raise ValueError("Grid outline inset must fit inside each cell")
    elif not -0.5 < inset < 0.5:
        raise ValueError("Grid outline inset must lie in (-0.5, 0.5)")
    cells = set(cells)
    edges = set()
    for row, col in cells:
        for neighbor, start, end in (
            ((row - 1, col), (col, row), (col + 1, row)),
            ((row, col + 1), (col + 1, row), (col + 1, row + 1)),
            ((row + 1, col), (col + 1, row + 1), (col, row + 1)),
            ((row, col - 1), (col, row + 1), (col, row)),
        ):
            if neighbor not in cells:
                edges.add((start, end))
    patches = []
    while edges:
        start, end = min(edges)
        edges.remove((start, end))
        vertices = [start, end]
        while vertices[-1] != vertices[0]:
            previous, current = vertices[-2:]
            direction = (current[0] - previous[0], current[1] - previous[1])
            candidates = [edge for edge in edges if edge[0] == current]
            # At a diagonal contact, turn right to keep separate outlines.
            def turn_priority(edge):
                dx, dy = edge[1][0] - current[0], edge[1][1] - current[1]
                return (direction[0] * dy - direction[1] * dx,
                        direction[0] * dx + direction[1] * dy)
            edge = max(candidates, key=turn_priority)
            edges.remove(edge)
            vertices.append(edge[1])
        points = np.asarray(vertices[:-1], dtype=float)
        incoming = points - np.roll(points, 1, axis=0)
        outgoing = np.roll(points, -1, axis=0) - points
        normals_in = np.column_stack((-incoming[:, 1], incoming[:, 0]))
        normals_out = np.column_stack((-outgoing[:, 1], outgoing[:, 0]))
        offsets = (normals_in + normals_out) / (
            1 + np.sum(normals_in * normals_out, axis=1, keepdims=True))
        if column_bounds is None:
            points += inset * offsets
        else:
            for dimension, bounds in enumerate((column_bounds, row_bounds)):
                for i, point in enumerate(points[:, dimension].copy()):
                    index = int(point)
                    direction = offsets[i, dimension]
                    if direction > 0:
                        points[i, dimension] = bounds[index][0] + inset
                    elif direction < 0:
                        points[i, dimension] = bounds[index - 1][1] - inset
                    else:
                        points[i, dimension] = (bounds[index - 1][1] + bounds[index][0]) / 2
        patch = Polygon(points, closed=True, fill=False, edgecolor=color,
                        linewidth=linewidth, joinstyle="miter", snap=False)
        ax.add_patch(patch)
        patches.append(patch)
    return patches


SPINE_WIDTH = 0.5
TICK_WIDTH = 0.5
TICK_LENGTH = 2.5
TICK_PAD = 2.0


def _axis_rcparams():
    params = {"axes.linewidth": SPINE_WIDTH}
    for axis in ("xtick", "ytick"):
        for kind in ("major", "minor"):
            params[f"{axis}.{kind}.width"] = TICK_WIDTH
            params[f"{axis}.{kind}.size"] = TICK_LENGTH
            params[f"{axis}.{kind}.pad"] = TICK_PAD
    return params


def apply_style(
    *,
    dpi: int = DEFAULT_DPI,
    base_font_size: float = 11.0,
    palette: Sequence[str] = PASTEL_PALETTE,
) -> None:
    """Apply shared rcParams so plots follow the BioMARL style guide."""
    mpl.rcParams.update(
        {
            **_axis_rcparams(),
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "savefig.bbox": "tight",
            "axes.titlesize": base_font_size + 3,
            "axes.labelsize": base_font_size + 1,
            "axes.prop_cycle": cycler(color=list(palette)),
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.3,
            "legend.fontsize": base_font_size - 1,
            "xtick.labelsize": base_font_size,
            "ytick.labelsize": base_font_size,
            "font.size": base_font_size,
        }
    )


def set_plot_params(
    *,
    font_family: str = "Helvetica",
    font_size: float = 6.0,
    tick_label_size: float | None = None,
    major_tick_length: float = TICK_LENGTH,
    minor_tick_length: float = TICK_LENGTH,
    legend_font_size: float | None = None,
    line_width: float = 0.5,
    dpi: int = DEFAULT_DPI,
) -> None:
    """Apply a compact Helvetica-forward style used in manuscript figures.

    Parameters mirror the ad-hoc styling that was previously replicated across
    notebooks. Consolidating them here keeps the look consistent with the
    broader style guide while allowing very small text sizes when required.
    """
    tick_label_size = tick_label_size if tick_label_size is not None else font_size
    legend_font_size = legend_font_size if legend_font_size is not None else font_size
    params = {
        **_axis_rcparams(),
        "font.sans-serif": [font_family],
        "font.family": "sans-serif",
        "font.size": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "legend.fontsize": legend_font_size,
        "xtick.labelsize": tick_label_size,
        "ytick.labelsize": tick_label_size,
        "xtick.major.size": major_tick_length,
        "ytick.major.size": major_tick_length,
        "xtick.minor.size": minor_tick_length,
        "ytick.minor.size": minor_tick_length,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": dpi,
        "figure.dpi": dpi,
        "lines.linewidth": line_width,
    }
    mpl.rcParams.update(params)
    if sns is not None:
        # Match original intent of sequential set_style calls while remaining explicit.
        sns.set_style("white")
        sns.set_style("ticks")


def _scale_figsize(size: Tuple[float, float] | None) -> Tuple[float, float]:
    if size is None:
        return DEFAULT_FIGSIZE
    return tuple(max(dim * FIGURE_SCALE, 0.1) for dim in size)


def conform_style(
    ax: Axes | None = None,
    *,
    color: str = "#000000",
    font_size: float = 6.0,
    major_tick_length: float = TICK_LENGTH,
    minor_tick_length: float = TICK_LENGTH,
) -> Axes:
    """Apply consistent spine/tick styling to the provided axis."""
    ax = ax or plt.gca()

    for spine in ("bottom", "top", "right", "left"):
        if spine in ax.spines:
            ax.spines[spine].set(color=color, linewidth=SPINE_WIDTH)

    ax.tick_params(axis="both", which="both", width=TICK_WIDTH, pad=TICK_PAD)
    ax.tick_params(
        axis="both",
        which="major",
        colors=color,
        labelsize=font_size,
        length=major_tick_length,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        colors=color,
        length=minor_tick_length,
    )
    ax.yaxis.label.set_color(color)
    ax.xaxis.label.set_color(color)

    styled_items = [ax.title, ax.xaxis.label, ax.yaxis.label]
    styled_items.extend(ax.get_xticklabels())
    styled_items.extend(ax.get_yticklabels())
    for item in styled_items:
        item.set_color(color)
        item.set_fontsize(font_size)
    
    sns.despine()

    return ax


@contextmanager
def temporary_style(**overrides) -> Iterator[None]:
    """Temporarily override rcParams inside a context."""
    prior = {key: mpl.rcParams.get(key) for key in overrides}
    mpl.rcParams.update(overrides)
    try:
        yield
    finally:
        mpl.rcParams.update(prior)


def create_figure(
    *,
    figsize: Tuple[float, float] | None = None,
    dpi: int = DEFAULT_DPI,
    constrained_layout: bool = True,
    **kwargs,
) -> Tuple[Figure, Axes]:
    """Create a figure with a single axis using the shared defaults."""
    fig, ax = plt.subplots(
        1,
        1,
        figsize=_scale_figsize(figsize),
        constrained_layout=constrained_layout,
        dpi=dpi,
        **kwargs,
    )
    return fig, ax


def get_palette(n: int, *, base: Sequence[str] = PASTEL_PALETTE) -> Tuple[str, ...]:
    """Return `n` colors, repeating the base pastel palette if needed."""
    if n <= 0:
        return tuple()
    palette = list(base)
    if not palette:
        raise ValueError("Base palette is empty.")
    return tuple(palette[i % len(palette)] for i in range(n))


def get_cluster_palette(
    n: int,
    *,
    base: Sequence[str] = HYBRID_PASTEL_CLUSTER_PALETTE,
) -> Tuple[str, ...]:
    """Return `n` colors from the count-dynamics cluster pastel palette."""
    return get_palette(n, base=base)


def get_categorical_colormap_palette(
    n: int,
    *,
    cmap_name: str = "tab20",
) -> Tuple[str, ...]:
    """Sample distinct colors from a categorical map with spare capacity.

    The source colormap must contain strictly more discrete colors than the
    number of plotted categories. Evenly spaced indices avoid selecting only
    the first family of paired shades in maps such as ``tab20``.
    """
    if n <= 0:
        return tuple()
    cmap = mpl.colormaps[cmap_name]
    if cmap.N <= n:
        raise ValueError(
            f"Categorical colormap {cmap_name!r} has {cmap.N} colors; "
            f"more than {n} are required."
        )
    indices = [int(index * cmap.N / n) for index in range(n)]
    return tuple(mcolors.to_hex(cmap(index)) for index in indices)


def soften(color: str, amount: float = 0.2) -> str:
    """Lighten a colour by mixing it further with white."""
    amount = max(0.0, min(1.0, amount))
    return _blend_with_white(color, _PASTEL_BLEND + (1.0 - _PASTEL_BLEND) * amount)


def position_legend(ax: Axes, *, columns: int = 1, **kwargs) -> None:
    """Place a legend just outside the upper-right corner of `ax`."""
    legend = ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        frameon=False,
        ncol=columns,
        **kwargs,
    )
    if legend:
        handles = getattr(legend, "legend_handles", None)
        if handles is None:
            handles = getattr(legend, "legendHandles", None)
        if handles:
            for handle in handles:
                if hasattr(handle, "set_alpha"):
                    handle.set_alpha(0.9)


def plot_paired_category_points(
    ax: Axes,
    values_by_group: dict[str, Sequence[float]],
    category_colors: Sequence[str],
    *,
    point_size: float = 4.0,
    line_color: str = "#aaaaaa",
    line_width: float = 0.35,
) -> Axes:
    """Plot one point per group/category, connecting each group's values.

    Each mapping value follows the same category order as ``category_colors``.
    Category coordinates are integers with no jitter. Values outside the
    current y-limits remain in the artists and are clipped by the axes.
    """
    count = len(category_colors)
    if not values_by_group or count < 2:
        raise ValueError("Paired points require groups and at least two categories")
    if any(len(values) != count for values in values_by_group.values()):
        raise ValueError("Every group must have one value per category")
    xs = list(range(count))
    for group, values in values_by_group.items():
        line, = ax.plot(xs, values, color=line_color, linewidth=line_width,
                        alpha=0.65, zorder=1)
        line.set_gid(f"paired-group:{group}")
    for index, color in enumerate(category_colors):
        ax.scatter([index] * len(values_by_group),
                   [values[index] for values in values_by_group.values()],
                   s=point_size, c=color, edgecolors="#44525c",
                   linewidths=0.25, zorder=3)
    ax.set_xlim(-0.5, count - 0.5)
    return ax


def label_axis_groups(ax: Axes, groups, *, font_size: float = 8.0,
                      line_y: float = 1.025, text_y: float = 1.065,
                      line_width: float = 2.0):
    """Label contiguous x-axis groups with a colored rule above the axes.

    Each group provides start/end data coordinates, name, color, and optional
    text_color. The caller reserves figure space above the axes for labels.
    """
    labels = []
    for group in groups:
        start, end = group['start'], group['end']
        ax.plot([start, end], [line_y, line_y],
                transform=ax.get_xaxis_transform(), color=group['color'],
                linewidth=line_width, solid_capstyle='butt', clip_on=False)
        labels.append(ax.text((start + end) / 2, text_y, group['name'],
                              transform=ax.get_xaxis_transform(), ha='center',
                              va='bottom', fontsize=font_size, weight='bold',
                              color=group.get('text_color', group['color']),
                              clip_on=False))
    return labels


def save_figure(
    fig: Figure,
    path: Path | str,
    *,
    formats: Iterable[str] = ("png", "pdf"),
    dpi: int = DEFAULT_DPI,
    transparent: bool = True,
    close: bool = True,
) -> Tuple[Path, ...]:
    """Save `fig` to multiple formats and optionally close it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    base = target.with_suffix("")
    saved_paths: list[Path] = []
    for fmt in formats:
        suffix = fmt.lower().lstrip(".")
        out_path = base.with_suffix(f".{suffix}")
        fig.savefig(out_path, dpi=dpi, transparent=transparent)
        saved_paths.append(out_path)
    if close:
        plt.close(fig)
    return tuple(saved_paths)
